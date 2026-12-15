from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
from optuna.artifacts import FileSystemArtifactStore, upload_artifact
from optuna.pruners import NopPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from src.config_io import load_yaml, save_yaml
from src.hpo.config import (
    build_trial_config,
    extract_baseline_params,
    suggest_params,
    validate_hpo_config,
)
from src.hpo.executor import (
    DryRunTrialExecutor,
    SubprocessTrialExecutor,
    TrialExecutionError,
    TrialExecutor,
    TrialResult,
)
from src.hpo.storage import (
    DEFAULT_OUTPUT_ROOT,
    ERROR_LOG_FILENAME,
    EVAL_REPORT_FILENAME,
    FAILURES_FILENAME,
    TRIAL_CONFIG_FILENAME,
    create_storage,
    get_trial_dir,
    prune_trial_adapters,
    remove_heavy_trial_dirs,
    resolve_artifact_dir,
    resolve_storage_url,
)


def compute_objective_score(eval_report: dict[str, Any], weights: dict[str, float]) -> float:
    score = 0.0
    for metric, weight in weights.items():
        if metric not in eval_report:
            raise KeyError(f"評価レポートに指標 '{metric}' が存在しません")
        score += float(weight) * float(eval_report[metric])
    return round(score, 6)


def write_failures_jsonl(eval_report: dict[str, Any], path: Path) -> int:
    failures = eval_report.get("failures", [])
    lines = [json.dumps(row, ensure_ascii=False) for row in failures]
    content = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(content, encoding="utf-8")
    return len(failures)


def record_fixed_trial_attrs(
    trial: optuna.Trial,
    trial_cfg: dict[str, Any],
    dev_path: Path,
    trial_dir: Path,
) -> None:
    """試行の完全な追跡可能性のため、探索対象外の固定設定値を記録する。"""
    trial.set_user_attr("backend", trial_cfg["backend"])
    trial.set_user_attr("model_name", trial_cfg["model"]["name"])
    trial.set_user_attr("load_in_4bit", bool(trial_cfg["model"]["load_in_4bit"]))
    trial.set_user_attr("seed", int(trial_cfg["training"]["seed"]))
    trial.set_user_attr("lora_alpha", int(trial_cfg["lora"]["alpha"]))
    trial.set_user_attr("target_modules", list(trial_cfg["lora"]["target_modules"]))
    trial.set_user_attr("dev_path", str(dev_path))
    trial.set_user_attr("trial_dir", str(trial_dir))


def record_metric_trial_attrs(
    trial: optuna.Trial,
    result: TrialResult,
    n_failures: int,
) -> None:
    eval_report = result.eval_report
    train_meta = result.train_meta
    for key in (
        "valid_json_rate",
        "schema_ok_rate",
        "category_acc",
        "priority_acc",
        "exact_match_rate",
        "avg_latency_sec",
    ):
        if key in eval_report:
            trial.set_user_attr(key, float(eval_report[key]))
    if "peak_vram_gb" in eval_report:
        trial.set_user_attr("eval_peak_vram_gb", float(eval_report["peak_vram_gb"]))
    trial.set_user_attr("n_failures", n_failures)

    if "train_loss" in train_meta:
        trial.set_user_attr("train_loss", float(train_meta["train_loss"]))
    if "elapsed_sec" in train_meta:
        trial.set_user_attr("train_elapsed_sec", float(train_meta["elapsed_sec"]))
    if "peak_vram_gb" in train_meta:
        trial.set_user_attr("train_peak_vram_gb", float(train_meta["peak_vram_gb"]))


def upload_trial_artifacts(
    artifact_store: FileSystemArtifactStore,
    trial: optuna.Trial,
    paths: list[Path],
) -> None:
    for path in paths:
        if path.exists():
            upload_artifact(
                artifact_store=artifact_store,
                file_path=str(path),
                study_or_trial=trial,
            )


def run_hpo(
    hpo_config_path: str | Path,
    *,
    n_trials: int | None = None,
    storage_url: str | None = None,
    artifact_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    dry_run: bool = False,
    executor: TrialExecutor | None = None,
) -> optuna.Study:
    """Optuna の HPO Study を新規実行または再開する。"""
    hpo_cfg = load_yaml(hpo_config_path)
    base_cfg = load_yaml(hpo_cfg["base_config"])
    validate_hpo_config(hpo_cfg, base_cfg)

    effective_n_trials = int(n_trials if n_trials is not None else hpo_cfg.get("n_trials", 12))
    if effective_n_trials < 1:
        raise ValueError(f"n_trials は 1 以上で指定してください（指定値: {effective_n_trials}）")

    dev_path = Path(hpo_cfg["dev_path"])
    if not dry_run and not dev_path.exists():
        raise FileNotFoundError(f"開発用データセットが見つかりません: {dev_path}")

    resolved_storage = resolve_storage_url(storage_url)
    resolved_artifact_dir = resolve_artifact_dir(str(artifact_dir) if artifact_dir else None)
    resolved_artifact_dir.mkdir(parents=True, exist_ok=True)

    study_name = str(hpo_cfg["study_name"])
    study_output_dir = Path(output_root or DEFAULT_OUTPUT_ROOT) / study_name
    study_output_dir.mkdir(parents=True, exist_ok=True)

    storage = create_storage(resolved_storage)
    artifact_store = FileSystemArtifactStore(base_path=str(resolved_artifact_dir))
    sampler = TPESampler(
        n_startup_trials=int(hpo_cfg.get("n_startup_trials", 5)),
        multivariate=True,
        constant_liar=True,
        seed=int(hpo_cfg.get("seed", 42)),
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=NopPruner(),
        load_if_exists=True,
    )

    search_space = hpo_cfg["search_space"]
    if len(study.trials) == 0:
        study.enqueue_trial(extract_baseline_params(base_cfg, search_space))

    trial_executor: TrialExecutor = (
        executor
        if executor is not None
        else (DryRunTrialExecutor() if dry_run else SubprocessTrialExecutor())
    )
    alpha_multiplier = hpo_cfg.get("lora_alpha_multiplier")
    weights = {k: float(v) for k, v in hpo_cfg["objective"]["weights"].items()}
    timeout_sec = int(hpo_cfg.get("trial_timeout_sec", 1800))
    keep_top_k = int(hpo_cfg.get("keep_top_k_adapters", 2))

    def objective(trial: optuna.Trial) -> float:
        trial_dir = get_trial_dir(study_output_dir, trial.number)
        trial_dir.mkdir(parents=True, exist_ok=True)

        params = suggest_params(trial, search_space)
        trial_cfg = build_trial_config(base_cfg, params, alpha_multiplier)
        trial_config_path = save_yaml(trial_dir / TRIAL_CONFIG_FILENAME, trial_cfg)
        record_fixed_trial_attrs(trial, trial_cfg, dev_path, trial_dir)
        upload_trial_artifacts(artifact_store, trial, [trial_config_path])

        try:
            result = trial_executor.run(
                trial_number=trial.number,
                trial_config=trial_cfg,
                trial_config_path=trial_config_path,
                trial_dir=trial_dir,
                eval_path=dev_path,
                timeout_sec=timeout_sec,
            )
        except TrialExecutionError as exc:
            trial.set_user_attr("error_type", exc.error_type)
            error_log_path = trial_dir / ERROR_LOG_FILENAME
            error_log_path.write_text(exc.log_text or str(exc), encoding="utf-8")
            upload_trial_artifacts(artifact_store, trial, [error_log_path])
            remove_heavy_trial_dirs(trial_dir)
            raise

        failures_path = trial_dir / FAILURES_FILENAME
        n_failures = write_failures_jsonl(result.eval_report, failures_path)
        upload_trial_artifacts(
            artifact_store,
            trial,
            [trial_dir / EVAL_REPORT_FILENAME, failures_path],
        )
        record_metric_trial_attrs(trial, result, n_failures)
        return compute_objective_score(result.eval_report, weights)

    def on_trial_complete(study_obj: optuna.Study, _trial: optuna.trial.FrozenTrial) -> None:
        prune_trial_adapters(study_obj, study_output_dir, keep_top_k)

    study.optimize(
        objective,
        n_trials=effective_n_trials,
        catch=(TrialExecutionError,),
        callbacks=[on_trial_complete],
    )
    return study


def promote_trial(
    hpo_config_path: str | Path,
    out_path: str | Path,
    *,
    trial_number: int | None = None,
    storage_url: str | None = None,
) -> Path:
    """最良（または指定）試行のパラメータを通常の独立した設定 YAML へ書き出す。"""
    hpo_cfg = load_yaml(hpo_config_path)
    base_cfg = load_yaml(hpo_cfg["base_config"])
    study = optuna.load_study(
        study_name=str(hpo_cfg["study_name"]),
        storage=create_storage(resolve_storage_url(storage_url)),
    )

    trials = study.trials
    if trial_number is None:
        complete_trials = [t for t in trials if t.state == TrialState.COMPLETE]
        if not complete_trials:
            raise ValueError(f"Study '{study.study_name}' に完了済みの試行が存在しません")
        target = study.best_trial
    else:
        matches = [t for t in trials if t.number == trial_number]
        if not matches:
            raise ValueError(f"Study '{study.study_name}' に試行 #{trial_number} が見つかりません")
        target = matches[0]
        if target.state != TrialState.COMPLETE:
            raise ValueError(
                f"試行 #{trial_number} の状態が {target.state.name} のため"
                "昇格できません（COMPLETE が必要です）"
            )

    promoted_cfg = build_trial_config(
        base_cfg, target.params, hpo_cfg.get("lora_alpha_multiplier")
    )
    header = (
        f"# HPO Study '{study.study_name}' の試行 #{target.number} から昇格 "
        f"(score={target.value})"
    )
    return save_yaml(out_path, promoted_cfg, header_comment=header)
