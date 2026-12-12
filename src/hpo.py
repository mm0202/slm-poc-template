from __future__ import annotations

import argparse
import contextlib
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Callable, Protocol

import optuna
from optuna.artifacts import FileSystemArtifactStore, upload_artifact
from optuna.pruners import NopPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import URL, make_url
import yaml

DEFAULT_STORAGE_URL = "postgresql+psycopg2://optuna:optuna@postgres:5432/optuna"
DEFAULT_ARTIFACT_DIR = "/opt/optuna/artifacts"
DEFAULT_OUTPUT_ROOT = "outputs/hpo"
DEFAULT_TRAIN_PY = "/opt/venv-train/bin/python"
DEFAULT_EVAL_PY = "/opt/venv-eval/bin/python"

_SUPPORTED_PARAM_TYPES = {"float", "int", "categorical"}
_HEAVY_TRIAL_DIRS = ("adapter", "merged_16bit", "checkpoints")
_OOM_PATTERN = re.compile(
    r"cuda out of memory|out of memory|outofmemoryerror|cublas_status_alloc_failed|\boom\b",
    re.IGNORECASE,
)


class TrialExecutionError(RuntimeError):
    """Raised when a trial subprocess fails or times out."""

    def __init__(self, error_type: str, message: str, log_text: str = "") -> None:
        super().__init__(message)
        self.error_type = error_type
        self.log_text = log_text


@dataclass(frozen=True)
class TrialResult:
    """Structured outputs collected from a completed trial."""

    eval_report: dict[str, Any]
    train_meta: dict[str, Any]


class TrialExecutor(Protocol):
    """Protocol for running one isolated HPO trial."""

    def run(
        self,
        *,
        trial_number: int,
        trial_config: dict[str, Any],
        trial_config_path: Path,
        trial_dir: Path,
        eval_path: Path,
        timeout_sec: int,
    ) -> TrialResult: ...


# ---------------------------------------------------------------------------
# YAML & nested-config helpers
# ---------------------------------------------------------------------------


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def save_yaml(path: str | Path, data: dict[str, Any], header_comment: str | None = None) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    content = f"{header_comment.rstrip()}\n{body}" if header_comment else body
    out_path.write_text(content, encoding="utf-8")
    return out_path


def get_nested_value(cfg: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"Missing key '{dotted_key}' in base config")
        cur = cur[part]
    return cur


def set_nested_value(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur: Any = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


# ---------------------------------------------------------------------------
# Validation, search space, and config composition
# ---------------------------------------------------------------------------


def validate_hpo_config(hpo_cfg: dict[str, Any], base_cfg: dict[str, Any]) -> None:
    """Validate HPO config contract and prevent dev/eval data leakage."""
    study_name = hpo_cfg.get("study_name")
    if not isinstance(study_name, str) or not study_name.strip():
        raise ValueError("hpo_config.study_name must be a non-empty string")

    dev_path_raw = hpo_cfg.get("dev_path")
    if not isinstance(dev_path_raw, str) or not dev_path_raw.strip():
        raise ValueError("hpo_config.dev_path must be a non-empty string")

    eval_path_raw = get_nested_value(base_cfg, "data.eval_path")
    if Path(dev_path_raw).resolve() == Path(str(eval_path_raw)).resolve():
        raise ValueError(
            f"Data leakage detected: dev_path ({dev_path_raw}) resolves to the same file "
            f"as base_config.data.eval_path ({eval_path_raw})"
        )

    weights = hpo_cfg.get("objective", {}).get("weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("hpo_config.objective.weights must be a non-empty mapping")
    total_weight = 0.0
    for metric, weight in weights.items():
        w = float(weight)
        if w < 0.0:
            raise ValueError(f"Objective weight for '{metric}' must be >= 0, got {w}")
        total_weight += w
    if total_weight <= 0.0:
        raise ValueError("Sum of objective.weights must be > 0")

    search_space = hpo_cfg.get("search_space")
    if not isinstance(search_space, dict) or not search_space:
        raise ValueError("hpo_config.search_space must be a non-empty mapping")

    for name, spec in search_space.items():
        if not isinstance(spec, dict):
            raise ValueError(f"search_space['{name}'] must be a mapping")
        ptype = spec.get("type")
        if ptype not in _SUPPORTED_PARAM_TYPES:
            raise ValueError(
                f"Unsupported parameter type '{ptype}' for '{name}'. "
                f"Expected one of {sorted(_SUPPORTED_PARAM_TYPES)}"
            )
        if ptype in {"float", "int"}:
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"search_space['{name}'] requires 'low' and 'high'")
            low = float(spec["low"]) if ptype == "float" else int(spec["low"])
            high = float(spec["high"]) if ptype == "float" else int(spec["high"])
            if low >= high:
                raise ValueError(f"search_space['{name}'] requires low < high, got {low} >= {high}")
            if ptype == "float" and spec.get("log") and low <= 0.0:
                raise ValueError(f"search_space['{name}'] with log=True requires low > 0")
        elif ptype == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"search_space['{name}'] requires a non-empty 'choices' list")

    if int(hpo_cfg.get("n_trials", 1)) < 1:
        raise ValueError("hpo_config.n_trials must be >= 1")
    if int(hpo_cfg.get("keep_top_k_adapters", 0)) < 0:
        raise ValueError("hpo_config.keep_top_k_adapters must be >= 0")
    if int(hpo_cfg.get("trial_timeout_sec", 1)) <= 0:
        raise ValueError("hpo_config.trial_timeout_sec must be > 0")


def extract_baseline_params(
    base_cfg: dict[str, Any], search_space: dict[str, Any]
) -> dict[str, Any]:
    """Extract and validate baseline parameter values from base_config for Trial 0."""
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        raw_val = get_nested_value(base_cfg, name)
        ptype = spec["type"]
        if ptype == "float":
            val = float(raw_val)
            low, high = float(spec["low"]), float(spec["high"])
            if not low <= val <= high:
                raise ValueError(f"Baseline '{name}'={val} is outside [{low}, {high}]")
            params[name] = val
        elif ptype == "int":
            val_int = int(raw_val)
            low_int, high_int = int(spec["low"]), int(spec["high"])
            step_int = int(spec.get("step", 1))
            if not low_int <= val_int <= high_int or (val_int - low_int) % step_int != 0:
                raise ValueError(
                    f"Baseline '{name}'={val_int} is invalid for [{low_int}, {high_int}] step={step_int}"
                )
            params[name] = val_int
        elif ptype == "categorical":
            choices = spec["choices"]
            if raw_val not in choices:
                raise ValueError(f"Baseline '{name}'={raw_val!r} is not in choices {choices}")
            params[name] = choices[choices.index(raw_val)]
    return params


def suggest_params(trial: optuna.Trial, search_space: dict[str, Any]) -> dict[str, Any]:
    """Sample only the parameters explicitly declared in search_space."""
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        ptype = spec["type"]
        if ptype == "float":
            step = float(spec["step"]) if spec.get("step") is not None else None
            log = bool(spec.get("log", False))
            if step is not None:
                params[name] = trial.suggest_float(
                    name, float(spec["low"]), float(spec["high"]), step=step
                )
            else:
                params[name] = trial.suggest_float(
                    name, float(spec["low"]), float(spec["high"]), log=log
                )
        elif ptype == "int":
            params[name] = trial.suggest_int(
                name,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        elif ptype == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
    return params


def build_trial_config(
    base_cfg: dict[str, Any],
    params: dict[str, Any],
    lora_alpha_multiplier: float | None = None,
) -> dict[str, Any]:
    """Apply sampled parameters onto a deep copy of base_cfg with deterministic lora.alpha."""
    cfg = copy.deepcopy(base_cfg)
    for dotted_key, value in params.items():
        set_nested_value(cfg, dotted_key, value)
    if "lora.r" in params and lora_alpha_multiplier is not None:
        linked_alpha = max(1, int(round(int(params["lora.r"]) * float(lora_alpha_multiplier))))
        set_nested_value(cfg, "lora.alpha", linked_alpha)
    return cfg


# ---------------------------------------------------------------------------
# Scoring, error classification, and artifacts
# ---------------------------------------------------------------------------


def compute_objective_score(eval_report: dict[str, Any], weights: dict[str, float]) -> float:
    score = 0.0
    for metric, weight in weights.items():
        if metric not in eval_report:
            raise KeyError(f"Metric '{metric}' missing from eval report")
        score += float(weight) * float(eval_report[metric])
    return round(score, 6)


def classify_error(stage: str, stderr: str, *, timed_out: bool = False) -> str:
    if timed_out:
        return "TIMEOUT"
    if _OOM_PATTERN.search(stderr):
        return "OOM"
    return "TRAIN_ERROR" if stage == "train" else "EVAL_ERROR"


def tail_text(text: str, max_chars: int = 16000) -> str:
    if len(text) <= max_chars:
        return text
    return f"...(truncated)\n{text[-max_chars:]}"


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
    """Record fixed non-searched configuration values for full trial auditability."""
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


# ---------------------------------------------------------------------------
# Storage (PostgreSQL / SQLite WAL) and top-K adapter pruning
# ---------------------------------------------------------------------------


def resolve_storage_url(storage: str | None) -> str:
    return storage or os.environ.get("OPTUNA_STORAGE_URL") or DEFAULT_STORAGE_URL


def resolve_artifact_dir(artifact_dir: str | None) -> Path:
    raw = artifact_dir or os.environ.get("OPTUNA_ARTIFACT_DIR") or DEFAULT_ARTIFACT_DIR
    return Path(raw)


def _configure_sqlite_connection(dbapi_connection: Any, _connection_record: Any) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=30000;")
        finally:
            cursor.close()


def create_storage(storage_url: str) -> optuna.storages.RDBStorage:
    url = make_url(storage_url)
    engine_kwargs: dict[str, Any] | None = None
    if url.drivername.startswith("sqlite"):
        if url.database and url.database != ":memory:":
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        if not event.contains(Engine, "connect", _configure_sqlite_connection):
            event.listen(Engine, "connect", _configure_sqlite_connection)
        engine_kwargs = {"connect_args": {"timeout": 30}}
    elif url.drivername.startswith("postgresql"):
        engine_kwargs = {"pool_pre_ping": True}
    return optuna.storages.RDBStorage(
        url=storage_url,
        engine_kwargs=engine_kwargs,
        heartbeat_interval=60,
        grace_period=300,
    )


def remove_heavy_trial_dirs(trial_dir: Path) -> None:
    for dirname in _HEAVY_TRIAL_DIRS:
        target = trial_dir / dirname
        if target.exists():
            shutil.rmtree(target)


def prune_trial_adapters(
    study: optuna.Study,
    study_output_dir: Path,
    keep_top_k: int,
) -> None:
    """Keep adapters only for the top-K completed trials; remove all other heavy dirs."""
    complete_trials = [
        t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None
    ]
    ranked = sorted(complete_trials, key=lambda t: (float(t.value), -t.number), reverse=True)
    keep_numbers = {t.number for t in ranked[: max(0, keep_top_k)]}

    for trial in study.trials:
        if trial.state == TrialState.RUNNING or trial.number in keep_numbers:
            continue
        remove_heavy_trial_dirs(study_output_dir / f"trial_{trial.number:04d}")


# ---------------------------------------------------------------------------
# Interchangeable trial executors
# ---------------------------------------------------------------------------


class SubprocessTrialExecutor:
    """Execute train and eval in isolated virtual environments via subprocess."""

    def __init__(
        self,
        train_py: str = DEFAULT_TRAIN_PY,
        eval_py: str = DEFAULT_EVAL_PY,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.train_py = train_py
        self.eval_py = eval_py
        self.runner = runner

    def _run_stage(
        self,
        *,
        stage: str,
        cmd: list[str],
        timeout_sec: float,
    ) -> None:
        try:
            proc = self.runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(1.0, timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            log_text = tail_text(f"[{stage}] TIMEOUT after {timeout_sec:.1f}s\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}")
            raise TrialExecutionError("TIMEOUT", f"{stage} timed out", log_text=log_text) from exc

        if proc.returncode != 0:
            error_type = classify_error(stage, proc.stderr or "")
            log_text = tail_text(
                f"[{stage}] exit_code={proc.returncode} error_type={error_type}\n"
                f"--- stdout ---\n{proc.stdout or ''}\n"
                f"--- stderr ---\n{proc.stderr or ''}"
            )
            raise TrialExecutionError(
                error_type,
                f"{stage} failed with exit code {proc.returncode} ({error_type})",
                log_text=log_text,
            )

    def run(
        self,
        *,
        trial_number: int,
        trial_config: dict[str, Any],
        trial_config_path: Path,
        trial_dir: Path,
        eval_path: Path,
        timeout_sec: int,
    ) -> TrialResult:
        del trial_number, trial_config
        deadline = time.monotonic() + timeout_sec

        train_cmd = [
            self.train_py,
            "-m",
            "src.train",
            "--config",
            str(trial_config_path),
            "--output-dir",
            str(trial_dir),
        ]
        self._run_stage(stage="train", cmd=train_cmd, timeout_sec=deadline - time.monotonic())

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TrialExecutionError("TIMEOUT", "Trial timeout exhausted before evaluation")

        report_path = trial_dir / "eval.json"
        eval_cmd = [
            self.eval_py,
            "-m",
            "src.evaluate",
            "--config",
            str(trial_config_path),
            "--adapter",
            str(trial_dir / "adapter"),
            "--eval-path",
            str(eval_path),
            "--report",
            str(report_path),
        ]
        self._run_stage(stage="eval", cmd=eval_cmd, timeout_sec=remaining)

        if not report_path.exists():
            raise TrialExecutionError("EVAL_ERROR", f"Missing eval report: {report_path}")
        train_meta_path = trial_dir / "train_meta.json"
        eval_report = json.loads(report_path.read_text(encoding="utf-8"))
        train_meta = (
            json.loads(train_meta_path.read_text(encoding="utf-8"))
            if train_meta_path.exists()
            else {}
        )
        return TrialResult(eval_report=eval_report, train_meta=train_meta)


class DryRunTrialExecutor:
    """Deterministic GPU-free executor for validating the HPO pipeline end-to-end."""

    def run(
        self,
        *,
        trial_number: int,
        trial_config: dict[str, Any],
        trial_config_path: Path,
        trial_dir: Path,
        eval_path: Path,
        timeout_sec: int,
    ) -> TrialResult:
        del trial_config_path, timeout_sec
        lr = float(trial_config["training"]["learning_rate"])
        r = int(trial_config["lora"]["r"])
        grad_acc = int(trial_config["training"]["gradient_accumulation_steps"])
        max_steps = int(trial_config["training"]["max_steps"])

        # Deterministic score proxy peaking around lr=2e-4, r=16, grad_acc=4, max_steps=40
        lr_penalty = abs(lr - 2.0e-4) / 1.0e-3
        r_bonus = {8: 0.04, 16: 0.08, 32: 0.06}.get(r, 0.02)
        acc_bonus = {2: 0.02, 4: 0.05, 8: 0.03}.get(grad_acc, 0.01)
        step_bonus = min(0.08, max_steps / 500.0)
        base_quality = max(0.2, min(0.98, 0.72 + r_bonus + acc_bonus + step_bonus - 0.25 * lr_penalty))

        valid_json_rate = round(min(1.0, base_quality + 0.15), 3)
        schema_ok_rate = round(min(valid_json_rate, base_quality + 0.10), 3)
        category_acc = round(min(schema_ok_rate, base_quality + 0.05), 3)
        priority_acc = round(max(0.0, base_quality - 0.10), 3)
        exact_match_rate = round(min(category_acc, priority_acc), 3)

        adapter_dir = trial_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": trial_config["lora"]["alpha"]}, indent=2),
            encoding="utf-8",
        )

        train_meta = {
            "backend": trial_config["backend"],
            "model": trial_config["model"]["name"],
            "train_loss": round(max(0.05, 1.5 - base_quality), 4),
            "elapsed_sec": round(0.1 + 0.01 * trial_number, 2),
            "peak_vram_gb": 0.0,
            "adapter_dir": str(adapter_dir),
            "dry_run": True,
        }
        (trial_dir / "train_meta.json").write_text(
            json.dumps(train_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        failures = []
        if exact_match_rate < 1.0:
            failures.append(
                {
                    "id": 0,
                    "input": f"dry-run sample for trial {trial_number}",
                    "expected": {"category": "billing", "priority": "medium"},
                    "raw_output": '{"category": "billing", "priority": "high", "summary": "dry-run"}',
                    "score": {
                        "valid_json": True,
                        "has_keys": True,
                        "category_match": True,
                        "priority_match": False,
                        "exact_match": False,
                    },
                }
            )

        eval_report = {
            "model": trial_config["model"]["name"],
            "adapter": str(adapter_dir),
            "eval_path": str(eval_path),
            "samples": 3,
            "valid_json_rate": valid_json_rate,
            "schema_ok_rate": schema_ok_rate,
            "category_acc": category_acc,
            "priority_acc": priority_acc,
            "exact_match_rate": exact_match_rate,
            "avg_latency_sec": 0.01,
            "peak_vram_gb": 0.0,
            "failures": failures,
            "dry_run": True,
        }
        (trial_dir / "eval.json").write_text(
            json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return TrialResult(eval_report=eval_report, train_meta=train_meta)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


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
    """Run or resume an Optuna HPO study."""
    hpo_cfg = load_yaml(hpo_config_path)
    base_cfg = load_yaml(hpo_cfg["base_config"])
    validate_hpo_config(hpo_cfg, base_cfg)

    dev_path = Path(hpo_cfg["dev_path"])
    if not dry_run and not dev_path.exists():
        raise FileNotFoundError(f"Development dataset not found: {dev_path}")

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
        executor if executor is not None else (DryRunTrialExecutor() if dry_run else SubprocessTrialExecutor())
    )
    alpha_multiplier = hpo_cfg.get("lora_alpha_multiplier")
    weights = {k: float(v) for k, v in hpo_cfg["objective"]["weights"].items()}
    timeout_sec = int(hpo_cfg.get("trial_timeout_sec", 1800))
    keep_top_k = int(hpo_cfg.get("keep_top_k_adapters", 2))
    effective_n_trials = int(n_trials if n_trials is not None else hpo_cfg.get("n_trials", 12))

    def objective(trial: optuna.Trial) -> float:
        trial_dir = study_output_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        params = suggest_params(trial, search_space)
        trial_cfg = build_trial_config(base_cfg, params, alpha_multiplier)
        trial_config_path = save_yaml(trial_dir / "trial_config.yaml", trial_cfg)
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
            error_log_path = trial_dir / "error.log"
            error_log_path.write_text(exc.log_text or str(exc), encoding="utf-8")
            upload_trial_artifacts(artifact_store, trial, [error_log_path])
            remove_heavy_trial_dirs(trial_dir)
            raise

        failures_path = trial_dir / "failures.jsonl"
        n_failures = write_failures_jsonl(result.eval_report, failures_path)
        upload_trial_artifacts(artifact_store, trial, [trial_dir / "eval.json", failures_path])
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
    """Materialize the best (or specified) trial parameters into a standalone config YAML."""
    hpo_cfg = load_yaml(hpo_config_path)
    base_cfg = load_yaml(hpo_cfg["base_config"])
    study = optuna.load_study(
        study_name=str(hpo_cfg["study_name"]),
        storage=create_storage(resolve_storage_url(storage_url)),
    )

    if trial_number is None:
        complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if not complete_trials:
            raise ValueError(f"No completed trials found in study '{study.study_name}'")
        target = study.best_trial
    else:
        matches = [t for t in study.trials if t.number == trial_number]
        if not matches:
            raise ValueError(f"Trial #{trial_number} not found in study '{study.study_name}'")
        target = matches[0]
        if target.state != TrialState.COMPLETE:
            raise ValueError(
                f"Trial #{trial_number} is in state {target.state.name}, expected COMPLETE"
            )

    promoted_cfg = build_trial_config(
        base_cfg, target.params, hpo_cfg.get("lora_alpha_multiplier")
    )
    header = (
        f"# Promoted from HPO study '{study.study_name}' "
        f"trial #{target.number} (score={target.value})"
    )
    return save_yaml(out_path, promoted_cfg, header_comment=header)


def _export_sqlite_storage(url: URL, dst_path: Path) -> Path:
    if not url.database or url.database == ":memory:":
        safe_url = url.render_as_string(hide_password=True)
        raise ValueError(f"SQLite export requires a file-backed database, got: {safe_url}")

    src_path = Path(url.database).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {src_path}")

    if src_path == dst_path:
        raise ValueError("Destination backup path must differ from source database path")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        with contextlib.closing(sqlite3.connect(str(src_path), timeout=30.0)) as src_conn:
            src_conn.execute("PRAGMA busy_timeout=30000;")
            with contextlib.closing(sqlite3.connect(str(tmp_path), timeout=30.0)) as dst_conn:
                src_conn.backup(dst_conn)
        tmp_path.replace(dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dst_path


def _export_postgres_storage(
    url: URL,
    dst_path: Path,
    *,
    pg_dump_bin: str,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> Path:
    if not url.database:
        safe_url = url.render_as_string(hide_password=True)
        raise ValueError(f"PostgreSQL storage URL requires a database name: {safe_url}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [pg_dump_bin, "--no-owner", "--no-privileges", "--file", str(tmp_path)]
    if url.host:
        cmd.extend(["--host", url.host])
    if url.port is not None:
        cmd.extend(["--port", str(url.port)])
    if url.username:
        cmd.extend(["--username", url.username])
    cmd.extend(["--dbname", url.database])

    env = os.environ.copy()
    if url.password is not None:
        env["PGPASSWORD"] = url.password

    try:
        try:
            proc = runner(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"'{pg_dump_bin}' not found. Ensure postgresql-client is installed "
                "(rebuild the container if needed)."
            ) from exc

        if proc.returncode != 0:
            details = (proc.stderr or proc.stdout or "").strip()
            msg = f"pg_dump failed with exit code {proc.returncode}"
            if details:
                msg = f"{msg}: {details}"
            raise RuntimeError(msg)

        tmp_path.replace(dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dst_path


def export_storage(
    out_path: str | Path,
    *,
    storage_url: str | None = None,
    pg_dump_bin: str = "pg_dump",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Path:
    """Create a consistent backup of an Optuna PostgreSQL or SQLite storage database."""
    resolved_url = resolve_storage_url(storage_url)
    url = make_url(resolved_url)
    dst_path = Path(out_path).resolve()

    if url.drivername.startswith("postgresql"):
        return _export_postgres_storage(
            url, dst_path, pg_dump_bin=pg_dump_bin, runner=runner
        )
    if url.drivername.startswith("sqlite") and url.database and url.database != ":memory:":
        return _export_sqlite_storage(url, dst_path)

    safe_url = url.render_as_string(hide_password=True)
    raise ValueError(
        f"export only supports PostgreSQL or file-backed SQLite storage URLs, got: {safe_url}"
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optuna HPO orchestrator for slm-poc-template")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run or resume an HPO study")
    run_p.add_argument("--hpo-config", required=True, help="Path to HPO YAML config")
    run_p.add_argument("--n-trials", type=int, default=None, help="Override n_trials in YAML")
    run_p.add_argument("--storage", default=None, help="Override Optuna storage URL")
    run_p.add_argument("--artifact-dir", default=None, help="Override Optuna artifact directory")
    run_p.add_argument(
        "--output-root", default=DEFAULT_OUTPUT_ROOT, help="Base directory for trial outputs"
    )
    run_p.add_argument(
        "--dry-run", action="store_true", help="Run deterministic GPU-free pipeline simulation"
    )

    promote_p = subparsers.add_parser("promote", help="Promote a trial to a standard config YAML")
    promote_p.add_argument("--hpo-config", required=True, help="Path to HPO YAML config")
    promote_p.add_argument("--out", required=True, help="Output YAML path")
    promote_p.add_argument(
        "--trial-number", type=int, default=None, help="Trial number (defaults to best_trial)"
    )
    promote_p.add_argument("--storage", default=None, help="Override Optuna storage URL")

    export_p = subparsers.add_parser(
        "export", help="Export a backup of PostgreSQL or SQLite study DB"
    )
    export_p.add_argument(
        "--out", required=True, help="Destination backup path (e.g. study_backup.sql)"
    )
    export_p.add_argument("--storage", default=None, help="Override Optuna storage URL")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            study = run_hpo(
                args.hpo_config,
                n_trials=args.n_trials,
                storage_url=args.storage,
                artifact_dir=args.artifact_dir,
                output_root=args.output_root,
                dry_run=args.dry_run,
            )
            complete_count = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
            summary: dict[str, Any] = {
                "study_name": study.study_name,
                "total_trials": len(study.trials),
                "complete_trials": complete_count,
            }
            if complete_count > 0:
                summary["best_trial"] = study.best_trial.number
                summary["best_value"] = study.best_trial.value
                summary["best_params"] = study.best_trial.params
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

        if args.command == "promote":
            out_path = promote_trial(
                args.hpo_config,
                args.out,
                trial_number=args.trial_number,
                storage_url=args.storage,
            )
            print(json.dumps({"promoted_config": str(out_path)}, ensure_ascii=False))
            return 0

        if args.command == "export":
            dst_path = export_storage(args.out, storage_url=args.storage)
            print(json.dumps({"exported_db": str(dst_path)}, ensure_ascii=False))
            return 0
    except Exception as exc:
        print(f"[hpo] Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
