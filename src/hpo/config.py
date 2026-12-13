from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import optuna

from src.config_io import load_yaml, save_yaml

SUPPORTED_PARAM_TYPES = {"float", "int", "categorical"}

__all__ = [
    "SUPPORTED_PARAM_TYPES",
    "build_trial_config",
    "extract_baseline_params",
    "get_nested_value",
    "load_yaml",
    "save_yaml",
    "set_nested_value",
    "suggest_params",
    "validate_hpo_config",
]


def get_nested_value(cfg: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"base_config にキー '{dotted_key}' が存在しません")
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


def validate_hpo_config(hpo_cfg: dict[str, Any], base_cfg: dict[str, Any]) -> None:
    """HPO 設定の契約を検証し、dev/eval データ間のリークを防止する。"""
    study_name = hpo_cfg.get("study_name")
    if not isinstance(study_name, str) or not study_name.strip():
        raise ValueError("hpo_config.study_name は空でない文字列で指定してください")

    dev_path_raw = hpo_cfg.get("dev_path")
    if not isinstance(dev_path_raw, str) or not dev_path_raw.strip():
        raise ValueError("hpo_config.dev_path は空でない文字列で指定してください")

    dev_resolved = Path(dev_path_raw).resolve()
    eval_path_raw = get_nested_value(base_cfg, "data.eval_path")
    if dev_resolved == Path(str(eval_path_raw)).resolve():
        raise ValueError(
            f"データリークを検出しました: dev_path ({dev_path_raw}) が "
            f"base_config.data.eval_path ({eval_path_raw}) と同一ファイルを指しています"
        )
    train_path_raw = get_nested_value(base_cfg, "data.train_path")
    if dev_resolved == Path(str(train_path_raw)).resolve():
        raise ValueError(
            f"データリークを検出しました: dev_path ({dev_path_raw}) が "
            f"base_config.data.train_path ({train_path_raw}) と同一ファイルを指しています"
        )

    weights = hpo_cfg.get("objective", {}).get("weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("hpo_config.objective.weights は空でないマッピングで指定してください")
    total_weight = 0.0
    for metric, weight in weights.items():
        w = float(weight)
        if w < 0.0:
            raise ValueError(
                f"目的関数の重み '{metric}' は 0 以上で指定してください（指定値: {w}）"
            )
        total_weight += w
    if total_weight <= 0.0:
        raise ValueError("objective.weights の合計は 0 より大きくしてください")

    search_space = hpo_cfg.get("search_space")
    if not isinstance(search_space, dict) or not search_space:
        raise ValueError("hpo_config.search_space は空でないマッピングで指定してください")

    for name, spec in search_space.items():
        if not isinstance(spec, dict):
            raise ValueError(f"search_space['{name}'] はマッピングで指定してください")
        ptype = spec.get("type")
        if ptype not in SUPPORTED_PARAM_TYPES:
            raise ValueError(
                f"'{name}' のパラメータ型 '{ptype}' は未対応です。"
                f"次のいずれかを指定してください: {sorted(SUPPORTED_PARAM_TYPES)}"
            )
        if ptype in {"float", "int"}:
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"search_space['{name}'] には 'low' と 'high' が必要です")
            low = float(spec["low"]) if ptype == "float" else int(spec["low"])
            high = float(spec["high"]) if ptype == "float" else int(spec["high"])
            if low >= high:
                raise ValueError(
                    f"search_space['{name}'] は low < high である必要があります（{low} >= {high}）"
                )
            if ptype == "float":
                is_log = bool(spec.get("log", False))
                has_step = spec.get("step") is not None
                if is_log and low <= 0.0:
                    raise ValueError(
                        f"log=True の search_space['{name}'] は low > 0 である必要があります"
                    )
                if is_log and has_step:
                    raise ValueError(
                        f"search_space['{name}'] で log=True と step は併用できません"
                    )
                if has_step and float(spec["step"]) <= 0.0:
                    raise ValueError(
                        f"search_space['{name}'] の step は 0 より大きい値が必要です"
                    )
            else:
                step_int = int(spec.get("step", 1))
                if step_int <= 0:
                    raise ValueError(
                        f"search_space['{name}'] の step は 1 以上である必要があります"
                    )
                if spec.get("log") and (low < 1 or step_int != 1):
                    raise ValueError(
                        f"log=True の int 型 search_space['{name}'] は "
                        "low >= 1 かつ step == 1 である必要があります"
                    )
        elif ptype == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"search_space['{name}'] には空でない 'choices' リストが必要です")

    alpha_multiplier = hpo_cfg.get("lora_alpha_multiplier")
    if alpha_multiplier is not None and float(alpha_multiplier) <= 0.0:
        raise ValueError("hpo_config.lora_alpha_multiplier は 0 より大きい値で指定してください")
    if int(hpo_cfg.get("n_trials", 1)) < 1:
        raise ValueError("hpo_config.n_trials は 1 以上で指定してください")
    if int(hpo_cfg.get("keep_top_k_adapters", 0)) < 0:
        raise ValueError("hpo_config.keep_top_k_adapters は 0 以上で指定してください")
    if int(hpo_cfg.get("trial_timeout_sec", 1)) <= 0:
        raise ValueError("hpo_config.trial_timeout_sec は 0 より大きい値で指定してください")


def extract_baseline_params(
    base_cfg: dict[str, Any], search_space: dict[str, Any]
) -> dict[str, Any]:
    """Trial 0 用に base_config からベースラインパラメータ値を抽出・検証する。"""
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        raw_val = get_nested_value(base_cfg, name)
        ptype = spec["type"]
        if ptype == "float":
            val = float(raw_val)
            low, high = float(spec["low"]), float(spec["high"])
            if not low <= val <= high:
                raise ValueError(
                    f"ベースライン値 '{name}'={val} が範囲 [{low}, {high}] の外にあります"
                )
            params[name] = val
        elif ptype == "int":
            val_int = int(raw_val)
            low_int, high_int = int(spec["low"]), int(spec["high"])
            step_int = int(spec.get("step", 1))
            if step_int <= 0:
                raise ValueError(f"search_space['{name}'] の step は 1 以上である必要があります")
            if not low_int <= val_int <= high_int or (val_int - low_int) % step_int != 0:
                raise ValueError(
                    f"ベースライン値 '{name}'={val_int} が範囲 [{low_int}, {high_int}] "
                    f"(step={step_int}) に適合しません"
                )
            params[name] = val_int
        elif ptype == "categorical":
            choices = spec["choices"]
            if raw_val not in choices:
                raise ValueError(
                    f"ベースライン値 '{name}'={raw_val!r} が choices {choices} に含まれていません"
                )
            params[name] = choices[choices.index(raw_val)]
    return params


def suggest_params(trial: optuna.Trial, search_space: dict[str, Any]) -> dict[str, Any]:
    """search_space に明示的に定義されたパラメータのみをサンプリングする。"""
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
    """base_cfg のディープコピーへサンプリング結果を適用し、lora.alpha を決定論的に算出する。"""
    cfg = copy.deepcopy(base_cfg)
    for dotted_key, value in params.items():
        set_nested_value(cfg, dotted_key, value)
    if "lora.r" in params and lora_alpha_multiplier is not None:
        linked_alpha = max(1, int(round(int(params["lora.r"]) * float(lora_alpha_multiplier))))
        set_nested_value(cfg, "lora.alpha", linked_alpha)
    return cfg
