from __future__ import annotations

from src.config_io import load_yaml, save_yaml
from src.hpo.cli import build_parser, main
from src.hpo.config import (
    build_trial_config,
    extract_baseline_params,
    get_nested_value,
    set_nested_value,
    suggest_params,
    validate_hpo_config,
)
from src.hpo.executor import (
    DEFAULT_EVAL_PY,
    DEFAULT_TRAIN_PY,
    DryRunTrialExecutor,
    SubprocessTrialExecutor,
    TrialExecutionError,
    TrialExecutor,
    TrialResult,
    classify_error,
    tail_text,
)
from src.hpo.export import export_storage
from src.hpo.runner import (
    compute_objective_score,
    promote_trial,
    record_fixed_trial_attrs,
    record_metric_trial_attrs,
    run_hpo,
    upload_trial_artifacts,
    write_failures_jsonl,
)
from src.hpo.storage import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_STORAGE_URL,
    create_storage,
    get_trial_dir,
    prune_trial_adapters,
    remove_heavy_trial_dirs,
    resolve_artifact_dir,
    resolve_storage_url,
)

__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_EVAL_PY",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_STORAGE_URL",
    "DEFAULT_TRAIN_PY",
    "DryRunTrialExecutor",
    "SubprocessTrialExecutor",
    "TrialExecutionError",
    "TrialExecutor",
    "TrialResult",
    "build_parser",
    "build_trial_config",
    "classify_error",
    "compute_objective_score",
    "create_storage",
    "export_storage",
    "extract_baseline_params",
    "get_nested_value",
    "get_trial_dir",
    "load_yaml",
    "main",
    "promote_trial",
    "prune_trial_adapters",
    "record_fixed_trial_attrs",
    "record_metric_trial_attrs",
    "remove_heavy_trial_dirs",
    "resolve_artifact_dir",
    "resolve_storage_url",
    "run_hpo",
    "save_yaml",
    "set_nested_value",
    "suggest_params",
    "tail_text",
    "upload_trial_artifacts",
    "validate_hpo_config",
    "write_failures_jsonl",
]
