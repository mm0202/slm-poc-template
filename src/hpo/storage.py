from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import optuna
from optuna.study import StudyDirection
from optuna.trial import TrialState
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url

DEFAULT_STORAGE_URL = "postgresql+psycopg2://optuna:optuna@postgres:5432/optuna"
DEFAULT_ARTIFACT_DIR = "/opt/optuna/artifacts"
DEFAULT_OUTPUT_ROOT = "outputs/hpo"

EVAL_REPORT_FILENAME = "eval.json"
TRAIN_META_FILENAME = "train_meta.json"
TRIAL_CONFIG_FILENAME = "trial_config.yaml"
FAILURES_FILENAME = "failures.jsonl"
ERROR_LOG_FILENAME = "error.log"
TRAIN_LOG_FILENAME = "train.log"
EVAL_LOG_FILENAME = "eval.log"

_HEAVY_TRIAL_DIRS = ("adapter", "merged_16bit", "checkpoints")


def get_trial_dir(study_output_dir: Path, trial_number: int) -> Path:
    """試行番号に対応する出力ディレクトリパスを返す。"""
    return study_output_dir / f"trial_{trial_number:04d}"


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
    """完了済み上位 K 件の試行のみアダプタを保持し、それ以外の重いディレクトリを削除する。"""
    trials = study.trials
    scored_trials: list[tuple[float, int]] = [
        (float(t.value), t.number)
        for t in trials
        if t.state == TrialState.COMPLETE and t.value is not None
    ]
    if study.direction == StudyDirection.MAXIMIZE:
        ranked = sorted(scored_trials, key=lambda item: (item[0], -item[1]), reverse=True)
    else:
        ranked = sorted(scored_trials, key=lambda item: (item[0], item[1]))
    keep_numbers = {trial_num for _, trial_num in ranked[: max(0, keep_top_k)]}

    for trial in trials:
        if trial.state == TrialState.RUNNING or trial.number in keep_numbers:
            continue
        remove_heavy_trial_dirs(get_trial_dir(study_output_dir, trial.number))
