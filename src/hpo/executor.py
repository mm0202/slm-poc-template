from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.hpo.storage import (
    EVAL_LOG_FILENAME,
    EVAL_REPORT_FILENAME,
    TRAIN_LOG_FILENAME,
    TRAIN_META_FILENAME,
)

DEFAULT_TRAIN_PY = "/opt/venv-train/bin/python"
DEFAULT_EVAL_PY = "/opt/venv-eval/bin/python"

_OOM_PATTERN = re.compile(
    r"cuda out of memory|out of memory|outofmemoryerror|cublas_status_alloc_failed|\boom\b",
    re.IGNORECASE,
)


class TrialExecutionError(RuntimeError):
    """試行サブプロセスが失敗またはタイムアウトした際に送出される例外。"""

    def __init__(self, error_type: str, message: str, log_text: str = "") -> None:
        super().__init__(message)
        self.error_type = error_type
        self.log_text = log_text


@dataclass(frozen=True)
class TrialResult:
    """完了した試行から収集した構造化出力。"""

    eval_report: dict[str, Any]
    train_meta: dict[str, Any]


class TrialExecutor(Protocol):
    """隔離された 1 件の HPO 試行を実行するためのプロトコル。"""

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


def classify_error(stage: str, stderr: str, *, timed_out: bool = False) -> str:
    if timed_out:
        return "TIMEOUT"
    if _OOM_PATTERN.search(stderr):
        return "OOM"
    return "TRAIN_ERROR" if stage == "train" else "EVAL_ERROR"


def tail_text(text: str, max_chars: int = 16000) -> str:
    if len(text) <= max_chars:
        return text
    return f"...(先頭を省略)\n{text[-max_chars:]}"


class SubprocessTrialExecutor:
    """サブプロセス経由で隔離された仮想環境にて学習・評価を実行する。"""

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
        log_path: Path | None = None,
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
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            log_text = tail_text(
                f"[{stage}] {timeout_sec:.1f}秒でタイムアウトしました\n"
                f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
            )
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(log_text, encoding="utf-8")
            raise TrialExecutionError(
                "TIMEOUT", f"{stage} がタイムアウトしました", log_text=log_text
            ) from exc

        stdout_text = proc.stdout or ""
        stderr_text = proc.stderr or ""
        if proc.returncode != 0:
            error_type = classify_error(stage, f"{stderr_text}\n{stdout_text}")
            log_text = tail_text(
                f"[{stage}] exit_code={proc.returncode} error_type={error_type}\n"
                f"--- stdout ---\n{stdout_text}\n"
                f"--- stderr ---\n{stderr_text}"
            )
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(log_text, encoding="utf-8")
            raise TrialExecutionError(
                error_type,
                f"{stage} が終了コード {proc.returncode} で失敗しました ({error_type})",
                log_text=log_text,
            )

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                tail_text(
                    f"[{stage}] exit_code=0\n"
                    f"--- stdout ---\n{stdout_text}\n"
                    f"--- stderr ---\n{stderr_text}"
                ),
                encoding="utf-8",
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
        self._run_stage(
            stage="train",
            cmd=train_cmd,
            timeout_sec=deadline - time.monotonic(),
            log_path=trial_dir / TRAIN_LOG_FILENAME,
        )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TrialExecutionError("TIMEOUT", "評価開始前に試行のタイムアウト時間に達しました")

        report_path = trial_dir / EVAL_REPORT_FILENAME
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
        self._run_stage(
            stage="eval",
            cmd=eval_cmd,
            timeout_sec=remaining,
            log_path=trial_dir / EVAL_LOG_FILENAME,
        )

        if not report_path.exists():
            raise TrialExecutionError("EVAL_ERROR", f"評価レポートが見つかりません: {report_path}")
        train_meta_path = trial_dir / TRAIN_META_FILENAME
        eval_report = json.loads(report_path.read_text(encoding="utf-8"))
        train_meta = (
            json.loads(train_meta_path.read_text(encoding="utf-8"))
            if train_meta_path.exists()
            else {}
        )
        return TrialResult(eval_report=eval_report, train_meta=train_meta)


class DryRunTrialExecutor:
    """HPO パイプラインをエンドツーエンドで検証するための GPU 不要な決定論的エグゼキュータ。"""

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

        # lr=2e-4, r=16, grad_acc=4, max_steps=40 付近で最大化する決定論的な擬似スコア
        lr_penalty = abs(lr - 2.0e-4) / 1.0e-3
        r_bonus = {8: 0.04, 16: 0.08, 32: 0.06}.get(r, 0.02)
        acc_bonus = {2: 0.02, 4: 0.05, 8: 0.03}.get(grad_acc, 0.01)
        step_bonus = min(0.08, max_steps / 500.0)
        base_quality = max(
            0.2,
            min(0.98, 0.72 + r_bonus + acc_bonus + step_bonus - 0.25 * lr_penalty),
        )

        valid_json_rate = round(min(1.0, base_quality + 0.15), 3)
        schema_ok_rate = round(min(valid_json_rate, base_quality + 0.10), 3)
        category_acc = round(min(schema_ok_rate, base_quality + 0.05), 3)
        priority_acc = round(max(0.0, base_quality - 0.10), 3)
        exact_match_rate = round(min(category_acc, priority_acc), 3)

        adapter_dir = trial_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_cfg = {
            "peft_type": "LORA",
            "r": r,
            "lora_alpha": trial_config["lora"]["alpha"],
        }
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(adapter_cfg, indent=2),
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
        (trial_dir / TRAIN_META_FILENAME).write_text(
            json.dumps(train_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        failures = []
        if exact_match_rate < 1.0:
            failures.append(
                {
                    "id": 0,
                    "input": f"ドライラン用サンプル (trial {trial_number})",
                    "expected": {"category": "billing", "priority": "medium"},
                    "raw_output": (
                        '{"category": "billing", "priority": "high", "summary": "ドライラン"}'
                    ),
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
        (trial_dir / EVAL_REPORT_FILENAME).write_text(
            json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return TrialResult(eval_report=eval_report, train_meta=train_meta)
