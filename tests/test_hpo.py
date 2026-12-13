from __future__ import annotations

import ast
import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import optuna
import yaml
from optuna.artifacts import get_all_artifact_meta
from optuna.trial import TrialState

from src.hpo import (
    DEFAULT_STORAGE_URL,
    SubprocessTrialExecutor,
    TrialExecutionError,
    TrialResult,
    classify_error,
    create_storage,
    export_storage,
    load_yaml,
    promote_trial,
    run_hpo,
    validate_hpo_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHpoStructureAndContracts(unittest.TestCase):
    """構造・依存境界の検証（S-1, S-2, S-4, データ契約）。"""

    def test_s1_dependency_isolation(self) -> None:
        hpo_reqs = (
            (REPO_ROOT / "docker/requirements-hpo.in").read_text(encoding="utf-8").splitlines()
        )
        hpo_pkgs = {
            line.strip().split(">=")[0].split("==")[0].lower()
            for line in hpo_reqs
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertEqual(hpo_pkgs, {"optuna", "psycopg2-binary", "pyyaml"})

        for req_name in ("docker/requirements-train.in", "docker/requirements-eval.in"):
            text = (REPO_ROOT / req_name).read_text(encoding="utf-8").lower()
            self.assertNotIn("optuna", text)
            self.assertNotIn("psycopg2", text)

        self.assertIsNotNone(importlib.util.find_spec("optuna"))
        self.assertIsNotNone(importlib.util.find_spec("yaml"))
        for forbidden in ("torch", "unsloth", "transformers", "peft", "trl"):
            self.assertIsNone(
                importlib.util.find_spec(forbidden),
                f"ML パッケージ '{forbidden}' が HPO 用仮想環境に混入しています",
            )

    def test_s2_ast_import_boundary(self) -> None:
        py_files = sorted((REPO_ROOT / "src/hpo").rglob("*.py"))
        self.assertGreater(len(py_files), 0, "src/hpo 配下に Python ファイルが見つかりません")
        forbidden_roots = {
            "torch",
            "unsloth",
            "transformers",
            "peft",
            "trl",
            "src.train",
            "src.evaluate",
            "src.model_loader",
            "src.hf_utils",
        }
        violations: list[str] = []
        for py_file in py_files:
            rel_path = py_file.relative_to(REPO_ROOT)
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(rel_path))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)

            for mod in sorted(imported):
                if any(mod == bad or mod.startswith(f"{bad}.") for bad in forbidden_roots):
                    violations.append(f"{rel_path}: {mod}")

        self.assertEqual(
            violations, [], f"src/hpo に禁止された直接インポートがあります: {violations}"
        )

    def test_s4_compose_isolation_and_port_boundary(self) -> None:
        compose = load_yaml(REPO_ROOT / ".devcontainer/docker-compose.yml")
        services = compose["services"]

        self.assertIn("optuna_data", compose["volumes"])
        self.assertIn("optuna_postgres_data", compose["volumes"])
        self.assertIn("optuna_data:/opt/optuna", services["train"]["volumes"])
        self.assertEqual(
            services["train"]["depends_on"]["postgres"]["condition"], "service_healthy"
        )
        train_env = [str(item) for item in services["train"]["environment"]]
        self.assertTrue(
            any(
                item.startswith("OPTUNA_STORAGE_URL=") and "postgresql+psycopg2://" in item
                for item in train_env
            )
        )

        postgres = services["postgres"]
        self.assertEqual(postgres["image"], "postgres:16-alpine")
        self.assertEqual(postgres.get("restart"), "unless-stopped")
        self.assertNotIn("ports", postgres)
        self.assertIn("optuna_postgres_data:/var/lib/postgresql/data", postgres["volumes"])
        health_cmd = " ".join(str(x) for x in postgres["healthcheck"]["test"])
        self.assertIn("pg_isready", health_cmd)

        db_init = services["optuna-db-init"]
        self.assertEqual(db_init["image"], "ghcr.io/optuna/optuna-dashboard:v0.21.0")
        self.assertNotIn("profiles", db_init)
        self.assertNotIn("ports", db_init)
        self.assertEqual(db_init.get("restart"), "on-failure:5")
        self.assertEqual(db_init["depends_on"]["postgres"]["condition"], "service_healthy")
        self.assertIn("optuna_data:/opt/optuna", db_init["volumes"])
        db_init_env = [str(item) for item in db_init["environment"]]
        self.assertTrue(
            any(
                item.startswith("OPTUNA_STORAGE_URL=") and "postgresql+psycopg2://" in item
                for item in db_init_env
            )
        )
        self.assertEqual(db_init["entrypoint"], ["python3", "-c"])
        db_init_cmd = " ".join(str(x) for x in db_init["command"])
        self.assertIn("RDBStorage", db_init_cmd)
        self.assertIn("skip_compatibility_check=True", db_init_cmd)

        dashboard = services["optuna-dashboard"]
        self.assertEqual(dashboard["image"], "ghcr.io/optuna/optuna-dashboard:v0.21.0")
        self.assertNotIn("profiles", dashboard)
        self.assertEqual(dashboard.get("restart"), "unless-stopped")
        self.assertEqual(dashboard["depends_on"]["postgres"]["condition"], "service_healthy")
        self.assertEqual(
            dashboard["depends_on"]["optuna-db-init"]["condition"],
            "service_completed_successfully",
        )
        self.assertEqual(dashboard["ports"], ["127.0.0.1:8080:8080"])
        self.assertIn("optuna_data:/opt/optuna", dashboard["volumes"])
        cmd_str = " ".join(str(x) for x in dashboard["command"])
        self.assertIn("postgresql+psycopg2://", cmd_str)
        self.assertIn("--artifact-dir /opt/optuna/artifacts", cmd_str)

        devcontainer = json.loads(
            (REPO_ROOT / ".devcontainer/devcontainer.json").read_text(encoding="utf-8")
        )
        self.assertEqual(devcontainer["runServices"], ["postgres", "train", "optuna-dashboard"])
        self.assertEqual(devcontainer["shutdownAction"], "stopCompose")

    def test_dev_jsonl_schema_and_non_overlap(self) -> None:
        dev_rows = [
            json.loads(line)
            for line in (REPO_ROOT / "data/dev.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eval_rows = [
            json.loads(line)
            for line in (REPO_ROOT / "data/eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        train_rows = [
            json.loads(line)
            for line in (REPO_ROOT / "data/train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        self.assertEqual(len(dev_rows), 3)
        for row in dev_rows:
            self.assertIn("system", row)
            self.assertIn("input", row)
            self.assertIn("expected", row)
            self.assertIn("category", row["expected"])
            self.assertIn("priority", row["expected"])

        dev_inputs = {r["input"] for r in dev_rows}
        eval_inputs = {r["input"] for r in eval_rows}
        train_inputs = {
            msg["content"]
            for r in train_rows
            for msg in r["messages"]
            if msg["role"] == "user"
        }
        self.assertTrue(dev_inputs.isdisjoint(eval_inputs))
        self.assertTrue(dev_inputs.isdisjoint(train_inputs))


class TestHpoBehavior(unittest.TestCase):
    """GPU 不要の振る舞い検証（B-1〜B-5）。"""

    def _write_temp_configs(
        self,
        tmp: Path,
        *,
        dev_path: str | None = None,
        lora_alpha_multiplier: float = 1.0,
        keep_top_k_adapters: int = 2,
    ) -> tuple[Path, Path]:
        base_cfg = load_yaml(REPO_ROOT / "configs/sample_json_extraction.yaml")
        base_cfg["data"]["train_path"] = str((REPO_ROOT / "data/train.jsonl").resolve())
        base_cfg["data"]["eval_path"] = str((REPO_ROOT / "data/eval.jsonl").resolve())
        base_cfg_path = tmp / "base_config.yaml"
        base_cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

        hpo_cfg = load_yaml(REPO_ROOT / "configs/hpo_sample.yaml")
        hpo_cfg["base_config"] = str(base_cfg_path)
        hpo_cfg["dev_path"] = dev_path or str((REPO_ROOT / "data/dev.jsonl").resolve())
        hpo_cfg["lora_alpha_multiplier"] = lora_alpha_multiplier
        hpo_cfg["keep_top_k_adapters"] = keep_top_k_adapters
        hpo_cfg_path = tmp / "hpo_config.yaml"
        hpo_cfg_path.write_text(yaml.safe_dump(hpo_cfg, sort_keys=False), encoding="utf-8")
        return hpo_cfg_path, base_cfg_path

    def test_b1_dry_run_e2e_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hpo_cfg_path, base_cfg_path = self._write_temp_configs(tmp)
            base_cfg = load_yaml(base_cfg_path)
            db_path = tmp / "optuna/study.db"
            storage_url = f"sqlite:///{db_path}"
            artifact_dir = tmp / "artifacts"
            output_root = tmp / "outputs/hpo"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.hpo",
                    "run",
                    "--hpo-config",
                    str(hpo_cfg_path),
                    "--n-trials",
                    "4",
                    "--storage",
                    storage_url,
                    "--artifact-dir",
                    str(artifact_dir),
                    "--output-root",
                    str(output_root),
                    "--dry-run",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

            with sqlite3.connect(str(db_path)) as conn:
                journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(journal_mode.lower(), "wal")

            study = optuna.load_study(
                study_name="inquiry_json_extraction_v1", storage=storage_url
            )
            self.assertEqual(len(study.trials), 4)
            self.assertTrue(all(t.state == TrialState.COMPLETE for t in study.trials))

            # Trial 0 は base_config の既定値と一致し、固定フィールドは探索対象に含まれない
            t0 = study.trials[0]
            self.assertAlmostEqual(
                float(t0.params["training.learning_rate"]),
                float(base_cfg["training"]["learning_rate"]),
            )
            self.assertEqual(t0.params["lora.r"], base_cfg["lora"]["r"])
            self.assertEqual(
                t0.params["training.gradient_accumulation_steps"],
                base_cfg["training"]["gradient_accumulation_steps"],
            )
            self.assertEqual(t0.params["training.max_steps"], base_cfg["training"]["max_steps"])
            self.assertEqual(set(t0.params.keys()), {
                "training.learning_rate",
                "lora.r",
                "training.gradient_accumulation_steps",
                "training.max_steps",
            })
            self.assertEqual(t0.user_attrs["lora_alpha"], 16)
            self.assertEqual(t0.user_attrs["seed"], base_cfg["training"]["seed"])
            self.assertEqual(t0.user_attrs["load_in_4bit"], base_cfg["model"]["load_in_4bit"])

            # 各試行ではモデル重みを除いた軽量テキスト Artifact のみ登録される
            study_out = output_root / "inquiry_json_extraction_v1"
            for trial in study.trials:
                metas = get_all_artifact_meta(trial, storage=study._storage)
                filenames = {m.filename for m in metas}
                self.assertEqual(filenames, {"trial_config.yaml", "eval.json", "failures.jsonl"})

                tdir = study_out / f"trial_{trial.number:04d}"
                for keep_file in (
                    "trial_config.yaml",
                    "train_meta.json",
                    "eval.json",
                    "failures.jsonl",
                ):
                    self.assertTrue(
                        (tdir / keep_file).exists(), f"{tdir} に {keep_file} が存在しません"
                    )

            # 残存するアダプタディレクトリは最大 keep_top_k_adapters (2) 件まで
            remaining_adapters = list(study_out.glob("trial_*/adapter"))
            self.assertLessEqual(len(remaining_adapters), 2)
            self.assertGreater(len(remaining_adapters), 0)

            # 同一 Study を再開すると Trial 0 を再投入せず 1 試行だけ追加される
            resumed = run_hpo(
                hpo_cfg_path,
                n_trials=1,
                storage_url=storage_url,
                artifact_dir=artifact_dir,
                output_root=output_root,
                dry_run=True,
            )
            self.assertEqual(len(resumed.trials), 5)

    def test_b2_leak_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            eval_abs = str((REPO_ROOT / "data/eval.jsonl").resolve())
            hpo_cfg_path, _ = self._write_temp_configs(tmp, dev_path=eval_abs)
            db_path = tmp / "leak.db"

            with self.assertRaises(ValueError) as ctx:
                run_hpo(
                    hpo_cfg_path,
                    n_trials=2,
                    storage_url=f"sqlite:///{db_path}",
                    artifact_dir=tmp / "artifacts",
                    output_root=tmp / "outputs",
                    dry_run=True,
                )
            self.assertIn("データリーク", str(ctx.exception))
            self.assertFalse(
                db_path.exists(), "データリーク時は Study DB や試行が作成されてはいけません"
            )

    def test_b3_oom_and_subprocess_failure_resilience(self) -> None:
        # 1. 4 区分すべてのエラー分類を単体検証
        self.assertEqual(
            classify_error("train", "torch.OutOfMemoryError: CUDA out of memory"),
            "OOM",
        )
        self.assertEqual(classify_error("eval", "RuntimeError: CUBLAS_STATUS_ALLOC_FAILED"), "OOM")
        self.assertEqual(classify_error("train", "", timed_out=True), "TIMEOUT")
        self.assertEqual(classify_error("train", "ValueError: bad dataset"), "TRAIN_ERROR")
        self.assertEqual(classify_error("eval", "KeyError: expected"), "EVAL_ERROR")

        # 2. モック runner による SubprocessTrialExecutor のエラー種別マッピング検証
        def fake_oom_runner(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["python"], returncode=1, stdout="", stderr="CUDA out of memory"
            )

        executor_oom = SubprocessTrialExecutor(runner=fake_oom_runner)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with self.assertRaises(TrialExecutionError) as exc_ctx:
                executor_oom.run(
                    trial_number=0,
                    trial_config={},
                    trial_config_path=tmp / "cfg.yaml",
                    trial_dir=tmp,
                    eval_path=tmp / "dev.jsonl",
                    timeout_sec=10,
                )
            self.assertEqual(exc_ctx.exception.error_type, "OOM")

        # 3. エンドツーエンドの耐障害性検証: Trial 1 が OOM で失敗しても Trial 0/2/3 は正常完了する
        class FailOnceExecutor:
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
                del trial_config, trial_config_path, eval_path, timeout_sec
                if trial_number == 1:
                    (trial_dir / "adapter").mkdir(parents=True, exist_ok=True)
                    raise TrialExecutionError(
                        "OOM", "テスト用の疑似 OOM", log_text="CUDA out of memory"
                    )
                (trial_dir / "adapter").mkdir(parents=True, exist_ok=True)
                train_meta = {"train_loss": 0.4, "elapsed_sec": 0.1, "peak_vram_gb": 1.0}
                eval_report = {
                    "valid_json_rate": 1.0,
                    "schema_ok_rate": 1.0,
                    "category_acc": 1.0,
                    "priority_acc": 0.5,
                    "exact_match_rate": 0.5,
                    "avg_latency_sec": 0.1,
                    "peak_vram_gb": 1.0,
                    "failures": [],
                }
                (trial_dir / "train_meta.json").write_text(json.dumps(train_meta), encoding="utf-8")
                (trial_dir / "eval.json").write_text(json.dumps(eval_report), encoding="utf-8")
                return TrialResult(eval_report=eval_report, train_meta=train_meta)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hpo_cfg_path, _ = self._write_temp_configs(tmp)
            storage_url = f"sqlite:///{tmp / 'study.db'}"
            study = run_hpo(
                hpo_cfg_path,
                n_trials=4,
                storage_url=storage_url,
                artifact_dir=tmp / "artifacts",
                output_root=tmp / "outputs",
                executor=FailOnceExecutor(),
            )
            self.assertEqual(len(study.trials), 4)
            states = {t.number: t.state for t in study.trials}
            self.assertEqual(states[1], TrialState.FAIL)
            self.assertEqual(study.trials[1].user_attrs["error_type"], "OOM")
            self.assertEqual(states[0], TrialState.COMPLETE)
            self.assertEqual(states[2], TrialState.COMPLETE)
            self.assertEqual(states[3], TrialState.COMPLETE)

            t1_artifacts = {
                m.filename for m in get_all_artifact_meta(study.trials[1], storage=study._storage)
            }
            self.assertIn("error.log", t1_artifacts)
            self.assertFalse(
                (tmp / "outputs/inquiry_json_extraction_v1/trial_0001/adapter").exists()
            )

    def test_b4_promote_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hpo_cfg_path, base_cfg_path = self._write_temp_configs(
                tmp, lora_alpha_multiplier=2.0
            )
            base_cfg = load_yaml(base_cfg_path)
            storage_url = f"sqlite:///{tmp / 'study.db'}"

            study = run_hpo(
                hpo_cfg_path,
                n_trials=4,
                storage_url=storage_url,
                artifact_dir=tmp / "artifacts",
                output_root=tmp / "outputs",
                dry_run=True,
            )

            best_out = tmp / "best.yaml"
            promote_trial(hpo_cfg_path, best_out, storage_url=storage_url)
            promoted = load_yaml(best_out)

            # 標準スキーマを維持し、Optuna 専用キーを含まず、eval_path も変更されない
            self.assertEqual(set(promoted.keys()), set(base_cfg.keys()))
            self.assertEqual(promoted["data"]["eval_path"], base_cfg["data"]["eval_path"])
            self.assertNotIn("search_space", promoted)
            self.assertNotIn("study_name", promoted)

            best_params = study.best_trial.params
            self.assertAlmostEqual(
                float(promoted["training"]["learning_rate"]),
                float(best_params["training.learning_rate"]),
            )
            self.assertEqual(promoted["lora"]["r"], best_params["lora.r"])
            self.assertEqual(promoted["lora"]["alpha"], int(best_params["lora.r"]) * 2)
            self.assertEqual(
                promoted["training"]["gradient_accumulation_steps"],
                best_params["training.gradient_accumulation_steps"],
            )
            self.assertEqual(promoted["training"]["max_steps"], best_params["training.max_steps"])

            # 試行番号を指定した昇格
            trial0_out = tmp / "trial0.yaml"
            promote_trial(hpo_cfg_path, trial0_out, trial_number=0, storage_url=storage_url)
            promoted0 = load_yaml(trial0_out)
            self.assertEqual(promoted0["lora"]["r"], base_cfg["lora"]["r"])

            # DB スナップショットをエクスポートし、独立した接続から内容を検証
            backup_path = tmp / "backup/study_backup.db"
            export_storage(backup_path, storage_url=storage_url)
            self.assertTrue(backup_path.exists())

            exported_study = optuna.load_study(
                study_name="inquiry_json_extraction_v1",
                storage=f"sqlite:///{backup_path}",
            )
            self.assertEqual(len(exported_study.trials), len(study.trials))

            # 未対応ストレージへのエクスポートは非ゼロ終了し、パスワードを露出しない
            bad_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.hpo",
                    "export",
                    "--out",
                    str(tmp / "unused.sql"),
                    "--storage",
                    "mysql://user:secret_pass@localhost:3306/optuna",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("postgresql", bad_proc.stderr.lower())
            self.assertNotIn("secret_pass", bad_proc.stderr)

    def test_b5_postgres_storage_and_export(self) -> None:
        self.assertTrue(DEFAULT_STORAGE_URL.startswith("postgresql+psycopg2://"))

        with patch("src.hpo.storage.optuna.storages.RDBStorage") as mock_rdb:
            create_storage(DEFAULT_STORAGE_URL)
            mock_rdb.assert_called_once_with(
                url=DEFAULT_STORAGE_URL,
                engine_kwargs={"pool_pre_ping": True},
                heartbeat_interval=60,
                grace_period=300,
            )

        pg_url = "postgresql+psycopg2://optuna_user:s3cr3t@pg-host:5433/optuna_db"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_sql = tmp / "backup/study_backup.sql"
            captured: dict[str, Any] = {}

            def fake_pg_dump(
                cmd: list[str], *, env: dict[str, str], **_kwargs: Any
            ) -> subprocess.CompletedProcess[str]:
                captured["cmd"] = cmd
                captured["env"] = env
                file_idx = cmd.index("--file") + 1
                Path(cmd[file_idx]).write_text("-- PostgreSQL dump\n", encoding="utf-8")
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            exported = export_storage(out_sql, storage_url=pg_url, runner=fake_pg_dump)
            self.assertEqual(exported, out_sql.resolve())
            self.assertTrue(out_sql.exists())
            self.assertEqual(out_sql.read_text(encoding="utf-8"), "-- PostgreSQL dump\n")
            self.assertFalse(out_sql.with_suffix(".sql.tmp").exists())

            cmd = captured["cmd"]
            self.assertEqual(cmd[0], "pg_dump")
            self.assertIn("--no-owner", cmd)
            self.assertIn("--no-privileges", cmd)
            self.assertIn("--host", cmd)
            self.assertEqual(cmd[cmd.index("--host") + 1], "pg-host")
            self.assertIn("--port", cmd)
            self.assertEqual(cmd[cmd.index("--port") + 1], "5433")
            self.assertIn("--username", cmd)
            self.assertEqual(cmd[cmd.index("--username") + 1], "optuna_user")
            self.assertIn("--dbname", cmd)
            self.assertEqual(cmd[cmd.index("--dbname") + 1], "optuna_db")
            self.assertNotIn("s3cr3t", " ".join(cmd))
            self.assertEqual(captured["env"].get("PGPASSWORD"), "s3cr3t")

            # 失敗時は一時ファイルを削除し RuntimeError を送出する
            fail_sql = tmp / "backup/failed.sql"

            def fake_pg_dump_fail(
                cmd: list[str], **_kwargs: Any
            ) -> subprocess.CompletedProcess[str]:
                file_idx = cmd.index("--file") + 1
                Path(cmd[file_idx]).write_text("partial", encoding="utf-8")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout="", stderr="connection refused"
                )

            with self.assertRaises(RuntimeError) as fail_ctx:
                export_storage(fail_sql, storage_url=pg_url, runner=fake_pg_dump_fail)
            self.assertIn("connection refused", str(fail_ctx.exception))
            self.assertFalse(fail_sql.exists())
            self.assertFalse(fail_sql.with_suffix(".sql.tmp").exists())

            # pg_dump バイナリ未導入時は分かりやすい RuntimeError を送出する
            def fake_pg_dump_missing(
                *_args: Any, **_kwargs: Any
            ) -> subprocess.CompletedProcess[str]:
                raise FileNotFoundError("pg_dump")

            with self.assertRaises(RuntimeError) as missing_ctx:
                export_storage(fail_sql, storage_url=pg_url, runner=fake_pg_dump_missing)
            self.assertIn("postgresql-client", str(missing_ctx.exception))

    def test_b6_contract_validation_and_stage_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            train_abs = str((REPO_ROOT / "data/train.jsonl").resolve())
            hpo_cfg_path, base_cfg_path = self._write_temp_configs(tmp, dev_path=train_abs)
            db_path = tmp / "train_leak.db"

            # dev_path == train_path のリーク検出
            with self.assertRaises(ValueError) as ctx:
                run_hpo(
                    hpo_cfg_path,
                    n_trials=2,
                    storage_url=f"sqlite:///{db_path}",
                    artifact_dir=tmp / "artifacts",
                    output_root=tmp / "outputs",
                    dry_run=True,
                )
            self.assertIn("データリーク", str(ctx.exception))
            self.assertFalse(db_path.exists())

            # 各種不正探索空間・ハイパーパラメータの検証
            base_cfg = load_yaml(base_cfg_path)
            valid_hpo_cfg_path, _ = self._write_temp_configs(tmp)
            valid_hpo = load_yaml(valid_hpo_cfg_path)

            bad_int_step = json.loads(json.dumps(valid_hpo))
            bad_int_step["search_space"]["training.max_steps"]["step"] = 0
            with self.assertRaises(ValueError):
                validate_hpo_config(bad_int_step, base_cfg)

            bad_float_log_step = json.loads(json.dumps(valid_hpo))
            bad_float_log_step["search_space"]["training.learning_rate"]["step"] = 1e-4
            with self.assertRaises(ValueError):
                validate_hpo_config(bad_float_log_step, base_cfg)

            bad_multiplier = json.loads(json.dumps(valid_hpo))
            bad_multiplier["lora_alpha_multiplier"] = 0.0
            with self.assertRaises(ValueError):
                validate_hpo_config(bad_multiplier, base_cfg)

            with self.assertRaises(ValueError):
                run_hpo(
                    valid_hpo_cfg_path,
                    n_trials=0,
                    storage_url=f"sqlite:///{tmp / 'n0.db'}",
                    artifact_dir=tmp / "artifacts",
                    output_root=tmp / "outputs",
                    dry_run=True,
                )

            # stdout 側に出た OOM メッセージも OOM として検知されること
            def fake_stdout_oom(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                return subprocess.CompletedProcess(
                    args=["python"], returncode=1, stdout="CUDA out of memory", stderr=""
                )

            trial_dir = tmp / "trial_oom"
            trial_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(TrialExecutionError) as oom_ctx:
                SubprocessTrialExecutor(runner=fake_stdout_oom).run(
                    trial_number=0,
                    trial_config={},
                    trial_config_path=tmp / "cfg.yaml",
                    trial_dir=trial_dir,
                    eval_path=tmp / "dev.jsonl",
                    timeout_sec=10,
                )
            self.assertEqual(oom_ctx.exception.error_type, "OOM")
            self.assertTrue((trial_dir / "train.log").exists())

            # 成功時は train.log / eval.log がローカルに保存されること
            def fake_ok_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                if "src.evaluate" in cmd:
                    report_idx = cmd.index("--report") + 1
                    Path(cmd[report_idx]).write_text(
                        json.dumps(
                            {
                                "valid_json_rate": 1.0,
                                "schema_ok_rate": 1.0,
                                "category_acc": 1.0,
                                "priority_acc": 1.0,
                                "exact_match_rate": 1.0,
                            }
                        ),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="eval done\n", stderr=""
                    )
                (tmp / "trial_ok/train_meta.json").write_text(
                    json.dumps({"train_loss": 0.2}), encoding="utf-8"
                )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="train done\n", stderr=""
                )

            ok_dir = tmp / "trial_ok"
            ok_dir.mkdir(parents=True, exist_ok=True)
            result = SubprocessTrialExecutor(runner=fake_ok_runner).run(
                trial_number=0,
                trial_config={},
                trial_config_path=tmp / "cfg.yaml",
                trial_dir=ok_dir,
                eval_path=tmp / "dev.jsonl",
                timeout_sec=10,
            )
            self.assertEqual(result.eval_report["exact_match_rate"], 1.0)
            self.assertIn("train done", (ok_dir / "train.log").read_text(encoding="utf-8"))
            self.assertIn("eval done", (ok_dir / "eval.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
