from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

import optuna
from optuna.artifacts import get_all_artifact_meta
from optuna.trial import TrialState
import yaml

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
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHpoStructureAndContracts(unittest.TestCase):
    """Structural and dependency-boundary verification (S-1, S-2, S-4, data contract)."""

    def test_s1_dependency_isolation(self) -> None:
        hpo_reqs = (REPO_ROOT / "docker/requirements-hpo.in").read_text(encoding="utf-8").splitlines()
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
                f"ML package '{forbidden}' must not be installed in HPO venv",
            )

    def test_s2_ast_import_boundary(self) -> None:
        source = (REPO_ROOT / "src/hpo.py").read_text(encoding="utf-8")
        tree = ast.parse(source, filename="src/hpo.py")
        forbidden_roots = {
            "torch",
            "unsloth",
            "transformers",
            "peft",
            "trl",
            "src.train",
            "src.evaluate",
            "src.model_loader",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)

        violations = [
            mod
            for mod in sorted(imported)
            if any(mod == bad or mod.startswith(f"{bad}.") for bad in forbidden_roots)
        ]
        self.assertEqual(violations, [], f"Forbidden direct imports in src/hpo.py: {violations}")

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
    """Behavioral verification without GPU (B-1 through B-4)."""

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

            # Trial 0 matches base_config defaults and does not search fixed fields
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

            # Every trial registered lightweight text artifacts only (no model weights)
            study_out = output_root / "inquiry_json_extraction_v1"
            for trial in study.trials:
                metas = get_all_artifact_meta(trial, storage=study._storage)
                filenames = {m.filename for m in metas}
                self.assertEqual(filenames, {"trial_config.yaml", "eval.json", "failures.jsonl"})

                tdir = study_out / f"trial_{trial.number:04d}"
                for keep_file in ("trial_config.yaml", "train_meta.json", "eval.json", "failures.jsonl"):
                    self.assertTrue((tdir / keep_file).exists(), f"Missing {keep_file} in {tdir}")

            # At most keep_top_k_adapters (2) adapter directories remain
            remaining_adapters = list(study_out.glob("trial_*/adapter"))
            self.assertLessEqual(len(remaining_adapters), 2)
            self.assertGreater(len(remaining_adapters), 0)

            # Resuming the same study adds 1 more trial without re-enqueuing Trial 0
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
            self.assertIn("leak", str(ctx.exception).lower())
            self.assertFalse(db_path.exists(), "No study DB or trials should be created on leak")

    def test_b3_oom_and_subprocess_failure_resilience(self) -> None:
        # 1. Unit test error classification across all 4 categories
        self.assertEqual(classify_error("train", "torch.OutOfMemoryError: CUDA out of memory"), "OOM")
        self.assertEqual(classify_error("eval", "RuntimeError: CUBLAS_STATUS_ALLOC_FAILED"), "OOM")
        self.assertEqual(classify_error("train", "", timed_out=True), "TIMEOUT")
        self.assertEqual(classify_error("train", "ValueError: bad dataset"), "TRAIN_ERROR")
        self.assertEqual(classify_error("eval", "KeyError: expected"), "EVAL_ERROR")

        # 2. Unit test SubprocessTrialExecutor error mapping with fake runner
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

        # 3. End-to-end resilience: Trial 1 fails with OOM, Trials 0/2/3 complete normally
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
                    raise TrialExecutionError("OOM", "Simulated OOM", log_text="CUDA out of memory")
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
            self.assertFalse((tmp / "outputs/inquiry_json_extraction_v1/trial_0001/adapter").exists())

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

            # Standard schema preserved, no Optuna keys, eval_path untouched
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

            # Specific trial promotion
            trial0_out = tmp / "trial0.yaml"
            promote_trial(hpo_cfg_path, trial0_out, trial_number=0, storage_url=storage_url)
            promoted0 = load_yaml(trial0_out)
            self.assertEqual(promoted0["lora"]["r"], base_cfg["lora"]["r"])

            # Export DB snapshot and verify contents from independent connection
            backup_path = tmp / "backup/study_backup.db"
            export_storage(backup_path, storage_url=storage_url)
            self.assertTrue(backup_path.exists())

            exported_study = optuna.load_study(
                study_name="inquiry_json_extraction_v1",
                storage=f"sqlite:///{backup_path}",
            )
            self.assertEqual(len(exported_study.trials), len(study.trials))

            # Unsupported storage export fails cleanly with non-zero exit code and hides password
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

        with patch("src.hpo.optuna.storages.RDBStorage") as mock_rdb:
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

            # Failure cleans up temporary file and raises RuntimeError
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

            # Missing pg_dump binary raises clear RuntimeError
            def fake_pg_dump_missing(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                raise FileNotFoundError("pg_dump")

            with self.assertRaises(RuntimeError) as missing_ctx:
                export_storage(fail_sql, storage_url=pg_url, runner=fake_pg_dump_missing)
            self.assertIn("postgresql-client", str(missing_ctx.exception))


if __name__ == "__main__":
    unittest.main()
