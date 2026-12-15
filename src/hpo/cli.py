from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from optuna.trial import TrialState

from src.hpo.export import export_storage
from src.hpo.runner import promote_trial, run_hpo
from src.hpo.storage import DEFAULT_OUTPUT_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="slm-poc-template 用 Optuna HPO オーケストレータ")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="HPO Study を実行または再開する")
    run_p.add_argument("--hpo-config", required=True, help="HPO 設定 YAML のパス")
    run_p.add_argument(
        "--n-trials", type=int, default=None, help="YAML の n_trials を上書きする試行数"
    )
    run_p.add_argument("--storage", default=None, help="Optuna ストレージ URL を上書き")
    run_p.add_argument(
        "--artifact-dir", default=None, help="Optuna Artifact 保存先ディレクトリを上書き"
    )
    run_p.add_argument(
        "--output-root", default=DEFAULT_OUTPUT_ROOT, help="試行成果物の出力ルートディレクトリ"
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="GPU 不要の決定論的シミュレーションでパイプラインを検証する",
    )

    promote_p = subparsers.add_parser(
        "promote", help="指定または最良の試行を通常の設定 YAML へ昇格する"
    )
    promote_p.add_argument("--hpo-config", required=True, help="HPO 設定 YAML のパス")
    promote_p.add_argument("--out", required=True, help="出力先 YAML のパス")
    promote_p.add_argument(
        "--trial-number", type=int, default=None, help="昇格対象の試行番号（省略時は最良試行）"
    )
    promote_p.add_argument("--storage", default=None, help="Optuna ストレージ URL を上書き")

    export_p = subparsers.add_parser(
        "export", help="PostgreSQL または SQLite の Study DB バックアップを出力する"
    )
    export_p.add_argument(
        "--out", required=True, help="バックアップの出力先パス（例: study_backup.sql）"
    )
    export_p.add_argument("--storage", default=None, help="Optuna ストレージ URL を上書き")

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
            trials = study.trials
            complete_trials = [t for t in trials if t.state == TrialState.COMPLETE]
            summary: dict[str, Any] = {
                "study_name": study.study_name,
                "total_trials": len(trials),
                "complete_trials": len(complete_trials),
            }
            if complete_trials:
                best_trial = study.best_trial
                summary["best_trial"] = best_trial.number
                summary["best_value"] = best_trial.value
                summary["best_params"] = best_trial.params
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
        print(f"[hpo] エラー: {exc}", file=sys.stderr)
        return 1

    return 1
