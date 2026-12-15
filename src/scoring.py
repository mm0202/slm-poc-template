from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_KEYS: set[str] = {"category", "priority", "summary"}


def load_eval_rows(eval_path: Path) -> list[dict[str, Any]]:
    """評価用 JSONL ファイルを読み込み、空でない行の辞書リストを返す。"""
    rows: list[dict[str, Any]] = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"評価データが空です: {eval_path}")
    return rows


def score_output(raw_text: str, expected: dict[str, Any]) -> dict[str, bool]:
    """モデル出力文字列を厳格に JSON パースし、5 指標を採点する。"""
    parsed: dict[str, Any] | None = None
    try:
        loaded = json.loads(raw_text.strip())
        if isinstance(loaded, dict):
            parsed = loaded
    except json.JSONDecodeError:
        parsed = None

    valid_json = parsed is not None
    has_keys = parsed is not None and REQUIRED_KEYS.issubset(parsed.keys())
    cat_match = has_keys and parsed is not None and parsed.get("category") == expected["category"]
    prio_match = has_keys and parsed is not None and parsed.get("priority") == expected["priority"]
    return {
        "valid_json": valid_json,
        "has_keys": has_keys,
        "category_match": cat_match,
        "priority_match": prio_match,
        "exact_match": cat_match and prio_match,
    }


def build_eval_summary(
    *,
    model_name: str,
    adapter_label: str,
    eval_path: str | Path,
    results: list[dict[str, bool]],
    latencies: list[float],
    peak_vram_gb: float,
    failures: list[dict[str, Any]],
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """サンプルごとの採点結果から評価レポート辞書を集計する。"""
    n = len(results)
    if n == 0:
        raise ValueError("評価結果が空のためサマリーを生成できません")

    summary: dict[str, Any] = {
        "model": model_name,
        "adapter": adapter_label,
        "eval_path": str(eval_path),
        "samples": n,
        "valid_json_rate": round(sum(r["valid_json"] for r in results) / n, 3),
        "schema_ok_rate": round(sum(r["has_keys"] for r in results) / n, 3),
        "category_acc": round(sum(r["category_match"] for r in results) / n, 3),
        "priority_acc": round(sum(r["priority_match"] for r in results) / n, 3),
        "exact_match_rate": round(sum(r["exact_match"] for r in results) / n, 3),
        "avg_latency_sec": round(sum(latencies) / n, 3),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "failures": failures,
    }
    if experiment_name is not None:
        summary = {"experiment_name": experiment_name, **summary}
    return summary
