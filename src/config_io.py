from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

SUPPORTED_BACKENDS: frozenset[str] = frozenset({"unsloth", "hf"})


def load_yaml(path: str | Path) -> dict[str, Any]:
    """YAML ファイルを読み込み、トップレベルが辞書であることを検証する。"""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML マッピング（辞書形式）が必要です: {path}")
    return data


def save_yaml(
    path: str | Path,
    data: dict[str, Any],
    header_comment: str | None = None,
) -> Path:
    """辞書データを YAML ファイルとして保存する。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    content = f"{header_comment.rstrip()}\n{body}" if header_comment else body
    out_path.write_text(content, encoding="utf-8")
    return out_path


def resolve_backend(cfg: dict[str, Any], backend_override: str | None = None) -> str:
    """実効バックエンド名を解決し、サポート対象外なら ValueError を送出する。"""
    raw_backend = backend_override or cfg.get("backend")
    if not isinstance(raw_backend, str) or raw_backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend: {raw_backend!r} "
            f"(supported: {', '.join(sorted(SUPPORTED_BACKENDS))})"
        )
    return raw_backend


def resolve_train_output_dir(
    cfg: dict[str, Any],
    *,
    backend: str | None = None,
    output_dir_override: str | Path | None = None,
) -> Path:
    """学習成果物の出力ディレクトリを解決する。"""
    if output_dir_override:
        return Path(output_dir_override)
    effective_backend = resolve_backend(cfg, backend)
    return Path(str(cfg["training"]["output_dir"])) / effective_backend


def resolve_adapter_dir(cfg: dict[str, Any], *, backend: str | None = None) -> Path:
    """設定ファイルと実効バックエンドに対応する学習済みアダプタディレクトリを返す。"""
    return resolve_train_output_dir(cfg, backend=backend) / "adapter"
