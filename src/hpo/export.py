from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

from sqlalchemy.engine.url import URL, make_url

from src.hpo.storage import resolve_storage_url


@contextlib.contextmanager
def _atomic_output_path(dst_path: Path) -> Iterator[Path]:
    """一時ファイルを作成し、正常終了時のみ目的パスへアトミックに置換する。"""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dst_path.parent,
        prefix=f".{dst_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        yield tmp_path
        tmp_path.replace(dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _export_sqlite_storage(url: URL, dst_path: Path) -> Path:
    if not url.database or url.database == ":memory:":
        safe_url = url.render_as_string(hide_password=True)
        raise ValueError(f"SQLite エクスポートにはファイルベースの DB が必要です: {safe_url}")

    src_path = Path(url.database).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"エクスポート元の SQLite DB が見つかりません: {src_path}")

    if src_path == dst_path:
        raise ValueError("バックアップ出力先は元の DB パスと異なるパスを指定してください")

    with _atomic_output_path(dst_path) as tmp_path:
        with contextlib.closing(sqlite3.connect(str(src_path), timeout=30.0)) as src_conn:
            src_conn.execute("PRAGMA busy_timeout=30000;")
            with contextlib.closing(sqlite3.connect(str(tmp_path), timeout=30.0)) as dst_conn:
                src_conn.backup(dst_conn)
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
        raise ValueError(f"PostgreSQL ストレージ URL にデータベース名が必要です: {safe_url}")

    with _atomic_output_path(dst_path) as tmp_path:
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
            proc = runner(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"'{pg_dump_bin}' が見つかりません。postgresql-client がインストールされているか"
                "確認してください（必要に応じてコンテナを再ビルドしてください）。"
            ) from exc

        if proc.returncode != 0:
            details = (proc.stderr or proc.stdout or "").strip()
            msg = f"pg_dump が終了コード {proc.returncode} で失敗しました"
            if details:
                msg = f"{msg}: {details}"
            raise RuntimeError(msg)
    return dst_path


def export_storage(
    out_path: str | Path,
    *,
    storage_url: str | None = None,
    pg_dump_bin: str = "pg_dump",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Path:
    """Optuna の PostgreSQL / SQLite ストレージ DB の整合性あるバックアップを作成する。"""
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
        "export が対応しているのは PostgreSQL またはファイルベースの SQLite ストレージ URL "
        f"のみです: {safe_url}"
    )
