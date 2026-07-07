"""mokuroku のストア全削除。CLI からインフラ詳細を切り離すための薄いサービス。"""

from __future__ import annotations

import shutil
from pathlib import Path

from .. import config as _config
from ..models import ResetReport


def reset_store(
    root: Path | None = None,
    db_path: Path | None = None,
    status_path: Path | None = None,
) -> ResetReport:
    """mokuroku の物理ストア (ノートディレクトリ + 検索インデックスDB + ステータスファイル) を削除する。

    引数省略時はモジュールレベルの ROOT_DIR / DB_PATH / STATUS_FILE_PATH を参照する
    (テストで monkeypatch しても反映されるよう毎回モジュール属性を解決する)。
    """
    target_root = root if root is not None else _config.ROOT_DIR
    target_db = db_path if db_path is not None else _config.DB_PATH
    target_status = status_path if status_path is not None else _config.STATUS_FILE_PATH

    removed_root = target_root.exists()
    if removed_root:
        shutil.rmtree(target_root)
    removed_db = target_db.exists()
    if removed_db:
        target_db.unlink()
    removed_status = target_status.exists()
    if removed_status:
        target_status.unlink()
    return ResetReport(
        removed_root=removed_root,
        removed_db=removed_db,
        removed_status=removed_status,
    )
