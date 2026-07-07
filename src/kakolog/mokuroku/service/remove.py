"""mokuroku 明示削除。"""

from __future__ import annotations

from ..config import ROOT_DIR
from ..sync import remove_note_from_file_and_db


def remove(entry_id: str, root=ROOT_DIR) -> bool:
    """指定 id のノートをファイル + DB から削除する。"""
    return remove_note_from_file_and_db(entry_id, root=root)
