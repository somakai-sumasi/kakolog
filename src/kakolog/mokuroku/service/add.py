"""明示的なノート追加。Claude Code が「覚えて」と言われた時に呼ぶ。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ulid import ULID

from ..adapters.embedding import Embedder, get_default_embedder
from ..config import ROOT_DIR
from ..models import ExtractedNote, Note
from ..sync import save_note_to_file_and_db


def add_note(
    note: ExtractedNote,
    source_session_id: str | None = None,
    root: Path = ROOT_DIR,
    embedder: Embedder | None = None,
) -> Note:
    """ExtractedNote をファイル + DB に追記する。id は新規生成。"""
    embedder = embedder or get_default_embedder()
    persisted = Note(
        id=str(ULID()),
        type=note.type,
        topic=note.topic,
        tags=tuple(note.tags),
        content=note.content,
        source_excerpt=note.source_excerpt,
        source_session_id=source_session_id,
        created_at=datetime.now(timezone.utc),
        conflicts_with=(),
    )
    embedding = embedder.embed_document(persisted.content)
    save_note_to_file_and_db(persisted, embedding, root=root)
    return persisted
