"""ファイル ↔ DB の遅延同期。1 note = 1 file 前提。

ROOT_DIR 配下の .md ファイルを走査し、DB が記録している file_mtime と比較する。
差分があったファイルだけ再パース + embedding 再計算で DB を更新する。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .adapters.embedding import Embedder, get_default_embedder
from .config import ROOT_DIR
from .db import transaction
from .file_io import (
    iter_markdown_files,
    parse_note,
    remove_note_file,
    remove_note_file_by_path,
    write_note,
)
from .hashing import hash_content
from .models import Note
from .repository import (
    EntryToSave,
    delete_entries_by_file,
    delete_entry,
    fetch_hashes_by_file,
    get_entry_by_id,
    list_file_paths,
    update_entry_location,
    upsert_entry,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileSyncReport:
    """1ファイルを resync した結果。"""

    embedded: int
    touched: int
    deleted: int


@dataclass(frozen=True)
class SyncReport:
    """lazy_sync 全体の結果。"""

    updated_files: tuple[str, ...] = ()
    deleted_files: tuple[str, ...] = ()
    embedded_notes: int = 0
    touched_notes: int = 0
    deleted_notes: int = 0
    # 取得時はキーアクセスもサポートする (テストや旧呼び出しのため)
    _aliases: dict = field(
        default_factory=lambda: {"upserted_notes": "embedded_notes"}, repr=False
    )

    @property
    def upserted_notes(self) -> int:
        """後方互換: 旧 lazy_sync 戻り値の `upserted_notes` は embedded_notes と等価。"""
        return self.embedded_notes

    def __getitem__(self, key: str):
        target = self._aliases.get(key, key)
        if target.startswith("_"):
            raise KeyError(key)
        if not hasattr(self, target):
            raise KeyError(key)
        return getattr(self, target)


def _entry_from_note(
    note: Note,
    file_path: str,
    mtime: float,
    content_hash: str | None = None,
) -> EntryToSave:
    return EntryToSave(
        id=note.id,
        type=note.type,
        topic=note.topic,
        tags=tuple(note.tags),
        content=note.content,
        content_hash=content_hash
        if content_hash is not None
        else hash_content(note.content),
        source_excerpt=note.source_excerpt,
        source_session_id=note.source_session_id,
        file_path=file_path,
        file_mtime=mtime,
        created_at=note.created_at,
        conflicts_with=tuple(note.conflicts_with),
    )


def _resync_file(path: Path, embedder: Embedder, root: Path) -> FileSyncReport:
    """1ファイル = 1note を DB に同期する。content_hash で差分検出。"""
    try:
        note = parse_note(path, root=root)
    except ValueError as e:
        logger.warning("mokuroku frontmatter error in %s: %s", path, e)
        return FileSyncReport(embedded=0, touched=0, deleted=0)

    file_path = str(path)
    mtime = path.stat().st_mtime

    with transaction():
        prev_hashes = fetch_hashes_by_file(file_path)
        h = hash_content(note.content)

        # 同じパスに別idが記録されていた場合 (renameなど) は古いidを削除
        stale_ids = [eid for eid in prev_hashes if eid != note.id]
        for eid in stale_ids:
            delete_entry(eid)

        if prev_hashes.get(note.id) == h:
            update_entry_location(note.id, file_path, mtime)
            return FileSyncReport(embedded=0, touched=1, deleted=len(stale_ids))

        embedding = embedder.embed_documents([note.content])[0]
        upsert_entry(_entry_from_note(note, file_path, mtime, h), embedding)

    return FileSyncReport(embedded=1, touched=0, deleted=len(stale_ids))


def lazy_sync(root: Path = ROOT_DIR, embedder: Embedder | None = None) -> SyncReport:
    """ROOT_DIR 全体をlazy同期する。

    - 新規/変更ファイル: 再パース + DB upsert (content_hash 不変なら embed skip)
    - 削除ファイル: DBから削除
    - id が変わったファイル (rename等): 古いidを削除して新規に登録
    """
    embedder = embedder or get_default_embedder()

    fs_map: dict[str, float] = {
        str(p): p.stat().st_mtime for p in iter_markdown_files(root)
    }
    db_map: dict[str, float] = dict(list_file_paths())

    deleted_files: list[str] = []
    with transaction():
        for fp in db_map:
            if fp not in fs_map and delete_entries_by_file(fp):
                deleted_files.append(fp)

    updated_files: list[str] = []
    embedded = 0
    touched = 0
    deleted_notes = 0
    for fp, mtime in fs_map.items():
        if db_map.get(fp, -1) < mtime:
            report = _resync_file(Path(fp), embedder, root)
            embedded += report.embedded
            touched += report.touched
            deleted_notes += report.deleted
            updated_files.append(fp)

    return SyncReport(
        updated_files=tuple(updated_files),
        deleted_files=tuple(deleted_files),
        embedded_notes=embedded,
        touched_notes=touched,
        deleted_notes=deleted_notes,
    )


def save_note_to_file_and_db(
    note: Note,
    embedding: list[float],
    root: Path = ROOT_DIR,
) -> Path:
    """Note を ファイル + DB の両方に保存する (1 file 1 note、O(1) 書き込み)。

    add_note / extract_and_save が常に新 ULID を生成する前提で、既存ファイルとの
    衝突は事実上発生しない。DB 失敗時はファイルが先に進むが、次回 lazy_sync で
    ファイルから DB を再構築できるので最終整合性は取れる。
    """
    path, mtime = write_note(note, root=root)

    with transaction():
        upsert_entry(_entry_from_note(note, str(path), mtime), embedding)
    return path


def remove_note_from_file_and_db(
    entry_id: str,
    root: Path = ROOT_DIR,
) -> bool:
    """指定 id のノートをファイル + DB から削除する。"""
    entry = get_entry_by_id(entry_id)
    if entry is None:
        return False
    file_path = Path(entry.file_path)
    if file_path.exists():
        remove_note_file_by_path(file_path, root=root)
    else:
        # DB の file_path が古い可能性 → topic 由来のパスも試す
        remove_note_file(entry_id, entry.topic, root=root)
    with transaction():
        delete_entry(entry_id)
    return True
