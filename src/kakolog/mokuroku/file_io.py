"""mokuroku ノートファイル (.md) の読み書き。1 note = 1 file 形式。

ファイル形式 (`<ROOT>/<topic>/<id>.md`):

    ---
    id: 01HXYZ...
    type: feedback
    tags: [testing]
    created_at: 2026-06-30T14:00:00+09:00
    source_session_id: abc123
    source_excerpt: |
      引用元発話...
    conflicts_with: []
    ---
    ノート本文 (1ファクト)

topic はファイルパスから導出する (frontmatter には持たない)。
    <ROOT>/kakolog/schema/memories/01HXYZ.md → topic="kakolog/schema/memories"
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import yaml

from .config import ROOT_DIR
from .models import Note

_FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)


def note_to_file_path(topic: str, note_id: str, root: Path = ROOT_DIR) -> Path:
    """topic + note id から物理ファイルパスを導出する。

    例: topic="kakolog/schema/memories", id="01HXYZ"
        → {root}/kakolog/schema/memories/01HXYZ.md
    """
    parts = [p for p in topic.split("/") if p]
    if not parts:
        raise ValueError("topic must not be empty")
    if not note_id:
        raise ValueError("note_id must not be empty")
    return root.joinpath(*parts, note_id + ".md")


def file_path_to_topic(path: Path, root: Path = ROOT_DIR) -> str:
    """ファイルパスから topic (root と <id>.md を除いた中間ディレクトリ) を導出する。"""
    rel = path.resolve().relative_to(root.resolve())
    parent_parts = rel.parts[:-1]
    if not parent_parts:
        raise ValueError(f"note file must be inside a topic dir: {path}")
    return "/".join(parent_parts)


def _note_from_frontmatter(fm: dict, body: str, topic: str) -> Note:
    created_raw = fm.get("created_at")
    if isinstance(created_raw, datetime):
        created_at = created_raw
    elif isinstance(created_raw, str):
        created_at = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
    else:
        raise ValueError("created_at missing or invalid")
    tags = fm.get("tags") or []
    if not isinstance(tags, list):
        raise ValueError("tags must be a list")
    conflicts = fm.get("conflicts_with") or []
    if not isinstance(conflicts, list):
        raise ValueError("conflicts_with must be a list")
    return Note(
        id=str(fm["id"]),
        type=fm["type"],
        topic=topic,
        tags=tuple(str(t) for t in tags),
        content=body.strip(),
        source_excerpt=str(fm.get("source_excerpt", "")).strip(),
        source_session_id=fm.get("source_session_id"),
        created_at=created_at,
        conflicts_with=tuple(str(c) for c in conflicts),
    )


def parse_note(path: Path, root: Path = ROOT_DIR) -> Note:
    """1ファイル = 1noteとしてパース。topic はパスから導出。

    frontmatter が欠落・破損している場合は ValueError を投げる。
    """
    text = path.read_text(encoding="utf-8")
    m = _FRONTMATTER_PATTERN.match(text)
    if not m:
        raise ValueError(f"frontmatter missing: {path}")
    try:
        fm = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"yaml error in {path}: {e}") from e
    body = text[m.end() :].rstrip()
    topic = file_path_to_topic(path, root)
    try:
        return _note_from_frontmatter(fm, body, topic)
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f"invalid frontmatter in {path}: {e}") from e


def serialize_note(note: Note) -> str:
    """1noteをファイル形式に直列化する。topic はパスに埋め込むので frontmatter には出さない。"""
    fm = {
        "id": note.id,
        "type": note.type,
        "tags": list(note.tags),
        "created_at": note.created_at.isoformat(),
        "source_session_id": note.source_session_id,
        "source_excerpt": note.source_excerpt,
        "conflicts_with": list(note.conflicts_with),
    }
    yaml_part = yaml.safe_dump(
        fm,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    return f"---\n{yaml_part}---\n{note.content.strip()}\n"


def _write_atomic(path: Path, text: str) -> float:
    """テンポラリファイルに書いて atomic rename する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)
        raise
    return path.stat().st_mtime


def write_note(note: Note, root: Path = ROOT_DIR) -> tuple[Path, float]:
    """1noteを <topic>/<id>.md に書き出す。同idの既存ファイルは上書き。O(1)。"""
    path = note_to_file_path(note.topic, note.id, root=root)
    mtime = _write_atomic(path, serialize_note(note))
    return path, mtime


def remove_note_file(note_id: str, topic: str, root: Path = ROOT_DIR) -> bool:
    """<topic>/<id>.md を削除する。空になった親dirは ROOT_DIR まで遡って掃除。"""
    path = note_to_file_path(topic, note_id, root=root)
    if not path.exists():
        return False
    path.unlink()
    _cleanup_empty_dirs(path.parent, root)
    return True


def remove_note_file_by_path(path: Path, root: Path = ROOT_DIR) -> bool:
    """パス直接指定で note ファイルを削除する。sync 用途。"""
    if not path.exists():
        return False
    path.unlink()
    _cleanup_empty_dirs(path.parent, root)
    return True


def _cleanup_empty_dirs(start: Path, root: Path) -> None:
    """start から root に向かって空dirを rmdir する (root 自体は消さない)。"""
    root_resolved = root.resolve()
    current = start
    while True:
        try:
            current_resolved = current.resolve()
        except FileNotFoundError:
            break
        if current_resolved == root_resolved:
            break
        # root の外に出たら停止 (relative_to が失敗する場合の保険)
        try:
            current_resolved.relative_to(root_resolved)
        except ValueError:
            break
        if not current.exists() or any(current.iterdir()):
            break
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def iter_markdown_files(root: Path = ROOT_DIR) -> Iterator[Path]:
    """ROOT_DIR 配下の全 .md ファイルを列挙する。"""
    if not root.exists():
        return
    for p in root.rglob("*.md"):
        if p.is_file():
            yield p
