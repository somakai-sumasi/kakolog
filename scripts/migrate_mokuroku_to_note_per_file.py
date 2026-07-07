"""mokuroku を 1 topic = 1 md 形式から 1 note = 1 md 形式に移行する1回きりスクリプト。

手順:
1. ~/.kakolog/mokuroku/ を ~/.kakolog/mokuroku.backup-<timestamp>/ にコピー
2. 旧形式 (frontmatter 内 topic + 複数note連結) を全パース
3. 各 note を <topic>/<id>.md に書き出し
4. 旧 .md と .lock 残骸を削除、空 dir も掃除
5. ~/.kakolog/mokuroku.db を削除
6. lazy_sync で DB を再構築

失敗時はバックアップから戻せる。
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

# in-repo import
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_REPO_SRC))

from kakolog.mokuroku.config import DB_PATH, ROOT_DIR, STATUS_FILE_PATH  # noqa: E402
from kakolog.mokuroku.file_io import write_note  # noqa: E402
from kakolog.mokuroku.models import Note  # noqa: E402

_FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_SECTION_START = re.compile(r"(?m)^---[ \t]*\n")


def _split_legacy_sections(text: str) -> list[str]:
    """frontmatter + 本文の組を1要素として切り出す (旧 file_io._split_sections 相当)。"""
    sections: list[str] = []
    cursor = 0
    while cursor < len(text):
        head = _SECTION_START.search(text, cursor)
        if not head:
            break
        start = head.start()
        after_open = head.end()
        close = _SECTION_START.search(text, after_open)
        if not close:
            break
        body_start = close.end()
        next_open = _SECTION_START.search(text, body_start)
        end = next_open.start() if next_open else len(text)
        sections.append(text[start:end])
        cursor = end
    return sections


def _parse_created_at(raw) -> datetime | None:
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _fallback_topic_from_path(path: Path, root: Path) -> str:
    """frontmatter に topic が無い時のフォールバック。旧レイアウトのファイルパスから復元。"""
    rel = path.relative_to(root)
    parts = list(rel.parts)
    if not parts:
        return ""
    parts[-1] = parts[-1][:-3] if parts[-1].endswith(".md") else parts[-1]
    return "/".join(parts)


def _parse_legacy_file(path: Path, root: Path) -> list[Note]:
    text = path.read_text(encoding="utf-8")
    notes: list[Note] = []
    for raw in _split_legacy_sections(text):
        m = _FRONTMATTER_PATTERN.match(raw)
        if not m:
            continue
        try:
            fm = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            continue
        body = raw[m.end() :].rstrip()
        topic = str(fm.get("topic") or "").strip()
        if not topic:
            topic = _fallback_topic_from_path(path, root)
        if not topic:
            continue
        created_at = _parse_created_at(fm.get("created_at"))
        if created_at is None:
            continue
        try:
            note = Note(
                id=str(fm["id"]),
                type=fm["type"],
                topic=topic,
                tags=tuple(str(t) for t in (fm.get("tags") or [])),
                content=body.strip(),
                source_excerpt=str(fm.get("source_excerpt", "")).strip(),
                source_session_id=fm.get("source_session_id"),
                created_at=created_at,
                conflicts_with=tuple(str(c) for c in (fm.get("conflicts_with") or [])),
            )
        except (KeyError, ValueError, TypeError):
            continue
        notes.append(note)
    return notes


def _rmtree_files(root: Path, patterns: tuple[str, ...]) -> None:
    for pat in patterns:
        for p in list(root.rglob(pat)):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def _cleanup_empty_dirs(root: Path) -> None:
    """root 配下の空 dir を全削除 (root 自体は残す)。"""
    root_resolved = root.resolve()
    # 深い順に見る
    dirs = sorted(
        (p for p in root.rglob("*") if p.is_dir()),
        key=lambda p: -len(p.parts),
    )
    for d in dirs:
        try:
            if d.resolve() == root_resolved:
                continue
            if not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def _run(root: Path, db_path: Path, status_path: Path, dry_run: bool) -> int:
    if not root.exists():
        print(f"[skip] no root at {root}")
        return 0

    old_files = [p for p in root.rglob("*.md") if p.is_file()]
    print(f"[info] found {len(old_files)} legacy md files under {root}")
    if not old_files:
        return 0

    all_notes: list[tuple[Path, Note]] = []
    parse_errors = 0
    for old in old_files:
        try:
            for n in _parse_legacy_file(old, root):
                all_notes.append((old, n))
        except OSError as e:
            print(f"[warn] read failed {old}: {e}")
            parse_errors += 1
    print(f"[info] parsed {len(all_notes)} notes ({parse_errors} file read errors)")

    if dry_run:
        print("[dry-run] no changes written. sample of new paths:")
        for old, note in all_notes[:10]:
            new_rel = f"{note.topic}/{note.id}.md"
            print(f"  {old.relative_to(root)}  →  {new_rel}")
        return 0

    ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S")
    backup = root.parent / f"{root.name}.backup-{ts}"
    shutil.copytree(root, backup)
    print(f"[info] backup: {backup}")

    # 旧ファイル削除 (新ファイル作成に先立って) → 同名 dir が作れるように
    for old in old_files:
        try:
            old.unlink()
        except FileNotFoundError:
            pass
    _rmtree_files(root, (".*.lock", "*.lock"))
    _cleanup_empty_dirs(root)
    print("[info] removed legacy files and lock残骸")

    # 新形式で書き出し
    written = 0
    duplicates: dict[str, int] = {}
    for _old, note in all_notes:
        # 同id重複対策 (万一)。上書きされて後勝ちで良いが、警告は出す
        duplicates[note.id] = duplicates.get(note.id, 0) + 1
        try:
            write_note(note, root=root)
            written += 1
        except Exception as e:  # noqa: BLE001
            print(f"[warn] write failed id={note.id} topic={note.topic}: {e}")
    dup_ids = [nid for nid, c in duplicates.items() if c > 1]
    if dup_ids:
        print(f"[warn] duplicated ids (later wins): {dup_ids}")
    print(f"[info] wrote {written} note files in new format")

    if db_path.exists():
        db_path.unlink()
        print(f"[info] removed DB: {db_path}")
    if status_path.exists():
        status_path.unlink()
        print(f"[info] removed status: {status_path}")

    # DB 再構築 (別プロセス扱いにするため import はここでする)
    from kakolog.mokuroku.sync import lazy_sync

    print("[info] running lazy_sync to rebuild DB...")
    report = lazy_sync(root=root)
    print(
        f"[info] lazy_sync: embedded={report.embedded_notes} "
        f"updated_files={len(report.updated_files)} "
        f"deleted_files={len(report.deleted_files)}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="変更せず内容を表示")
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT_DIR,
        help=f"mokuroku root (default: {ROOT_DIR})",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--status", type=Path, default=STATUS_FILE_PATH)
    args = parser.parse_args()
    return _run(args.root, args.db, args.status, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
