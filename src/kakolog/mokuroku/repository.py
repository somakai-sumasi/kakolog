"""mokuroku エントリのデータ操作 (CRUD + 検索)。

write 関数は呼び出し元が `transaction()` で囲んでいる前提で動く (commit/rollback
の境界は呼び出し側が決める)。EntryToSave はDB行のドメインデータのみを保持し、
embedding は別引数で受け渡す。
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlite_vec import serialize_float32

from .db import _tx_depth, get_conn
from .hashing import hash_content  # noqa: F401  (互換のための再エクスポート)
from .models import MokurokuEntry


def _assert_in_transaction() -> None:
    """write関数が transaction() 外で呼ばれたら即時失敗させる。"""
    if _tx_depth.get() <= 0:
        raise RuntimeError(
            "mokuroku repository write must be called inside `with transaction():`"
        )


def _row_to_entry(row: sqlite3.Row) -> MokurokuEntry:
    return MokurokuEntry(
        id=row["id"],
        type=row["type"],
        topic=row["topic"],
        tags=tuple(json.loads(row["tags"])),
        content=row["content"],
        content_hash=row["content_hash"] or "",
        source_excerpt=row["source_excerpt"],
        source_session_id=row["source_session_id"],
        file_path=row["file_path"],
        file_mtime=row["file_mtime"],
        conflicts_with=tuple(json.loads(row["conflicts_with"])),
        created_at=row["created_at"],
        last_accessed_at=row["last_accessed_at"],
    )


_SELECT_COLS = (
    "id, type, topic, tags, content, content_hash, source_excerpt,"
    " source_session_id, file_path, file_mtime, conflicts_with,"
    " created_at, last_accessed_at"
)


@dataclass(frozen=True)
class EntryToSave:
    """DB行に書き込むためのドメインデータ。embedding は含まない。"""

    id: str
    type: str
    topic: str
    tags: tuple[str, ...]
    content: str
    content_hash: str
    source_excerpt: str
    source_session_id: str | None
    file_path: str
    file_mtime: float
    created_at: datetime
    conflicts_with: tuple[str, ...] = ()


def _insert_row(conn: sqlite3.Connection, entry: EntryToSave) -> int:
    cursor = conn.execute(
        "INSERT INTO mokuroku("
        "  id, type, topic, tags, content, content_hash, source_excerpt,"
        "  source_session_id, file_path, file_mtime, conflicts_with,"
        "  created_at, last_accessed_at"
        ") VALUES ("
        "  ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"
        ")",
        [
            entry.id,
            entry.type,
            entry.topic,
            json.dumps(list(entry.tags), ensure_ascii=False),
            entry.content,
            entry.content_hash,
            entry.source_excerpt,
            entry.source_session_id,
            entry.file_path,
            entry.file_mtime,
            json.dumps(list(entry.conflicts_with), ensure_ascii=False),
            entry.created_at.isoformat(),
            entry.created_at.isoformat(),
        ],
    )
    row_id = cursor.lastrowid
    if row_id is None:
        raise RuntimeError("mokuroku insert failed: lastrowid is None")
    return row_id


def _set_embedding(
    conn: sqlite3.Connection, row_id: int, embedding: list[float]
) -> None:
    conn.execute("DELETE FROM vec_mokuroku WHERE row_id = ?", [row_id])
    conn.execute(
        "INSERT INTO vec_mokuroku(row_id, embedding) VALUES (?, ?)",
        [row_id, serialize_float32(embedding)],
    )


def insert_entry(entry: EntryToSave, embedding: list[float]) -> int:
    """新規エントリを挿入する。要 `transaction()` ラップ。"""
    _assert_in_transaction()
    conn = get_conn()
    row_id = _insert_row(conn, entry)
    _set_embedding(conn, row_id, embedding)
    return row_id


def upsert_entry(entry: EntryToSave, embedding: list[float]) -> int:
    """同じidが既にあれば更新、なければ挿入する。要 `transaction()` ラップ。"""
    _assert_in_transaction()
    conn = get_conn()
    existing = conn.execute(
        "SELECT row_id FROM mokuroku WHERE id = ?", [entry.id]
    ).fetchone()
    if existing is None:
        # public な insert_entry を経由すると _assert_in_transaction が二重実行されるので
        # 同じ private プリミティブ (_insert_row + _set_embedding) を直接呼ぶ。
        row_id = _insert_row(conn, entry)
        _set_embedding(conn, row_id, embedding)
        return row_id
    row_id = existing["row_id"]
    # last_accessed_at は touch_entry / search のヒットでだけ更新される。
    # 内容書き換え (lazy_sync の差分検出経由) では巻き戻さない。
    conn.execute(
        "UPDATE mokuroku SET"
        "  type = ?, topic = ?, tags = ?, content = ?, content_hash = ?,"
        "  source_excerpt = ?, source_session_id = ?,"
        "  file_path = ?, file_mtime = ?, conflicts_with = ?"
        " WHERE row_id = ?",
        [
            entry.type,
            entry.topic,
            json.dumps(list(entry.tags), ensure_ascii=False),
            entry.content,
            entry.content_hash,
            entry.source_excerpt,
            entry.source_session_id,
            entry.file_path,
            entry.file_mtime,
            json.dumps(list(entry.conflicts_with), ensure_ascii=False),
            row_id,
        ],
    )
    _set_embedding(conn, row_id, embedding)
    return row_id


def fetch_hashes_by_file(file_path: str) -> dict[str, str]:
    """指定ファイル由来エントリの (id -> content_hash) を返す。"""
    rows = (
        get_conn()
        .execute(
            "SELECT id, content_hash FROM mokuroku WHERE file_path = ?", [file_path]
        )
        .fetchall()
    )
    return {r["id"]: (r["content_hash"] or "") for r in rows}


def update_entry_location(entry_id: str, file_path: str, file_mtime: float) -> None:
    """エントリの file_path / file_mtime のみ更新する (embed は持ち越し)。

    note 内容が変わっていない時のlazy_syncで使う。要 `transaction()` ラップ。
    """
    _assert_in_transaction()
    get_conn().execute(
        "UPDATE mokuroku SET file_path = ?, file_mtime = ? WHERE id = ?",
        [file_path, file_mtime, entry_id],
    )


def delete_entry(entry_id: str) -> bool:
    """要 `transaction()` ラップ。"""
    _assert_in_transaction()
    conn = get_conn()
    row = conn.execute(
        "SELECT row_id FROM mokuroku WHERE id = ?", [entry_id]
    ).fetchone()
    if row is None:
        return False
    row_id = row["row_id"]
    conn.execute("DELETE FROM vec_mokuroku WHERE row_id = ?", [row_id])
    conn.execute("DELETE FROM mokuroku WHERE row_id = ?", [row_id])
    return True


def delete_entries_by_file(file_path: str) -> list[str]:
    """指定ファイル由来の全エントリを削除し、削除したidを返す。要 transaction。"""
    _assert_in_transaction()
    conn = get_conn()
    rows = conn.execute(
        "SELECT row_id, id FROM mokuroku WHERE file_path = ?", [file_path]
    ).fetchall()
    if not rows:
        return []
    row_ids = [r["row_id"] for r in rows]
    placeholders = ",".join("?" * len(row_ids))
    conn.execute(f"DELETE FROM vec_mokuroku WHERE row_id IN ({placeholders})", row_ids)
    conn.execute(f"DELETE FROM mokuroku WHERE row_id IN ({placeholders})", row_ids)
    return [r["id"] for r in rows]


def touch_entry(entry_id: str) -> None:
    """last_accessed_at を現在時刻に更新する。要 `transaction()` ラップ。"""
    _assert_in_transaction()
    get_conn().execute(
        "UPDATE mokuroku SET last_accessed_at = CURRENT_TIMESTAMP WHERE id = ?",
        [entry_id],
    )


def get_entry_by_id(entry_id: str) -> MokurokuEntry | None:
    row = (
        get_conn()
        .execute(f"SELECT {_SELECT_COLS} FROM mokuroku WHERE id = ?", [entry_id])
        .fetchone()
    )
    return _row_to_entry(row) if row else None


def list_entries(
    type_: str | None = None,
    topic_prefix: str | None = None,
    tags: list[str] | None = None,
    limit: int = 50,
) -> list[MokurokuEntry]:
    """構造化フィルタのみで一覧取得。クエリなし用途。"""
    conn = get_conn()
    where: list[str] = []
    params: list = []
    if type_:
        where.append("type = ?")
        params.append(type_)
    if topic_prefix:
        norm = topic_prefix.rstrip("/")
        where.append("(topic = ? OR topic LIKE ?)")
        params.append(norm)
        params.append(norm + "/%")
    sql = f"SELECT {_SELECT_COLS} FROM mokuroku"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    entries = [_row_to_entry(r) for r in rows]
    if tags:
        wanted = set(tags)
        entries = [e for e in entries if wanted.issubset(set(e.tags))]
    return entries


def list_file_paths() -> list[tuple[str, float]]:
    """DBに記録されている全(file_path, file_mtime)のユニーク組。"""
    rows = (
        get_conn()
        .execute(
            "SELECT file_path, MAX(file_mtime) AS m FROM mokuroku GROUP BY file_path"
        )
        .fetchall()
    )
    return [(r["file_path"], r["m"]) for r in rows]


def list_topics(prefix: str | None = None) -> list[tuple[str, int]]:
    """topic と note数の組を返す。"""
    conn = get_conn()
    if prefix:
        norm = prefix.rstrip("/")
        rows = conn.execute(
            "SELECT topic, COUNT(*) c FROM mokuroku"
            " WHERE topic = ? OR topic LIKE ?"
            " GROUP BY topic ORDER BY topic",
            [norm, norm + "/%"],
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT topic, COUNT(*) c FROM mokuroku GROUP BY topic ORDER BY topic"
        ).fetchall()
    return [(r["topic"], r["c"]) for r in rows]


def list_tags() -> list[tuple[str, int]]:
    """tag と使用回数の組を返す。集計はSQLite側で json_each を使う。"""
    rows = (
        get_conn()
        .execute(
            "SELECT j.value AS tag, COUNT(*) AS c"
            " FROM mokuroku, json_each(mokuroku.tags) AS j"
            " GROUP BY j.value"
            " ORDER BY c DESC, j.value ASC"
        )
        .fetchall()
    )
    return [(r["tag"], r["c"]) for r in rows]


def search_vec(
    embedding: list[float],
    limit: int = 50,
) -> list[tuple[str, float]]:
    """ベクトル近傍検索。(id, distance)のリストを返す。distanceは小さいほど近い。"""
    rows = (
        get_conn()
        .execute(
            "SELECT m.id, v.distance"
            " FROM vec_mokuroku v JOIN mokuroku m ON m.row_id = v.row_id"
            " WHERE v.embedding MATCH ? AND v.k = ?"
            " ORDER BY v.distance",
            [serialize_float32(embedding), limit],
        )
        .fetchall()
    )
    return [(r["id"], r["distance"]) for r in rows]


def fetch_embeddings_by_ids(entry_ids: list[str]) -> dict[str, np.ndarray]:
    if not entry_ids:
        return {}
    placeholders = ",".join("?" * len(entry_ids))
    rows = (
        get_conn()
        .execute(
            "SELECT m.id, v.embedding"
            " FROM mokuroku m JOIN vec_mokuroku v ON m.row_id = v.row_id"
            f" WHERE m.id IN ({placeholders})",
            entry_ids,
        )
        .fetchall()
    )
    return {r["id"]: np.frombuffer(r["embedding"], dtype=np.float32) for r in rows}
