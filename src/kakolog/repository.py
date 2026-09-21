"""メモリのデータ操作（CRUD）"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sqlite_vec import serialize_float32

from .db import get_conn
from .db_util import columns_of, from_row
from .models import Memory, SearchScope, Stats


def find_memory_by_content(
    content: str,
    project_path: str | None = None,
) -> Memory | None:
    """content+project_pathをキーにメモリを検索する。"""
    conn = get_conn()
    row = conn.execute(
        f"SELECT {columns_of(Memory)} FROM memories"
        " WHERE content = ? AND project_path IS ? LIMIT 1",
        [content, project_path],
    ).fetchone()
    if row is None:
        return None
    return from_row(row, Memory)


def update_memory(memory: Memory) -> None:
    """メモリをIDをキーに更新する。"""
    get_conn().execute(
        "UPDATE memories"
        " SET user_turn = ?,"
        "     agent_turn = ?,"
        "     content = ?,"
        "     last_accessed_at = ?,"
        "     access_count = ?,"
        "     project_path = ?"
        " WHERE id = ?",
        [
            memory.user_turn,
            memory.agent_turn,
            memory.content,
            memory.last_accessed_at.isoformat(),
            memory.access_count,
            memory.project_path,
            memory.id,
        ],
    )


@dataclass(frozen=True)
class MemoryToSave:
    session_id: str
    user_turn: str
    agent_turn: str
    content: str
    embedding: list[float]
    project_path: str | None = None
    last_accessed_at: datetime | None = None
    source_user_uuid: str | None = None


def insert_memory(memory: MemoryToSave) -> int:
    conn = get_conn()
    ts = memory.last_accessed_at.isoformat() if memory.last_accessed_at else None
    cursor = conn.execute(
        "INSERT INTO memories("
        "  session_id, user_turn, agent_turn,"
        "  content, project_path, source_user_uuid,"
        "  created_at, last_accessed_at"
        ") VALUES ("
        "  ?, ?, ?, ?, ?, ?,"
        "  COALESCE(?, CURRENT_TIMESTAMP),"
        "  COALESCE(?, CURRENT_TIMESTAMP)"
        ")",
        [
            memory.session_id,
            memory.user_turn,
            memory.agent_turn,
            memory.content,
            memory.project_path,
            memory.source_user_uuid,
            ts,
            ts,
        ],
    )
    memory_id = cursor.lastrowid
    assert memory_id is not None
    conn.execute(
        "INSERT INTO vec_memories(memory_id, embedding) VALUES (?, ?)",
        [memory_id, serialize_float32(memory.embedding)],
    )
    return memory_id


def find_memory_id_by_source_uuid(source_user_uuid: str) -> tuple[int, str] | None:
    """source_user_uuidをキーに (id, content) を返す。upsertのUPDATE先特定用。"""
    row = (
        get_conn()
        .execute(
            "SELECT id, content FROM memories WHERE source_user_uuid = ?",
            [source_user_uuid],
        )
        .fetchone()
    )
    if row is None:
        return None
    return row[0], row[1]


def update_memory_pair(
    memory_id: int,
    user_turn: str,
    agent_turn: str,
    content: str,
    embedding: list[float],
) -> None:
    """会話ペアの本文差し替え + embedding再計算反映。
    vec_memoriesはdelete+insertで同一トランザクション内で更新する。"""
    conn = get_conn()
    conn.execute(
        "UPDATE memories SET user_turn = ?, agent_turn = ?, content = ? WHERE id = ?",
        [user_turn, agent_turn, content, memory_id],
    )
    conn.execute("DELETE FROM vec_memories WHERE memory_id = ?", [memory_id])
    conn.execute(
        "INSERT INTO vec_memories(memory_id, embedding) VALUES (?, ?)",
        [memory_id, serialize_float32(embedding)],
    )


def bind_source_uuid(memory_id: int, source_user_uuid: str) -> None:
    """legacy行 (source_user_uuid=NULL) に起点uuidを紐付ける。"""
    get_conn().execute(
        "UPDATE memories SET source_user_uuid = ? WHERE id = ?"
        " AND source_user_uuid IS NULL",
        [source_user_uuid, memory_id],
    )


def delete_memories_by_session(session_id: str) -> int:
    """セッションのmemories + vec_memoriesを削除する (delete_session用)。"""
    conn = get_conn()
    ids = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM memories WHERE session_id = ?", [session_id]
        ).fetchall()
    ]
    if not ids:
        return 0
    placeholders = ",".join("?" * len(ids))
    conn.execute(f"DELETE FROM vec_memories WHERE memory_id IN ({placeholders})", ids)
    conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
    return len(ids)


def get_existing_session_ids() -> set[str]:
    rows = get_conn().execute("SELECT DISTINCT session_id FROM memories").fetchall()
    return {r[0] for r in rows}


def get_stats() -> Stats:
    row = (
        get_conn()
        .execute("SELECT COUNT(*), COUNT(DISTINCT session_id) FROM memories")
        .fetchone()
    )
    return Stats(memories=row[0], sessions=row[1])


def fetch_memories_by_ids(
    ids: list[int],
    scope: SearchScope | None = None,
) -> list[Memory]:
    """指定IDのメモリをDBから取得。scope指定時はフィルタリング。"""
    if not ids:
        return []
    conn = get_conn()
    placeholders = ",".join("?" * len(ids))
    query_sql = (
        f"SELECT {columns_of(Memory)} FROM memories WHERE id IN ({placeholders})"
    )
    params: list = list(ids)
    if scope is not None:
        if scope.project_path is not None:
            query_sql += " AND project_path = ?"
            params.append(scope.project_path)
        if scope.session_id is not None:
            query_sql += " AND session_id = ?"
            params.append(scope.session_id)
    rows = conn.execute(query_sql, params).fetchall()
    return [from_row(row, Memory) for row in rows]


def search_fts(
    terms: list[str],
    limit: int = 50,
) -> tuple[list[int], dict[int, int]]:
    """FTS5でタームごとに検索し、ヒット数でソートしたIDを返す。"""
    conn = get_conn()
    doc_hits: dict[int, int] = {}
    for term in terms:
        try:
            rows = conn.execute(
                "SELECT rowid FROM fts_memories WHERE fts_memories MATCH ? LIMIT ?",
                [term, limit],
            ).fetchall()
            for r in rows:
                doc_hits[r[0]] = doc_hits.get(r[0], 0) + 1
        except sqlite3.OperationalError:
            continue

    sorted_ids = sorted(doc_hits.keys(), key=lambda x: doc_hits[x], reverse=True)
    return sorted_ids[:limit], doc_hits


def search_vec(
    embedding: list[float],
    limit: int = 50,
    scope: SearchScope | None = None,
) -> list[int]:
    """sqlite-vecでベクトル近傍検索を行いIDリストを返す。

    scope指定時はKNN上位が他プロジェクトで占められても自スコープ内の
    候補を拾えるよう、k を広めに取ってからスコープでフィルタする。"""
    conn = get_conn()
    if scope is None:
        rows = conn.execute(
            "SELECT memory_id FROM vec_memories WHERE embedding MATCH ? AND k = ?",
            [serialize_float32(embedding), limit],
        ).fetchall()
        return [r[0] for r in rows]

    overfetch = max(limit * 20, 100)
    sql = (
        "SELECT vm.memory_id FROM vec_memories vm"
        " JOIN memories m ON m.id = vm.memory_id"
        " WHERE vm.embedding MATCH ? AND vm.k = ?"
    )
    params: list = [serialize_float32(embedding), overfetch]
    if scope.project_path is not None:
        sql += " AND m.project_path = ?"
        params.append(scope.project_path)
    if scope.session_id is not None:
        sql += " AND m.session_id = ?"
        params.append(scope.session_id)
    sql += " ORDER BY vm.distance LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [r[0] for r in rows]


def fetch_embeddings_by_ids(
    memory_ids: list[int],
) -> dict[int, np.ndarray]:
    """vec_memoriesから指定IDのベクトルを取得"""
    if not memory_ids:
        return {}
    placeholders = ",".join("?" * len(memory_ids))
    rows = (
        get_conn()
        .execute(
            "SELECT memory_id, embedding"
            " FROM vec_memories"
            f" WHERE memory_id IN ({placeholders})",
            memory_ids,
        )
        .fetchall()
    )
    return {row[0]: np.frombuffer(row[1], dtype=np.float32) for row in rows}
