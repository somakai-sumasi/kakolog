"""events / session_meta / ingest_cursor / ingest_failures のデータ操作。"""

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from .db import PARSER_VERSION, get_conn
from .ingest.parser import EventToInsert


@dataclass(frozen=True)
class IngestCursor:
    session_id: str
    transcript_path: str
    last_message_uuid: str
    last_indexed_at: datetime
    file_mtime: float
    file_size: int
    memories_boundary_uuid: str | None
    skip_ingest: int
    mokuroku_extracted_event_id: int | None
    mokuroku_last_attempt_at: datetime | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- events ---


def insert_events(
    session_id: str,
    events: list[EventToInsert],
    parser_version: int = PARSER_VERSION,
) -> int:
    """eventsを冪等に挿入する。既存キーはINSERT OR IGNOREでスキップ。"""
    conn = get_conn()
    count = 0
    for e in events:
        cur = conn.execute(
            "INSERT OR IGNORE INTO events("
            " session_id, source_uuid, block_index, parent_uuid, type, role,"
            " is_sidechain, timestamp, text, tool_name, tool_use_id,"
            " file_path, command, payload_json, parser_version"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                session_id,
                e.source_uuid,
                e.block_index,
                e.parent_uuid,
                e.type,
                e.role,
                int(e.is_sidechain),
                e.timestamp.isoformat(),
                e.text,
                e.tool_name,
                e.tool_use_id,
                e.file_path,
                e.command,
                e.payload_json,
                parser_version,
            ],
        )
        count += cur.rowcount
    return count


def lookup_tool_use(session_id: str, tool_use_id: str) -> sqlite3.Row | None:
    """tool_result に紐づく tool_use イベントを引く (tool_name 等の補完用)。"""
    return (
        get_conn()
        .execute(
            "SELECT tool_name, file_path, command FROM events"
            " WHERE session_id = ? AND tool_use_id = ? AND type = 'tool_use'"
            " LIMIT 1",
            [session_id, tool_use_id],
        )
        .fetchone()
    )


def find_event_source_uuid(session_id: str, source_uuid: str) -> sqlite3.Row | None:
    """指定 source_uuid のイベント1件 (型と親) を返す。parentUuid 遡及用。"""
    return (
        get_conn()
        .execute(
            "SELECT type, parent_uuid, is_sidechain, payload_json FROM events"
            " WHERE session_id = ? AND source_uuid = ?"
            " ORDER BY CASE type WHEN 'user_message' THEN 0 ELSE 1 END, block_index"
            " LIMIT 1",
            [session_id, source_uuid],
        )
        .fetchone()
    )


# --- session_meta ---


def upsert_session_meta(
    session_id: str,
    ai_title: str | None = None,
    cwd: str | None = None,
    entrypoint: str | None = None,
    first_timestamp: datetime | None = None,
) -> None:
    """session_metaをupsertする。ai_titleは常に上書き、他は初回値を維持する。"""
    get_conn().execute(
        "INSERT INTO session_meta("
        " session_id, ai_title, cwd, entrypoint, first_timestamp, last_indexed_at"
        ") VALUES (?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(session_id) DO UPDATE SET"
        "  ai_title = COALESCE(excluded.ai_title, session_meta.ai_title),"
        "  cwd = COALESCE(session_meta.cwd, excluded.cwd),"
        "  entrypoint = COALESCE(session_meta.entrypoint, excluded.entrypoint),"
        "  first_timestamp ="
        "   COALESCE(session_meta.first_timestamp, excluded.first_timestamp),"
        "  last_indexed_at = excluded.last_indexed_at",
        [
            session_id,
            ai_title,
            cwd,
            entrypoint,
            first_timestamp.isoformat() if first_timestamp else None,
            _now(),
        ],
    )


# --- ingest_cursor ---

_CURSOR_COLS = (
    "session_id, transcript_path, last_message_uuid, last_indexed_at,"
    " file_mtime, file_size, memories_boundary_uuid, skip_ingest,"
    " mokuroku_extracted_event_id, mokuroku_last_attempt_at"
)


def get_cursor(session_id: str) -> IngestCursor | None:
    row = (
        get_conn()
        .execute(
            f"SELECT {_CURSOR_COLS} FROM ingest_cursor WHERE session_id = ?",
            [session_id],
        )
        .fetchone()
    )
    if row is None:
        return None
    return IngestCursor(**dict(row))


def create_cursor(
    session_id: str,
    transcript_path: str,
    memories_boundary_uuid: str | None,
) -> None:
    get_conn().execute(
        "INSERT OR IGNORE INTO ingest_cursor("
        " session_id, transcript_path, last_message_uuid, last_indexed_at,"
        " file_mtime, file_size, memories_boundary_uuid"
        ") VALUES (?, ?, '', ?, 0, 0, ?)",
        [session_id, transcript_path, _now(), memories_boundary_uuid],
    )


def advance_cursor(
    session_id: str,
    last_message_uuid: str,
    transcript_path: str,
) -> None:
    get_conn().execute(
        "UPDATE ingest_cursor SET last_message_uuid = ?, transcript_path = ?,"
        " last_indexed_at = ? WHERE session_id = ?",
        [last_message_uuid, transcript_path, _now(), session_id],
    )


def update_cursor_stat(session_id: str, file_mtime: float, file_size: int) -> None:
    get_conn().execute(
        "UPDATE ingest_cursor SET file_mtime = ?, file_size = ?, last_indexed_at = ?"
        " WHERE session_id = ?",
        [file_mtime, file_size, _now(), session_id],
    )


def is_tombstoned(session_id: str) -> bool:
    """削除tombstoneの確認。ingest の書込みトランザクション内で呼ぶこと
    (削除直後のinsertでデータが復活するレースを防ぐ)。"""
    row = (
        get_conn()
        .execute(
            "SELECT skip_ingest FROM ingest_cursor WHERE session_id = ?",
            [session_id],
        )
        .fetchone()
    )
    return bool(row and row[0])


def set_tombstone(session_id: str, skip_ingest: bool) -> None:
    get_conn().execute(
        "UPDATE ingest_cursor SET skip_ingest = ? WHERE session_id = ?",
        [int(skip_ingest), session_id],
    )


def reset_cursor_position(session_id: str) -> None:
    """restore用。cursorを先頭に戻し、catch-upの全読みで復元させる。"""
    get_conn().execute(
        "UPDATE ingest_cursor SET last_message_uuid = '', file_mtime = 0,"
        " file_size = 0 WHERE session_id = ?",
        [session_id],
    )


def list_cursors() -> list[IngestCursor]:
    rows = get_conn().execute(f"SELECT {_CURSOR_COLS} FROM ingest_cursor").fetchall()
    return [IngestCursor(**dict(r)) for r in rows]


def delete_cursor(session_id: str) -> None:
    get_conn().execute("DELETE FROM ingest_cursor WHERE session_id = ?", [session_id])


def set_mokuroku_boundary(session_id: str, event_id: int) -> None:
    get_conn().execute(
        "UPDATE ingest_cursor SET mokuroku_extracted_event_id = ? WHERE session_id = ?",
        [event_id, session_id],
    )


def set_mokuroku_attempt(session_id: str, at: datetime | None = None) -> None:
    get_conn().execute(
        "UPDATE ingest_cursor SET mokuroku_last_attempt_at = ? WHERE session_id = ?",
        [(at or datetime.now(timezone.utc)).isoformat(), session_id],
    )


# --- ingest_failures ---


def quarantine_line(
    transcript_path: str,
    byte_offset: int,
    raw_line: str,
    error: str,
) -> None:
    """poisonレコードを隔離する。cursor は前進させ、後から再処理できるよう原文を保持。"""
    line_hash = hashlib.sha1(raw_line.encode("utf-8", "replace")).hexdigest()
    get_conn().execute(
        "INSERT OR IGNORE INTO ingest_failures("
        " transcript_path, byte_offset, line_hash, raw_line, error"
        ") VALUES (?, ?, ?, ?, ?)",
        [transcript_path, byte_offset, line_hash, raw_line, error],
    )


def list_failures(transcript_path: str | None = None) -> list[sqlite3.Row]:
    sql = (
        "SELECT id, transcript_path, byte_offset, raw_line, error, retried"
        " FROM ingest_failures"
    )
    params: list = []
    if transcript_path is not None:
        sql += " WHERE transcript_path = ?"
        params.append(transcript_path)
    sql += " ORDER BY id"
    return get_conn().execute(sql, params).fetchall()


def delete_failure(failure_id: int) -> None:
    get_conn().execute("DELETE FROM ingest_failures WHERE id = ?", [failure_id])


def mark_failure_retried(failure_id: int, error: str) -> None:
    get_conn().execute(
        "UPDATE ingest_failures SET retried = retried + 1, error = ? WHERE id = ?",
        [error, failure_id],
    )


# --- events 検索 ---


def _fts_quote(query: str) -> str:
    """FTS5クエリをフレーズとして安全にクォートする (完全一致grep用途)。"""
    return '"' + query.replace('"', '""') + '"'


def search_events(
    query: str | None,
    types: list[str] | None = None,
    tool_name: str | None = None,
    file_path: str | None = None,
    session_id: str | None = None,
    project_path: str | None = None,
    include_sidechain: bool = True,
    limit: int = 20,
) -> list[dict]:
    """eventsをFTS5+構造化フィルタで検索する。query無しはフィルタのみで新しい順。"""
    conn = get_conn()
    where = []
    params: list = []
    if query:
        where.append("e.id IN (SELECT rowid FROM fts_events WHERE fts_events MATCH ?)")
        params.append(_fts_quote(query))
    if types:
        where.append(f"e.type IN ({','.join('?' * len(types))})")
        params.extend(types)
    if tool_name:
        where.append("e.tool_name = ?")
        params.append(tool_name)
    if file_path:
        where.append("e.file_path LIKE ?")
        params.append(f"%{file_path}%")
    if session_id:
        where.append("e.session_id = ?")
        params.append(session_id)
    if project_path:
        where.append(
            "e.session_id IN (SELECT session_id FROM session_meta WHERE cwd = ?)"
        )
        params.append(project_path)
    if not include_sidechain:
        where.append("e.is_sidechain = 0")

    sql = (
        "SELECT e.id, e.session_id, e.source_uuid, e.type, e.role, e.is_sidechain,"
        " e.timestamp, e.text, e.tool_name, e.tool_use_id, e.file_path, e.command"
        " FROM events e"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY e.timestamp DESC, e.id DESC LIMIT ?"
    params.append(limit)
    if query and len(query) < 3:
        # trigram tokenizer は3文字未満のフレーズにマッチしない
        return []
    rows = conn.execute(sql, params).fetchall()
    return [_event_row_to_dict(r) for r in rows]


def list_session_timeline(
    session_id: str,
    since: datetime | None = None,
    limit: int = 100,
) -> list[dict]:
    """セッション内の全typeイベントを時系列順に返す。"""
    sql = (
        "SELECT id, session_id, source_uuid, type, role, is_sidechain,"
        " timestamp, text, tool_name, tool_use_id, file_path, command"
        " FROM events WHERE session_id = ?"
    )
    params: list = [session_id]
    if since is not None:
        # 保存値は UTC ("+00:00") のISO文字列なので、比較値も UTC に正規化する
        # (naive な入力はローカル時刻とみなす)
        sql += " AND timestamp >= ?"
        params.append(since.astimezone(timezone.utc).isoformat())
    sql += " ORDER BY timestamp, id LIMIT ?"
    params.append(limit)
    rows = get_conn().execute(sql, params).fetchall()
    return [_event_row_to_dict(r) for r in rows]


def _event_row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    ts = d.get("timestamp")
    if isinstance(ts, datetime):
        d["timestamp"] = ts.isoformat()
    d["is_sidechain"] = bool(d.get("is_sidechain"))
    return d


# --- 会話ペア再構成 (memories upsert / mokuroku 抽出入力用) ---


def resolve_root_user_uuid(session_id: str, parent_uuid: str | None) -> str | None:
    """parentUuidをeventsで遡り、起点となるuser_messageのuuidを返す。

    tool_result のみの user レコードや system を跨いで遡及する。
    sidechain・compact summary の user_message は起点にしない。"""
    from .ingest.parser import COMPACT_SUMMARY_MARKER

    seen: set[str] = set()
    uuid = parent_uuid
    while uuid and uuid not in seen:
        seen.add(uuid)
        row = find_event_source_uuid(session_id, uuid)
        if row is None:
            return None
        if (
            row["type"] == "user_message"
            and not row["is_sidechain"]
            and row["payload_json"] != COMPACT_SUMMARY_MARKER
        ):
            return uuid
        uuid = row["parent_uuid"]
    return None


def find_last_user_uuid_before(session_id: str, before_event_id: int) -> str | None:
    """指定イベントより前の直近 user_message の uuid を返す (追記順フォールバック)。

    parentUuid 遡及は events 行を生まないレコード (thinking のみの assistant、
    テキスト無し attachment) で鎖が途切れるため、その場合に使う。"""
    from .ingest.parser import COMPACT_SUMMARY_MARKER

    row = (
        get_conn()
        .execute(
            "SELECT source_uuid FROM events"
            " WHERE session_id = ? AND type = 'user_message' AND is_sidechain = 0"
            " AND (payload_json IS NULL OR payload_json != ?)"
            " AND id < ?"
            " ORDER BY id DESC LIMIT 1",
            [session_id, COMPACT_SUMMARY_MARKER, before_event_id],
        )
        .fetchone()
    )
    return row["source_uuid"] if row else None


def _belongs_to_root(session_id: str, parent_uuid: str | None, root_uuid: str) -> bool:
    """assistantイベントのparent鎖が起点userに属するかを検証する。

    別branch (再生成等) のassistantが同区間に混入するのを防ぐ。
    鎖が途切れて判定不能な場合は本流とみなして含める。"""
    root = resolve_root_user_uuid(session_id, parent_uuid)
    return root is None or root == root_uuid


def reconstruct_pair(
    session_id: str,
    root_user_uuid: str,
    exclude_source_uuid: str | None = None,
) -> tuple[str, str, datetime | None] | None:
    """起点userのuuidから (user_text, agent_text, user_timestamp) をeventsから再構成する。

    agent側はプロセス内bufferに依存せず、次のuser_messageまでの
    assistant_messageのうち起点userに属するものを結合する (daemon再起動しても復元可能)。
    exclude_source_uuid は「これから挿入するレコード」を除外するために使う
    (呼び出し側がin-memoryのテキストを結合し、単一トランザクションで書く)。"""
    conn = get_conn()
    user_rows = conn.execute(
        "SELECT id, text, timestamp FROM events"
        " WHERE session_id = ? AND source_uuid = ? AND type = 'user_message'"
        " ORDER BY block_index",
        [session_id, root_user_uuid],
    ).fetchall()
    if not user_rows:
        return None
    user_text = "\n".join(r["text"] for r in user_rows if r["text"])
    first_id = user_rows[0]["id"]
    user_ts = user_rows[0]["timestamp"]

    next_user = conn.execute(
        "SELECT MIN(id) FROM events"
        " WHERE session_id = ? AND type = 'user_message' AND is_sidechain = 0"
        " AND id > ?",
        [session_id, first_id],
    ).fetchone()[0]

    sql = (
        "SELECT text, source_uuid, parent_uuid FROM events"
        " WHERE session_id = ? AND type = 'assistant_message'"
        " AND is_sidechain = 0 AND id > ?"
    )
    params: list = [session_id, first_id]
    if next_user is not None:
        sql += " AND id < ?"
        params.append(next_user)
    if exclude_source_uuid is not None:
        sql += " AND source_uuid != ?"
        params.append(exclude_source_uuid)
    sql += " ORDER BY id"
    agent_rows = conn.execute(sql, params).fetchall()

    verified: dict[str, bool] = {}
    parts: list[str] = []
    for r in agent_rows:
        if not r["text"]:
            continue
        uuid = r["source_uuid"]
        if uuid not in verified:
            verified[uuid] = _belongs_to_root(
                session_id, r["parent_uuid"], root_user_uuid
            )
        if verified[uuid]:
            parts.append(r["text"])
    agent_text = "\n\n".join(parts)
    return user_text, agent_text, user_ts


def fetch_conversation_events(
    session_id: str, after_event_id: int | None = None
) -> list[sqlite3.Row]:
    """mokuroku抽出入力用。境界以降のuser/assistant本文イベントを時系列で返す。
    compact summaryのuser_messageはユーザー発話ではないため除外する。"""
    from .ingest.parser import COMPACT_SUMMARY_MARKER

    sql = (
        "SELECT id, type, text FROM events"
        " WHERE session_id = ? AND type IN ('user_message', 'assistant_message')"
        " AND is_sidechain = 0 AND text != ''"
        " AND (payload_json IS NULL OR payload_json != ?)"
    )
    params: list = [session_id, COMPACT_SUMMARY_MARKER]
    if after_event_id is not None:
        sql += " AND id > ?"
        params.append(after_event_id)
    sql += " ORDER BY timestamp, id"
    return get_conn().execute(sql, params).fetchall()


def has_complete_pair_after(session_id: str, after_event_id: int | None) -> bool:
    """境界以降に「user発話 → assistant text」の完結ペアがあるか (mokurokuトリガー条件)。

    assistant単独 (境界前のuserへの続き発話) では発火させない。
    抽出入力に user が含まれず空レンダリングを繰り返すのを防ぐ。"""
    from .ingest.parser import COMPACT_SUMMARY_MARKER

    row = (
        get_conn()
        .execute(
            "SELECT 1 FROM events a"
            " WHERE a.session_id = ? AND a.type = 'assistant_message'"
            " AND a.is_sidechain = 0 AND a.text != '' AND a.id > ?"
            " AND EXISTS ("
            "   SELECT 1 FROM events u"
            "   WHERE u.session_id = a.session_id AND u.type = 'user_message'"
            "   AND u.is_sidechain = 0 AND u.text != ''"
            "   AND (u.payload_json IS NULL OR u.payload_json != ?)"
            "   AND u.id > ? AND u.id < a.id"
            " ) LIMIT 1",
            [
                session_id,
                after_event_id or 0,
                COMPACT_SUMMARY_MARKER,
                after_event_id or 0,
            ],
        )
        .fetchone()
    )
    return row is not None
