"""セッション単位の削除 / 復元 (docs/pull-ingest-design.md 6章)。

pull 型では transcript が残っている限り catch-up が再取込するため、
削除には tombstone (ingest_cursor.skip_ingest) が必須。
mokuroku は連動削除しない (確定した事実ノートは mokuroku_remove で個別判断)。
"""

import logging

from .. import events_repository as ev_repo
from ..db import get_conn, transaction
from ..repository import delete_memories_by_session

logger = logging.getLogger(__name__)


def delete_session(session_id: str) -> dict:
    """セッションの events / memories / session_meta / ingest_failures を削除し
    tombstone を立てる。同一トランザクションで実行する。"""
    with transaction():
        conn = get_conn()
        cursor = ev_repo.get_cursor(session_id)
        events_deleted = conn.execute(
            "DELETE FROM events WHERE session_id = ?", [session_id]
        ).rowcount
        memories_deleted = delete_memories_by_session(session_id)
        conn.execute("DELETE FROM session_meta WHERE session_id = ?", [session_id])
        if cursor is not None:
            conn.execute(
                "DELETE FROM ingest_failures WHERE transcript_path = ?",
                [cursor.transcript_path],
            )
            ev_repo.set_tombstone(session_id, True)
        else:
            # cursor が無い場合も tombstone を残し、catch-up の再取込を防ぐ
            ev_repo.create_cursor(session_id, "", None)
            ev_repo.set_tombstone(session_id, True)
    logger.info(
        "delete_session: %s (events=%d, memories=%d)",
        session_id,
        events_deleted,
        memories_deleted,
    )
    return {
        "session_id": session_id,
        "events_deleted": events_deleted,
        "memories_deleted": memories_deleted,
    }


def restore_session(session_id: str) -> dict:
    """tombstone を解除し cursor をリセットする。
    transcript が残っていれば catch-up の全読みで復元される。"""
    with transaction():
        ev_repo.set_tombstone(session_id, False)
        ev_repo.reset_cursor_position(session_id)
    return {"session_id": session_id, "restored": True}
