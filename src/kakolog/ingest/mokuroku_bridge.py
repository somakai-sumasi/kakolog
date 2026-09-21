"""mokuroku アイドル検知抽出 (docs/pull-ingest-design.md 6章)。

SessionEnd が無いため、最終追記から一定時間経過したセッションを対象に
events から会話を再構成して抽出する。境界は events.id 基準
(`ingest_cursor.mokuroku_extracted_event_id`)。
"""

import logging
from datetime import datetime, timedelta, timezone

from .. import events_repository as ev_repo
from ..db import transaction

logger = logging.getLogger(__name__)

IDLE_MINUTES = 60
RETRY_BACKOFF_HOURS = 6


def is_extraction_due(
    cursor: ev_repo.IngestCursor, now: datetime | None = None
) -> bool:
    """トリガー条件の判定。定期再走査時と job 実行直前の両方で呼ぶ。"""
    now = now or datetime.now(timezone.utc)
    if cursor.skip_ingest:
        return False
    if cursor.file_mtime <= 0:
        return False
    last_append = datetime.fromtimestamp(cursor.file_mtime, tz=timezone.utc)
    if now - last_append < timedelta(minutes=IDLE_MINUTES):
        return False
    if cursor.mokuroku_last_attempt_at is not None:
        attempt = cursor.mokuroku_last_attempt_at
        if attempt.tzinfo is None:
            attempt = attempt.replace(tzinfo=timezone.utc)
        if now - attempt < timedelta(hours=RETRY_BACKOFF_HOURS):
            return False
    # 抽出済み境界以降に assistant text を含む完結ペアがあるか
    return ev_repo.has_complete_pair_after(
        cursor.session_id, cursor.mokuroku_extracted_event_id
    )


def _render_conversation(rows) -> str:
    """user/assistant イベント列を抽出LLM入力に整形する (USER:/ASSISTANT: 形式)。"""
    parts: list[str] = []
    current_user: list[str] = []
    current_agent: list[str] = []

    def flush():
        if current_user and current_agent:
            parts.append(
                f"USER: {' '.join(current_user)}\nASSISTANT: {' '.join(current_agent)}"
            )
        current_user.clear()
        current_agent.clear()

    for row in rows:
        if row["type"] == "user_message":
            if current_agent:
                flush()
            current_user.append(row["text"])
        else:
            if current_user:
                current_agent.append(row["text"])
    flush()
    return "\n\n".join(parts)


def run_extraction(session_id: str) -> bool:
    """1セッション分の抽出を実行する。開始したら中断しない。

    mokuroku.db と memory.db は別DBで原子性が無いため、note 保存成功後に
    境界を前進させる。クラッシュ時は再抽出になるが既存 dedupe で許容。
    """
    from ..mokuroku.service.extract import extract_and_save_from_text

    cursor = ev_repo.get_cursor(session_id)
    if cursor is None or not is_extraction_due(cursor):
        return False  # 実行直前の再確認で対象なし (削除済み等) は自然に skip

    rows = ev_repo.fetch_conversation_events(
        session_id, cursor.mokuroku_extracted_event_id
    )
    if not rows:
        return False
    max_event_id = max(r["id"] for r in rows)
    conversation = _render_conversation(rows)
    if not conversation:
        # ペアが完結していない (user のみ等)。境界は動かさず次回に持ち越す
        with transaction():
            ev_repo.set_mokuroku_attempt(session_id)
        return False

    report = extract_and_save_from_text(session_id, conversation)
    with transaction():
        if report.error:
            # 失敗時は再試行間隔だけ記録し、境界は前進させない
            ev_repo.set_mokuroku_attempt(session_id)
        else:
            ev_repo.set_mokuroku_boundary(session_id, max_event_id)
            ev_repo.set_mokuroku_attempt(session_id)
    logger.info(
        "mokuroku idle extract: session=%s saved=%s error=%s",
        session_id,
        getattr(report, "saved", None),
        report.error,
    )
    return not report.error
