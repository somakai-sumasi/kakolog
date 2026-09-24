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


def _render_conversation(rows) -> tuple[str, int | None]:
    """user/assistant イベント列を抽出LLM入力に整形する (USER:/ASSISTANT: 形式)。

    (テキスト, レンダリングに実際に含めた最後の events.id) を返す。
    末尾の user のみ (assistant 未応答) のペアは含めないため、境界を
    そこまで進めず次回の抽出対象として残せる。"""
    parts: list[str] = []
    current_user: list[str] = []
    current_agent: list[str] = []
    pair_last_id: int | None = None
    last_included_id: int | None = None

    def flush():
        nonlocal last_included_id
        if current_user and current_agent:
            parts.append(
                f"USER: {' '.join(current_user)}\nASSISTANT: {' '.join(current_agent)}"
            )
            last_included_id = pair_last_id
        current_user.clear()
        current_agent.clear()

    for row in rows:
        if row["type"] == "user_message":
            if current_agent:
                flush()
            current_user.append(row["text"])
            pair_last_id = row["id"]
        else:
            if current_user:
                current_agent.append(row["text"])
                pair_last_id = row["id"]
    flush()
    return "\n\n".join(parts), last_included_id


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
    conversation, last_included_id = _render_conversation(rows)
    if not conversation or last_included_id is None:
        # ペアが完結していない (user のみ等)。境界は動かさず次回に持ち越す
        with transaction():
            ev_repo.set_mokuroku_attempt(session_id)
        return False

    report = extract_and_save_from_text(session_id, conversation)
    with transaction():
        if report.error:
            # 失敗時のみ再試行間隔を記録する (バックオフは失敗時限定。
            # 成功時に記録すると次の新規ペア抽出まで6時間遅延してしまう)
            ev_repo.set_mokuroku_attempt(session_id)
        else:
            # 境界は「レンダリングに含めた最後のイベント」まで前進させる。
            # 末尾の未完結 user を通過させると次回 assistant だけが
            # fetch されペアが恒久的に抽出漏れするため
            ev_repo.set_mokuroku_boundary(session_id, last_included_id)
    logger.info(
        "mokuroku idle extract: session=%s saved=%s error=%s",
        session_id,
        getattr(report, "saved", None),
        report.error,
    )
    return not report.error
