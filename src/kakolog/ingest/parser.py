"""JSONL レコード → events 行への分解 (純粋関数)。

1 JSONL レコードは複数の events 行に分解される (assistant 1レコード =
text + tool_use×N 等)。冪等性キーは (source_uuid, type, block_index)。
block_index は content 配列の出現順なので再読込でも決定的。
パース不能・想定外構造は ValueError を投げ、呼び出し側が ingest_failures に隔離する。
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime

# 意図的に捨てる type の明示 allowlist。未知 type は ingest_failures 行きにする
# (新 type の見落とし検知を兼ねる)。
DROP_TYPES = frozenset(
    {
        "last-prompt",  # 直近ユーザープロンプトの冗長コピー。本体は user レコード
        "mode",  # normal/plan 等のモード変更ログ
        "permission-mode",  # auto/default 等の権限モード変更ログ
        "atis-latch",  # 中身空。Anthropic 内部フラグ
        "file-history-snapshot",  # 情報量ゼロ。file-history-delta で足りる
        "bridge-session",  # リモートセッション同期メタ (2026-09 実データで確認)
        "queue-operation",  # プロンプトキュー操作。実行時に user レコード化される
        "cost-state",  # コスト集計メタ
        "pr-link",  # PR紐付けメタ
        "continued-in",  # 継続先セッションへのリンクメタ
        "fork-context-ref",  # forkエージェントの文脈参照メタ
    }
)


@dataclass(frozen=True)
class EventToInsert:
    source_uuid: str
    block_index: int
    type: str
    text: str
    timestamp: datetime
    parent_uuid: str | None = None
    role: str | None = None
    is_sidechain: bool = False
    tool_name: str | None = None
    tool_use_id: str | None = None
    file_path: str | None = None
    command: str | None = None
    payload_json: str | None = None


@dataclass(frozen=True)
class ParsedRecord:
    """1 JSONL レコードの解析結果。

    kind:
      - "events": events 行として取込
      - "ai_title": session_meta の ai_title を upsert
      - "drop": 意図的に捨てる type
    """

    kind: str
    uuid: str | None = None  # cursor 対象 (uuid 持ちレコードのみ)
    events: tuple[EventToInsert, ...] = field(default_factory=tuple)
    ai_title: str | None = None
    cwd: str | None = None
    entrypoint: str | None = None
    is_sidechain: bool = False
    timestamp: datetime | None = None


def _parse_ts(raw: str | None, fallback: datetime | None) -> datetime:
    if raw:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if fallback is not None:
        return fallback
    raise ValueError("record has no timestamp and no fallback")


def _tool_use_event(rec: dict, block: dict, index: int, ts: datetime) -> EventToInsert:
    name = block.get("name") or "unknown"
    tool_input = block.get("input") or {}
    file_path = tool_input.get("file_path")
    command = tool_input.get("command") if name == "Bash" else None
    if command:
        text = f"{name}: {command}"
    elif file_path:
        text = f"{name}: {file_path}"
    else:
        text = name
    return EventToInsert(
        source_uuid=rec["uuid"],
        block_index=index,
        type="tool_use",
        role="assistant",
        text=text,
        timestamp=ts,
        parent_uuid=rec.get("parentUuid"),
        is_sidechain=bool(rec.get("isSidechain")),
        tool_name=name,
        tool_use_id=block.get("id"),
        file_path=file_path,
        command=command,
        payload_json=json.dumps(tool_input, ensure_ascii=False),
    )


def _tool_result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt == "text":
                parts.append(b.get("text", ""))
            elif bt == "image":
                parts.append("[image]")
            elif bt == "tool_reference":
                parts.append(f"[tool_reference: {b.get('name', '')}]")
        return "\n".join(parts)
    return ""


# memories ペアリング除外用マーカー。raw には取り込むが起点userにしない
COMPACT_SUMMARY_MARKER = '{"isCompactSummary": true}'


def _turn_events(rec: dict, fallback_ts: datetime | None) -> list[EventToInsert]:
    role = rec.get("message", {}).get("role") or rec.get("type")
    content = rec.get("message", {}).get("content", "")
    ts = _parse_ts(rec.get("timestamp"), fallback_ts)
    sidechain = bool(rec.get("isSidechain"))
    parent = rec.get("parentUuid")
    uuid = rec["uuid"]
    msg_type = "user_message" if role == "user" else "assistant_message"
    marker = (
        COMPACT_SUMMARY_MARKER
        if role == "user" and rec.get("isCompactSummary")
        else None
    )

    events: list[EventToInsert] = []
    if isinstance(content, str):
        events.append(
            EventToInsert(
                source_uuid=uuid,
                block_index=0,
                type=msg_type,
                role=role,
                text=content,
                timestamp=ts,
                parent_uuid=parent,
                is_sidechain=sidechain,
                payload_json=marker,
            )
        )
        return events

    if not isinstance(content, list):
        raise ValueError(f"unexpected content type: {type(content).__name__}")

    for i, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        bt = block.get("type")
        if bt == "thinking":
            continue  # 思考ブロックは取込対象外 (設計3章の type 列挙に含めない)
        if bt == "text":
            events.append(
                EventToInsert(
                    source_uuid=uuid,
                    block_index=i,
                    type=msg_type,
                    role=role,
                    text=block.get("text", ""),
                    timestamp=ts,
                    parent_uuid=parent,
                    is_sidechain=sidechain,
                    payload_json=marker,
                )
            )
        elif bt == "tool_use":
            events.append(_tool_use_event(rec, block, i, ts))
        elif bt == "tool_result":
            events.append(
                EventToInsert(
                    source_uuid=uuid,
                    block_index=i,
                    type="tool_result",
                    role=role,
                    text=_tool_result_text(block.get("content")),
                    timestamp=ts,
                    parent_uuid=parent,
                    is_sidechain=sidechain,
                    tool_use_id=block.get("tool_use_id"),
                )
            )
    return events


def _system_events(rec: dict, fallback_ts: datetime | None) -> list[EventToInsert]:
    ts = _parse_ts(rec.get("timestamp"), fallback_ts)
    subtype = rec.get("subtype", "")
    body = rec.get("content") if isinstance(rec.get("content"), str) else ""
    text = f"{subtype}: {body}" if body else subtype
    return [
        EventToInsert(
            source_uuid=rec["uuid"],
            block_index=0,
            type="system_message",
            role="system",
            text=text,
            timestamp=ts,
            parent_uuid=rec.get("parentUuid"),
            is_sidechain=bool(rec.get("isSidechain")),
            tool_use_id=rec.get("toolUseID"),
        )
    ]


def _attachment_text(att: dict) -> str:
    parts: list[str] = []
    for key in ("text", "content", "prompt", "stdout", "stderr"):
        v = att.get(key)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    return "\n".join(parts)


def _attachment_events(rec: dict, fallback_ts: datetime | None) -> list[EventToInsert]:
    att = rec.get("attachment") or {}
    text = _attachment_text(att)
    if not text:
        # テキストの無い添付 (environment snapshot 等) はイベント化しない。
        # uuid 持ちなので cursor は呼び出し側で前進する
        return []
    ts = _parse_ts(rec.get("timestamp"), fallback_ts)
    att_type = att.get("type", "")
    return [
        EventToInsert(
            source_uuid=rec["uuid"],
            block_index=0,
            type="attachment",
            text=f"{att_type}: {text}" if att_type else text,
            timestamp=ts,
            parent_uuid=rec.get("parentUuid"),
            is_sidechain=bool(rec.get("isSidechain")),
            tool_use_id=att.get("toolUseID"),
        )
    ]


def _stable_block_index(tracking_path: str, backup_time: str) -> int:
    """(trackingPath, backupTime) の安定ハッシュを整数化する。

    file-history-delta は自身の uuid を持たず messageId を source_uuid に
    流用するため、同一 messageId 内で決定的に一意な block_index が必要。
    60bit に収めて SQLite INTEGER で扱う。"""
    digest = hashlib.sha1(f"{tracking_path}|{backup_time}".encode()).hexdigest()
    return int(digest[:15], 16)


def _file_edit_events(rec: dict, fallback_ts: datetime | None) -> list[EventToInsert]:
    message_id = rec.get("messageId")
    tracking_path = rec.get("trackingPath")
    if not message_id or not tracking_path:
        raise ValueError("file-history-delta missing messageId/trackingPath")
    backup = rec.get("backup") or {}
    backup_time = str(backup.get("backupTime", ""))
    ts = _parse_ts(rec.get("timestamp"), fallback_ts)
    return [
        EventToInsert(
            source_uuid=message_id,
            block_index=_stable_block_index(tracking_path, backup_time),
            type="file_edit",
            text=f"file_edit: {tracking_path}",
            timestamp=ts,
            file_path=tracking_path,
            payload_json=json.dumps(backup, ensure_ascii=False),
        )
    ]


def parse_record(rec: dict, fallback_ts: datetime | None = None) -> ParsedRecord:
    """1レコードを解析する。未知 type や壊れた構造は ValueError。"""
    rec_type = rec.get("type")

    if rec_type in DROP_TYPES:
        return ParsedRecord(kind="drop")

    if rec_type == "ai-title":
        return ParsedRecord(kind="ai_title", ai_title=rec.get("aiTitle"))

    if rec_type == "agent-name":
        # サブエージェントセッションの名前。ai_title と同じ扱いで session_meta へ
        return ParsedRecord(kind="ai_title", ai_title=rec.get("agentName"))

    if rec_type == "file-history-delta":
        events = _file_edit_events(rec, fallback_ts)
        return ParsedRecord(
            kind="events", events=tuple(events), timestamp=events[0].timestamp
        )

    if rec_type in ("user", "assistant", "system", "attachment"):
        if not rec.get("uuid"):
            raise ValueError(f"{rec_type} record without uuid")
        if rec_type in ("user", "assistant"):
            events = _turn_events(rec, fallback_ts)
        elif rec_type == "system":
            events = _system_events(rec, fallback_ts)
        else:
            events = _attachment_events(rec, fallback_ts)
        ts = (
            events[0].timestamp
            if events
            else _parse_ts(rec.get("timestamp"), fallback_ts)
        )
        return ParsedRecord(
            kind="events",
            uuid=rec["uuid"],
            events=tuple(events),
            cwd=rec.get("cwd"),
            entrypoint=rec.get("entrypoint"),
            is_sidechain=bool(rec.get("isSidechain")),
            timestamp=ts,
        )

    raise ValueError(f"unknown record type: {rec_type!r}")
