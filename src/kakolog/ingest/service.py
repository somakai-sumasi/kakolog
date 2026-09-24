"""transcript 1ファイルの増分取込 (docs/pull-ingest-design.md 2章・4章・6章)。

- カーソルは message uuid ベース。JSONL は追記専用と前提する
- コミット粒度はレコード単位。途中失敗しても処理済みレコードは確定する
- 末尾の不完全JSON行は cursor を進めず静かに中断 (次の modify で再取込)
- poison レコードは ingest_failures に隔離して cursor は前進する
- 除外 (exclude_paths / sdk-cli) は record 単位の cwd / entrypoint で判定し、
  除外中も cursor は追従させて中身だけ捨てる
- memories は assistant 応答検知時に events から会話ペアを再構成して upsert する
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .. import events_repository as ev_repo
from ..chunker import TurnChunk, to_chunks
from ..cleaner import clean_text
from ..config import is_excluded
from ..db import transaction
from ..embedder import embed_documents
from ..models import ConversationPair
from ..repository import (
    MemoryToSave,
    bind_source_uuid,
    delete_memories_by_session,
    find_memory_by_content,
    find_memory_id_by_source_uuid,
    insert_memory,
    update_memory_pair,
)
from ..service import touch_memories
from ..service.similarity import _find_similar
from .parser import ParsedRecord, parse_record

logger = logging.getLogger(__name__)

# cwd が一度も確定しないうちのレコードを保留する上限。
# 超えたら除外判定不能として全層スキップし cursor は前進させる
PENDING_BUFFER_LIMIT = 100

EXCLUDED_ENTRYPOINTS = frozenset({"sdk-cli"})


@dataclass
class IngestResult:
    events_inserted: int = 0
    memories_upserted: int = 0
    failures: int = 0
    records_skipped: int = 0
    halted_incomplete: bool = False


@dataclass
class _SessionState:
    session_id: str
    transcript_path: str
    force_sidechain: bool
    cwd: str | None = None
    entrypoint: str | None = None
    first_timestamp: datetime | None = None
    meta_written: bool = False
    boundary_passed: bool = True
    last_seen_ts: datetime | None = None
    pending: list[ParsedRecord] = field(default_factory=list)


def _read_lines(transcript_path: str) -> tuple[list[tuple[int, str]], bool]:
    """(byte_offset, line) のリストと「最終行が改行で終わっているか」を返す。"""
    lines: list[tuple[int, str]] = []
    with open(transcript_path, "rb") as f:
        data = f.read()
    ends_with_newline = data.endswith(b"\n")
    offset = 0
    for raw in data.split(b"\n"):
        text = raw.decode("utf-8", "replace").strip()
        if text:
            lines.append((offset, text))
        offset += len(raw) + 1
    return lines, ends_with_newline


def _last_event_uuid_in_lines(lines: list[tuple[int, str]]) -> str | None:
    """events 行を生む最後の uuid 持ちレコードの uuid を返す (legacy 境界用)。

    境界通過の再判定は events テーブルの uuid 存在で行うため、
    events を生まないレコード (テキスト無し attachment 等) を境界にすると
    永久に通過できなくなる。"""
    for _, line in reversed(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("uuid"):
            continue
        try:
            parsed = parse_record(rec, fallback_ts=datetime.now(timezone.utc))
        except ValueError:
            continue
        if parsed.kind == "events" and parsed.events:
            return rec["uuid"]
    return None


def _session_has_legacy_memories(session_id: str) -> bool:
    from ..db import get_conn

    row = (
        get_conn()
        .execute("SELECT 1 FROM memories WHERE session_id = ? LIMIT 1", [session_id])
        .fetchone()
    )
    return row is not None


def ingest_transcript(transcript_path: str) -> IngestResult:
    """transcript 1ファイルをカーソル位置から増分取込する。"""
    result = IngestResult()
    session_id = Path(transcript_path).stem
    try:
        st = os.stat(transcript_path)
    except OSError:
        return result

    state = _SessionState(
        session_id=session_id,
        transcript_path=transcript_path,
        force_sidechain="subagents" in Path(transcript_path).parts,
    )

    lines, ends_with_newline = _read_lines(transcript_path)
    if not lines:
        return result

    cursor = ev_repo.get_cursor(session_id)
    if cursor is None:
        boundary = None
        if _session_has_legacy_memories(session_id):
            # 移行カットオーバー: 既存 memories がある session は現時点の
            # transcript 末尾 uuid を legacy 境界として記録し、
            # 境界以前は memories 取込をスキップする (events は全量取込)
            boundary = _last_event_uuid_in_lines(lines)
        with transaction():
            ev_repo.create_cursor(session_id, transcript_path, boundary)
        cursor = ev_repo.get_cursor(session_id)
        assert cursor is not None

    boundary = cursor.memories_boundary_uuid
    state.boundary_passed = boundary is None or _boundary_already_passed(
        session_id, boundary
    )

    # skip フェーズ: last_message_uuid の行までを読み飛ばす。
    # 見つからない場合 (transcript 書き直し) は全読みし、冪等性キーで自然に skip。
    # cwd/entrypoint 確定後は部分文字列ゲートで JSON パースを省き O(n^2) 化を避ける
    start_idx = 0
    if cursor.last_message_uuid:
        target = cursor.last_message_uuid
        need_context = True
        for i, (_, line) in enumerate(lines):
            if not need_context:
                if target not in line and (not boundary or boundary not in line):
                    continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            uuid = rec.get("uuid")
            if boundary and uuid == boundary:
                state.boundary_passed = True
            if uuid == target:
                start_idx = i + 1
                break
            if need_context:
                if rec.get("timestamp"):
                    state.last_seen_ts = _parse_iso(rec["timestamp"])
                _inherit_context(state, rec)
                if (
                    state.cwd is not None
                    and state.entrypoint is not None
                    and state.last_seen_ts is not None
                ):
                    need_context = False

    last_index = len(lines) - 1
    for i in range(start_idx, len(lines)):
        byte_offset, line = lines[i]
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            if i == last_index and not ends_with_newline:
                # 書き込み途中の末尾行。cursor を進めず中断し、
                # 行が完成した後の modify イベントで再取込する
                result.halted_incomplete = True
                return result
            _quarantine(transcript_path, byte_offset, line, f"json: {e}", None)
            result.failures += 1
            continue

        try:
            parsed = parse_record(rec, fallback_ts=state.last_seen_ts)
        except ValueError as e:
            _quarantine(transcript_path, byte_offset, line, str(e), rec.get("uuid"))
            result.failures += 1
            if rec.get("uuid"):
                with transaction():
                    ev_repo.advance_cursor(session_id, rec["uuid"], transcript_path)
            continue

        _process_record(state, parsed, rec, result, boundary)

    if state.pending:
        # ファイル終端まで cwd 不明。除外判定不能として全層スキップ
        _flush_pending_as_skipped(state, result)

    if not result.halted_incomplete:
        with transaction():
            ev_repo.update_cursor_stat(session_id, st.st_mtime, st.st_size)
    return result


def _parse_iso(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _boundary_already_passed(session_id: str, boundary_uuid: str) -> bool:
    """過去の取込で境界を通過済みか (events に境界 uuid が存在するか)。"""
    return ev_repo.find_event_source_uuid(session_id, boundary_uuid) is not None


def _inherit_context(state: _SessionState, rec: dict) -> None:
    if state.cwd is None and rec.get("cwd"):
        state.cwd = rec["cwd"]
    if state.entrypoint is None and rec.get("entrypoint"):
        state.entrypoint = rec["entrypoint"]


def _quarantine(
    transcript_path: str,
    byte_offset: int,
    raw_line: str,
    error: str,
    _uuid: str | None,
) -> None:
    try:
        with transaction():
            ev_repo.quarantine_line(transcript_path, byte_offset, raw_line, error)
    except Exception:
        logger.exception("ingest: failed to quarantine line")


def _process_record(
    state: _SessionState,
    parsed: ParsedRecord,
    rec: dict,
    result: IngestResult,
    boundary: str | None,
) -> None:
    if parsed.timestamp is not None:
        state.last_seen_ts = parsed.timestamp
    if boundary and parsed.uuid == boundary:
        # 境界レコード自身は skip 対象、以降から memories 取込を開始する
        boundary_record = True
    else:
        boundary_record = False

    if parsed.kind == "drop":
        return

    _inherit_context_parsed(state, parsed)

    if state.cwd is None:
        # cwd 未確定のうちは除外判定できない。ai-title 含め保留 buffer に積み、
        # 確定後にまとめて処理する (除外セッションの session_meta 残留を防ぐ)
        state.pending.append(parsed)
        if len(state.pending) > PENDING_BUFFER_LIMIT:
            _flush_pending_as_skipped(state, result)
        return

    _flush_pending(state, result)
    _ingest_one(
        state,
        parsed,
        result,
        skip_memories=not state.boundary_passed,
    )
    if boundary_record:
        state.boundary_passed = True


def _flush_pending(state: _SessionState, result: IngestResult) -> None:
    if not state.pending:
        return
    pending = state.pending
    state.pending = []
    for p in pending:
        _ingest_one(state, p, result, skip_memories=not state.boundary_passed)


def _inherit_context_parsed(state: _SessionState, parsed: ParsedRecord) -> None:
    # cwd / entrypoint は「直近に確定した値」を継承する (セッション途中の
    # cd による除外プロジェクト移動にも record 単位で追従する)
    if parsed.cwd:
        state.cwd = parsed.cwd
    if parsed.entrypoint:
        state.entrypoint = parsed.entrypoint
    if state.first_timestamp is None and parsed.timestamp:
        state.first_timestamp = parsed.timestamp


def _is_excluded_state(state: _SessionState) -> bool:
    if state.entrypoint in EXCLUDED_ENTRYPOINTS:
        return True
    return is_excluded(state.cwd)


def _flush_pending_as_skipped(state: _SessionState, result: IngestResult) -> None:
    """cwd 不明のまま上限超過。除外判定不能として全層スキップし cursor だけ前進。"""
    last_uuid = None
    for p in state.pending:
        if p.uuid:
            last_uuid = p.uuid
    result.records_skipped += len(state.pending)
    state.pending = []
    if last_uuid:
        with transaction():
            ev_repo.advance_cursor(state.session_id, last_uuid, state.transcript_path)


def _ingest_one(
    state: _SessionState,
    parsed: ParsedRecord,
    result: IngestResult,
    skip_memories: bool,
) -> None:
    session_id = state.session_id

    if state.entrypoint in EXCLUDED_ENTRYPOINTS:
        # sdk-cli が先行レコードの ingest 後に判明した場合は
        # 先行分を削除して tombstone 化する
        _tombstone_if_ingested(session_id)
        _advance_only(state, parsed, result)
        return

    if is_excluded(state.cwd):
        _advance_only(state, parsed, result)
        return

    if parsed.kind == "ai_title":
        with transaction():
            if not ev_repo.is_tombstoned(session_id):
                ev_repo.upsert_session_meta(session_id, ai_title=parsed.ai_title)
        return

    events = list(parsed.events)
    if state.force_sidechain:
        from dataclasses import replace

        events = [replace(e, is_sidechain=True) for e in events]

    # tool_result の tool_name 補完 (対応する tool_use から引く)
    events = [_fill_tool_name(session_id, e) for e in events]

    # memories の準備 (再構成 + embedding 計算) はトランザクションの外で行い、
    # 書込み本体は events insert + memories upsert + cursor UPDATE を
    # 単一トランザクションにまとめる (レコード単位のコミット粒度)
    mem_prep = None if skip_memories else _prepare_pair_memory(session_id, events)

    with transaction():
        if ev_repo.is_tombstoned(session_id):
            # 削除直後の insert でデータが復活するレースを防ぐ
            if parsed.uuid:
                ev_repo.advance_cursor(session_id, parsed.uuid, state.transcript_path)
            return
        result.events_inserted += ev_repo.insert_events(session_id, events)
        if not state.meta_written and state.cwd is not None:
            ev_repo.upsert_session_meta(
                session_id,
                cwd=state.cwd,
                entrypoint=state.entrypoint,
                first_timestamp=state.first_timestamp,
            )
            state.meta_written = True
        if mem_prep is not None and _apply_pair_memory(session_id, mem_prep, state.cwd):
            result.memories_upserted += 1
        if parsed.uuid:
            ev_repo.advance_cursor(session_id, parsed.uuid, state.transcript_path)


def _fill_tool_name(session_id: str, event):
    from dataclasses import replace

    if event.type != "tool_result" or not event.tool_use_id or event.tool_name:
        return event
    row = ev_repo.lookup_tool_use(session_id, event.tool_use_id)
    if row is None:
        return event
    return replace(
        event,
        tool_name=row["tool_name"],
        file_path=row["file_path"],
        command=row["command"],
    )


def _advance_only(
    state: _SessionState, parsed: ParsedRecord, result: IngestResult
) -> None:
    """除外セッション: 中身を捨てて cursor だけ追従させる。"""
    result.records_skipped += 1
    if parsed.uuid:
        with transaction():
            ev_repo.advance_cursor(state.session_id, parsed.uuid, state.transcript_path)


def _tombstone_if_ingested(session_id: str) -> None:
    """sdk-cli 後判明時: 先行して取り込んだ events / memories / session_meta を削除。
    session_meta のみ (ai-title 先行) のケースも掃除するため、無条件に削除する。"""
    from ..db import get_conn

    with transaction():
        if ev_repo.is_tombstoned(session_id):
            return
        get_conn().execute("DELETE FROM events WHERE session_id = ?", [session_id])
        delete_memories_by_session(session_id)
        get_conn().execute(
            "DELETE FROM session_meta WHERE session_id = ?", [session_id]
        )
        ev_repo.set_tombstone(session_id, True)
        logger.info("ingest: tombstoned sdk-cli session %s", session_id)


@dataclass(frozen=True)
class _MemPrep:
    root_uuid: str
    chunk: TurnChunk
    embedding: list[float]


def _prepare_pair_memory(session_id: str, events: list) -> _MemPrep | None:
    """assistant のテキスト応答から memories upsert の材料を準備する。

    起点 user は parentUuid 遡及で決定し、鎖が events 行を生まないレコード
    (thinking のみの assistant 等) で途切れた場合は追記順で直近 user に落とす。
    ペア本文は DB の events (現レコードを除く) + in-memory の現イベントで
    再構成し、embedding までトランザクションの外で計算する。"""
    assistant_texts = [
        e
        for e in events
        if e.type == "assistant_message" and not e.is_sidechain and e.text.strip()
    ]
    if not assistant_texts:
        return None
    current_uuid = assistant_texts[0].source_uuid
    root_uuid = ev_repo.resolve_root_user_uuid(
        session_id, assistant_texts[0].parent_uuid
    )
    if root_uuid is None:
        root_uuid = ev_repo.find_last_user_uuid_before(session_id, 2**62)
    if root_uuid is None:
        return None

    pair = ev_repo.reconstruct_pair(
        session_id, root_uuid, exclude_source_uuid=current_uuid
    )
    if pair is None:
        return None
    user_text, agent_db_text, user_ts = pair
    current_text = "\n\n".join(e.text for e in assistant_texts if e.text.strip())
    agent_text = f"{agent_db_text}\n\n{current_text}" if agent_db_text else current_text

    cleaned = ConversationPair(
        user_turn=clean_text(user_text),
        agent_turn=clean_text(agent_text),
        timestamp=user_ts,
    )
    chunks = to_chunks([cleaned])
    if not chunks:
        return None
    chunk = chunks[0]

    existing = find_memory_id_by_source_uuid(root_uuid)
    if existing is not None and existing[1] == chunk.content:
        return None  # 内容不変 (再読込時の冪等パス)

    embedding = embed_documents([chunk.content])[0]
    return _MemPrep(root_uuid=root_uuid, chunk=chunk, embedding=embedding)


def _apply_pair_memory(
    session_id: str, prep: _MemPrep, project_path: str | None
) -> bool:
    """準備済みのペアを起点 user uuid をキーに upsert する。呼び出し側の
    トランザクション内で実行すること (events insert / cursor UPDATE と同一TX)。

    - あれば UPDATE (本文差し替え + embedding 再計算済みを反映)
    - なければ完全一致 safety net → 類似スキップ → INSERT
    - UPDATE 対象が無ければ INSERT 扱いにして _find_similar を再実行する
      (暫定 insert が類似スキップされた後の続き発話でも収束する)
    """
    chunk = prep.chunk
    existing = find_memory_id_by_source_uuid(prep.root_uuid)
    if existing is not None:
        if existing[1] == chunk.content:
            return False
        update_memory_pair(
            existing[0],
            chunk.user_turn,
            chunk.agent_turn,
            chunk.content,
            prep.embedding,
        )
        return True

    exact = find_memory_by_content(chunk.content, project_path)
    if exact is not None:
        # 移行期 safety net。uuid の紐付けは同一 session の legacy 行に限る
        # (別 session の記憶を後続 UPDATE で上書きしないため)
        if exact.session_id == session_id:
            bind_source_uuid(exact.id, prep.root_uuid)
        return False
    similar = _find_similar(prep.embedding, project_path)
    if similar is not None:
        touch_memories([similar])
        return False
    insert_memory(
        MemoryToSave(
            session_id=session_id,
            user_turn=chunk.user_turn,
            agent_turn=chunk.agent_turn,
            content=chunk.content,
            embedding=prep.embedding,
            project_path=project_path,
            last_accessed_at=chunk.timestamp,
            source_user_uuid=prep.root_uuid,
        )
    )
    return True


def retry_failures(transcript_path: str | None = None) -> dict:
    """ingest_failures の隔離レコードを現行 parser で再処理する (parser 修正後の運用用)。

    成功した行は events に挿入して隔離行を削除する。失敗は retried を加算して残す。
    memories 層は対象外 (必要なら cursor リセット + 再取込で対応)。"""
    processed = succeeded = 0
    for row in ev_repo.list_failures(transcript_path):
        processed += 1
        session_id = Path(row["transcript_path"]).stem
        try:
            rec = json.loads(row["raw_line"])
            parsed = parse_record(rec, fallback_ts=datetime.now(timezone.utc))
        except (json.JSONDecodeError, ValueError) as e:
            with transaction():
                ev_repo.mark_failure_retried(row["id"], str(e))
            continue
        if (parsed.cwd and is_excluded(parsed.cwd)) or (
            parsed.entrypoint in EXCLUDED_ENTRYPOINTS
        ):
            with transaction():
                ev_repo.delete_failure(row["id"])
            continue
        with transaction():
            if parsed.kind == "events" and not ev_repo.is_tombstoned(session_id):
                ev_repo.insert_events(session_id, list(parsed.events))
            ev_repo.delete_failure(row["id"])
        succeeded += 1
    return {"processed": processed, "succeeded": succeeded}
