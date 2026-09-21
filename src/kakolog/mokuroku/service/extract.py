"""SessionEnd 後の抽出パイプライン。

5段階に分割:
1. _load_conversation: トランスクリプト→会話テキスト
2. _extract_notes: 会話テキスト→抽出LLMで ExtractedNote 列
3. _validate_grounded: 元会話との類似度検証で幻覚を除外
4. _embed_notes: 受理ノートを embedding 化
5. _persist_notes: ファイル+DB に保存

extract_and_save 本体はオーケストレーションのみで、各段階を順に呼ぶ。
段階ごとの失敗ハンドリングと早期 return を独立させる。
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ulid import ULID

from .. import config as _config
from ..adapters.embedding import Embedder, cosine_similarity, get_default_embedder
from ..adapters.exclusion import is_excluded_source
from ..adapters.transcript import load_conversation_pairs, render_conversation
from ..db import transaction
from ..extractor import extract_notes as _extract_notes_via_llm
from ..models import ExtractedNote, ExtractionReport, Note
from ..repository import (
    fetch_embeddings_by_ids,
    list_tags,
    list_topics,
    search_vec,
    touch_entry,
)
from ..sync import save_note_to_file_and_db
from ..validator import filter_grounded

logger = logging.getLogger(__name__)


def _report(
    extracted: int = 0,
    saved: int = 0,
    rejected: int = 0,
    deduped: int = 0,
    skipped: bool = False,
    error: str | None = None,
) -> ExtractionReport:
    return ExtractionReport(
        extracted=extracted,
        saved=saved,
        rejected=rejected,
        deduped=deduped,
        skipped=skipped,
        error=error,
    )


def _write_status(
    report: ExtractionReport,
    session_id: str,
    transcript_path: str,
    status_path: Path | None = None,
) -> None:
    """最後の抽出サマリを JSON ファイルに書き出す。`kakolog mokuroku status` で参照する。

    書き込み失敗は warning ログのみで握りつぶす (本処理を阻害しないため)。
    atomic rename で部分書き込みを避ける。tempfile は try/finally で確実にクリーンアップ。
    """
    if status_path is None:
        status_path = _config.STATUS_FILE_PATH
    payload = {
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
        "session_id": session_id,
        "transcript_path": transcript_path,
        **asdict(report),
    }
    tmp_path: str | None = None
    try:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".mokuroku-status-", suffix=".json", dir=str(status_path.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, status_path)
        tmp_path = None
    except OSError as e:
        logger.warning("mokuroku status write failed: %s", e)
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def _load_conversation(transcript_path: str) -> str | None:
    try:
        pairs = load_conversation_pairs(transcript_path)
    except (OSError, ValueError) as e:
        logger.warning("mokuroku extract: failed to read transcript: %s", e)
        raise
    text = render_conversation(pairs).strip()
    return text or None


def _existing_vocab() -> tuple[list[tuple[str, int]], list[str]]:
    """LLMへ渡す既存語彙。topicは(name, count)で細分化判断の材料にする。"""
    return list_topics(), [t for t, _ in list_tags()]


def _extract_notes(conversation: str) -> list[ExtractedNote]:
    topics, tags = _existing_vocab()
    return _extract_notes_via_llm(
        conversation, existing_topics=topics, existing_tags=tags
    )


def _validate_grounded(
    conversation: str,
    notes: list[ExtractedNote],
    embedder: Embedder,
) -> tuple[list[ExtractedNote], list[tuple]]:
    return filter_grounded(conversation, notes, embedder=embedder)


def _embed_notes(notes: list[ExtractedNote], embedder: Embedder) -> list[list[float]]:
    return embedder.embed_documents([n.content for n in notes])


def _find_similar_entry_id(embedding: list[float]) -> str | None:
    """類似度がSIMILARITY_THRESHOLD以上の既存ノートのidを返す。

    本体saveの `_find_similar` と同じ方式。ただしmokurokuは同一事実が
    別topicへ言い換えで拡散するのを防ぐため、topicで絞らず全体から探す。
    """
    candidates = search_vec(embedding, limit=5)
    if not candidates:
        return None
    ids = [cid for cid, _ in candidates]
    emb_map = fetch_embeddings_by_ids(ids)
    for cid in ids:
        if cid not in emb_map:
            continue
        if cosine_similarity(embedding, emb_map[cid]) >= _config.SIMILARITY_THRESHOLD:
            return cid
    return None


def _persist_notes(
    session_id: str,
    accepted: list[ExtractedNote],
    embeddings: list[list[float]],
    root: Path,
) -> tuple[int, int]:
    """受理ノートを保存し (saved, deduped) を返す。

    既存ノートと類似度が高いものはinsertせず、既存側のlast_accessed_atを更新する。
    """
    now = datetime.now(timezone.utc)
    saved = 0
    deduped = 0
    for note, emb in zip(accepted, embeddings):
        similar_id = _find_similar_entry_id(emb)
        if similar_id is not None:
            with transaction():
                touch_entry(similar_id)
            deduped += 1
            logger.info(
                "mokuroku extract: deduped note (topic=%s, similar_to=%s)",
                note.topic,
                similar_id,
            )
            continue
        persisted = Note(
            id=str(ULID()),
            type=note.type,
            topic=note.topic,
            tags=tuple(note.tags),
            content=note.content,
            source_excerpt=note.source_excerpt,
            source_session_id=session_id,
            created_at=now,
            conflicts_with=(),
        )
        try:
            save_note_to_file_and_db(persisted, emb, root=root)
            saved += 1
        except (OSError, ValueError) as e:
            logger.warning(
                "mokuroku extract: failed to save note (topic=%s): %s",
                note.topic,
                e,
            )
    return saved, deduped


def _run_stages(
    conversation: str,
    session_id: str,
    root: Path,
    embedder: Embedder,
) -> ExtractionReport:
    """会話テキスト→抽出→検証→embedding→保存の共通ステージ。"""
    notes = _extract_notes(conversation)
    if not notes:
        return _report()

    accepted, rejected = _validate_grounded(conversation, notes, embedder)
    if not accepted:
        return _report(extracted=len(notes), rejected=len(rejected))

    embeddings = _embed_notes(accepted, embedder)
    saved, deduped = _persist_notes(session_id, accepted, embeddings, root)
    return _report(
        extracted=len(notes), saved=saved, rejected=len(rejected), deduped=deduped
    )


def _run_extraction(
    transcript_path: str,
    session_id: str,
    root: Path,
    embedder: Embedder,
    cwd: str | None = None,
) -> ExtractionReport:
    try:
        if is_excluded_source(transcript_path, cwd):
            logger.info(
                "mokuroku extract: session excluded (session_id=%s, cwd=%s)",
                session_id,
                cwd,
            )
            return _report(skipped=True)
        conversation = _load_conversation(transcript_path)
    except (OSError, ValueError) as e:
        return _report(error=str(e))
    if conversation is None:
        return _report()

    return _run_stages(conversation, session_id, root, embedder)


def extract_and_save_from_text(
    session_id: str,
    conversation: str,
    root: Path | None = None,
    embedder: Embedder | None = None,
) -> ExtractionReport:
    """レンダリング済み会話テキストから抽出する (pull型アイドル検知経路)。

    除外・sidechain・削除済みのフィルタは events 再構成の段階で適用済みの
    前提なので、ここでは除外判定を行わない。"""
    if root is None:
        root = _config.ROOT_DIR
    embedder = embedder or get_default_embedder()
    conversation = conversation.strip()
    if not conversation:
        return _report()
    try:
        report = _run_stages(conversation, session_id, root, embedder)
    except Exception as e:  # noqa: BLE001 — ingest スレッドを絶対に落とさない
        logger.exception("mokuroku extract (events): unexpected error")
        report = _report(error=f"{type(e).__name__}: {e}")
    _write_status(report, session_id, "<events>")
    return report


def extract_and_save(
    session_id: str,
    transcript_path: str,
    root: Path | None = None,
    embedder: Embedder | None = None,
    cwd: str | None = None,
) -> ExtractionReport:
    """セッション会話から事実を抽出してファイル + DB に保存する。

    本体saveと同じ除外設定に従い、除外セッションは抽出せず skipped で返す。
    エラーは握りつぶしてログに残す。kakolog本体の save を阻害しないこと。
    最終結果は STATUS_FILE_PATH に書き出して `kakolog mokuroku status` で見られる。
    予期しない例外も含めて全て捕捉し、必ず status ファイルを書く契約を守る。
    """
    if root is None:
        root = _config.ROOT_DIR
    embedder = embedder or get_default_embedder()
    try:
        report = _run_extraction(transcript_path, session_id, root, embedder, cwd=cwd)
    except Exception as e:  # noqa: BLE001 — SessionEnd 経由の呼び出しを絶対に落とさない
        logger.exception("mokuroku extract: unexpected error")
        report = _report(error=f"{type(e).__name__}: {e}")
    _write_status(report, session_id, transcript_path)
    return report
