"""source_excerpt のベクトル類似度検証。

会話の全テキストを文/段落単位で分割し、source_excerpt との最大コサイン類似度が
閾値以上なら accept、未満なら幻覚として reject する。
"""

from __future__ import annotations

import logging
import re

from .adapters.embedding import (
    Embedder,
    cosine_similarity,
    get_default_embedder,
)
from .config import SOURCE_EXCERPT_SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[。．！？\n])\s*")


def split_segments(text: str, min_length: int = 10) -> list[str]:
    """会話テキストを検証用セグメントに分割する。

    句点 (`。`)、改行で分割し、短すぎるセグメント (min_length未満) は前段に結合する。
    """
    raw = [s.strip() for s in _SENTENCE_SPLIT.split(text)]
    raw = [s for s in raw if s]
    merged: list[str] = []
    buf = ""
    for s in raw:
        if not buf:
            buf = s
        elif len(buf) < min_length:
            buf += " " + s
        else:
            merged.append(buf)
            buf = s
    if buf:
        merged.append(buf)
    return merged


def verify_excerpts(
    conversation: str,
    excerpts: list[str],
    threshold: float = SOURCE_EXCERPT_SIMILARITY_THRESHOLD,
    embedder: Embedder | None = None,
) -> list[tuple[bool, float]]:
    """各 excerpt について (accept, max_similarity) のリストを返す。"""
    segments = split_segments(conversation)
    if not segments or not excerpts:
        return [(False, 0.0) for _ in excerpts]

    emb = embedder or get_default_embedder()
    seg_embs = emb.embed_documents(segments)
    exc_embs = emb.embed_documents(excerpts)
    results: list[tuple[bool, float]] = []
    for exc_emb in exc_embs:
        max_sim = max(cosine_similarity(exc_emb, s) for s in seg_embs)
        results.append((max_sim >= threshold, max_sim))
    return results


def filter_grounded(
    conversation: str,
    notes: list,
    threshold: float = SOURCE_EXCERPT_SIMILARITY_THRESHOLD,
    embedder: Embedder | None = None,
) -> tuple[list, list[tuple]]:
    """source_excerpt が元会話に実在する note だけ通す。

    返り値: (accepted_notes, rejected_log)
    rejected_log は (note, max_similarity) のリスト。
    """
    if not notes:
        return [], []
    excerpts = [n.source_excerpt for n in notes]
    verdicts = verify_excerpts(
        conversation, excerpts, threshold=threshold, embedder=embedder
    )
    accepted = []
    rejected = []
    for note, (ok, sim) in zip(notes, verdicts):
        if ok:
            accepted.append(note)
        else:
            rejected.append((note, sim))
            logger.warning(
                "mokuroku reject (sim=%.3f < %.2f): topic=%s excerpt=%s",
                sim,
                threshold,
                note.topic,
                note.source_excerpt[:80],
            )
    return accepted, rejected
