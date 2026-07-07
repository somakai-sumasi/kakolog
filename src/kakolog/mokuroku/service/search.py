"""mokuroku の検索。

クエリありの場合: ベクトル検索 → 構造化フィルタで絞り込み。
クエリなしの場合: 構造化フィルタのみで list_entries を返す。
"""

from __future__ import annotations

from ..adapters.embedding import Embedder, get_default_embedder
from ..db import transaction
from ..models import MokurokuEntry, MokurokuSearchResult
from ..repository import (
    get_entry_by_id,
    list_entries,
    search_vec,
    touch_entry,
)


def _matches_filters(
    entry: MokurokuEntry,
    type_: str | None,
    topic_prefix: str | None,
    tags: list[str] | None,
) -> bool:
    if type_ and entry.type != type_:
        return False
    if topic_prefix:
        norm = topic_prefix.rstrip("/")
        if not (entry.topic == norm or entry.topic.startswith(norm + "/")):
            return False
    if tags and not set(tags).issubset(set(entry.tags)):
        return False
    return True


def search(
    query: str | None = None,
    type_: str | None = None,
    topic_prefix: str | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
    embedder: Embedder | None = None,
) -> list[MokurokuSearchResult]:
    if not query:
        entries = list_entries(
            type_=type_, topic_prefix=topic_prefix, tags=tags, limit=limit
        )
        return [MokurokuSearchResult(entry=e, score=0.0) for e in entries]

    embedder = embedder or get_default_embedder()
    embedding = embedder.embed_query(query)
    # フィルタ後の上位limit件を返したいので、ベクトル検索は多めに取得
    raw = search_vec(embedding, limit=max(limit * 5, 50))

    results: list[MokurokuSearchResult] = []
    for entry_id, distance in raw:
        entry = get_entry_by_id(entry_id)
        if entry is None:
            continue
        if not _matches_filters(entry, type_, topic_prefix, tags):
            continue
        results.append(MokurokuSearchResult(entry=entry, score=1.0 - distance))
        if len(results) >= limit:
            break

    if results:
        with transaction():
            for r in results:
                touch_entry(r.entry.id)

    return results
