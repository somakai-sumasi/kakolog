"""ドメイン値の dict 変換 (MCP境界専用)。

ドメインモデルに直列化メソッドを混ぜないため、変換は独立関数として置く。
"""

from __future__ import annotations

from .models import MokurokuEntry, MokurokuSearchResult


def entry_to_dict(entry: MokurokuEntry) -> dict:
    return {
        "id": entry.id,
        "type": entry.type,
        "topic": entry.topic,
        "tags": list(entry.tags),
        "content": entry.content,
        "source_excerpt": entry.source_excerpt,
        "source_session_id": entry.source_session_id,
        "file_path": entry.file_path,
        "conflicts_with": list(entry.conflicts_with),
        "created_at": entry.created_at.isoformat(),
        "last_accessed_at": entry.last_accessed_at.isoformat(),
    }


def search_result_to_dict(result: MokurokuSearchResult) -> dict:
    payload = entry_to_dict(result.entry)
    payload["score"] = result.score
    return payload
