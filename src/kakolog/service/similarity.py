"""ベクトル類似度による重複チェック。"""

from ..config import SIMILARITY_THRESHOLD
from ..embedder import cosine_similarity
from ..models import Memory, SearchScope
from ..repository import (
    fetch_embeddings_by_ids,
    fetch_memories_by_ids,
    search_vec,
)


def _find_similar(
    embedding: list[float],
    project_path: str | None,
) -> Memory | None:
    """同一project_path内で類似度がSIMILARITY_THRESHOLD以上のメモリを返す。
    KNNの段階でscopeを適用し、他プロジェクトが上位を占めても検出漏れしない。"""
    scope = SearchScope.of(project_path=project_path)
    candidate_ids = search_vec(embedding, limit=5, scope=scope)
    if not candidate_ids:
        return None
    memories = fetch_memories_by_ids(candidate_ids, scope)
    if not memories:
        return None
    emb_map = fetch_embeddings_by_ids([m.id for m in memories])
    for m in memories:
        if m.id not in emb_map:
            continue
        if cosine_similarity(embedding, emb_map[m.id]) >= SIMILARITY_THRESHOLD:
            return m
    return None
