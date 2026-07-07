"""Embedder Protocol と既定実装。

mokuroku のドメイン/サービス層は Embedder Protocol だけに依存し、
具体実装 (kakolog本体の Ruri v3-30m) は本ファイル内のアダプタに閉じ込める。
テストは set_default_embedder() で差し替える。
"""

from __future__ import annotations

from typing import Protocol

from ...embedder import (
    cosine_similarity as _kakolog_cosine,
)
from ...embedder import (
    embed_document as _kakolog_embed_document,
)
from ...embedder import (
    embed_documents as _kakolog_embed_documents,
)
from ...embedder import (
    embed_query as _kakolog_embed_query,
)


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...
    def embed_document(self, text: str) -> list[float]: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class KakologEmbedder:
    """kakolog本体の embedder を mokuroku 用 Protocol に適合させるアダプタ。"""

    def embed_query(self, text: str) -> list[float]:
        return _kakolog_embed_query(text)

    def embed_document(self, text: str) -> list[float]:
        return _kakolog_embed_document(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _kakolog_embed_documents(texts)


def cosine_similarity(a, b) -> float:
    return _kakolog_cosine(a, b)


_default: Embedder | None = None


def get_default_embedder() -> Embedder:
    global _default
    if _default is None:
        _default = KakologEmbedder()
    return _default


def set_default_embedder(embedder: Embedder | None) -> None:
    """テスト等で差し替える。None を渡すと既定 (KakologEmbedder) に戻る。"""
    global _default
    _default = embedder
