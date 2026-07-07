"""mokuroku層のドメインモデル。

全てのコレクション型は tuple で表現し、frozen=True と合わせて真の不変性を保つ。
JSON/dict 直列化はドメイン層に置かず serializers.py に分離する。
"""

from dataclasses import dataclass, field
from datetime import datetime

from pydantic import BaseModel, Field

from .config import (
    MAX_CONTENT_LENGTH,
    MAX_SOURCE_EXCERPT_LENGTH,
    MAX_TOPIC_LENGTH,
    NoteType,
)


class ExtractedNote(BaseModel):
    """抽出LLMが返す1ノート。idは抽出後に付与する。"""

    type: NoteType
    topic: str = Field(min_length=1, max_length=MAX_TOPIC_LENGTH)
    tags: list[str] = Field(default_factory=list)
    content: str = Field(min_length=1, max_length=MAX_CONTENT_LENGTH)
    source_excerpt: str = Field(min_length=1, max_length=MAX_SOURCE_EXCERPT_LENGTH)


class ExtractionResult(BaseModel):
    """抽出LLM出力全体。"""

    notes: list[ExtractedNote] = Field(default_factory=list)


@dataclass(frozen=True)
class Note:
    """ファイル/DB上の1ノート (frontmatter + 本文)。

    tags/conflicts_with は tuple[str, ...] で真の不変性を保つ。
    """

    id: str
    type: NoteType
    topic: str
    tags: tuple[str, ...]
    content: str
    source_excerpt: str
    source_session_id: str | None
    created_at: datetime
    conflicts_with: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class MokurokuEntry:
    """DBから取得した1ノートの検索インデックス行 (ドメイン値)。

    embedding は永続化に必要な副次情報であってドメインの一部ではない。
    embedding が要る呼び出し側は repository.fetch_embeddings_by_ids() を別途呼ぶ。
    content_hash は note 単位の差分検出に使う SHA-256 hex。
    """

    id: str
    type: str
    topic: str
    tags: tuple[str, ...]
    content: str
    content_hash: str
    source_excerpt: str
    source_session_id: str | None
    file_path: str
    file_mtime: float
    conflicts_with: tuple[str, ...]
    created_at: datetime
    last_accessed_at: datetime


@dataclass(frozen=True)
class MokurokuSearchResult:
    """mokuroku検索結果1件 (ドメイン値、直列化責務は持たない)。"""

    entry: MokurokuEntry
    score: float


@dataclass(frozen=True)
class ExtractionReport:
    """`extract_and_save` の実行結果。dictではなくドメイン値として返す。

    deduped は既存ノートとの類似度チェックでinsertをスキップした件数。
    skipped は除外設定 (exclude_paths / entrypoint) により抽出自体を行わなかったこと。
    """

    extracted: int = 0
    saved: int = 0
    rejected: int = 0
    deduped: int = 0
    skipped: bool = False
    error: str | None = None


@dataclass(frozen=True)
class ResetReport:
    """`reset_store` の実行結果。dictではなくドメイン値として返す。"""

    removed_root: bool
    removed_db: bool
    removed_status: bool
