"""トランスクリプト読込のアダプタ。

kakolog 本体の `transcript.parse_jsonl` と `extractor.extract_conversations` を
mokuroku の境界で集約する。サービス層が直接 kakolog 本体に依存しないようにする。
"""

from __future__ import annotations

from ...extractor import extract_conversations as _extract_conversations
from ...models import ConversationPair
from ...transcript import parse_jsonl as _parse_jsonl


def load_conversation_pairs(transcript_path: str) -> list[ConversationPair]:
    """トランスクリプトパスから会話ペアを取り出す。"""
    return _extract_conversations(_parse_jsonl(transcript_path))


def render_conversation(pairs: list[ConversationPair]) -> str:
    """会話ペアを抽出LLMへの入力テキストに整形する。"""
    return "\n\n".join(f"USER: {p.user_turn}\nASSISTANT: {p.agent_turn}" for p in pairs)
