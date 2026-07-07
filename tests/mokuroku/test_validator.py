"""validator.py の単体テスト (embedderはFake Protocol実装)。"""

from dataclasses import dataclass

from kakolog.mokuroku.models import ExtractedNote
from kakolog.mokuroku.validator import (
    filter_grounded,
    split_segments,
    verify_excerpts,
)


@dataclass
class FakeEmbedder:
    """テキスト内容に応じて固定ベクトルを返すFake。"""

    keyword: str = ""

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_document(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            out.append([1.0, 0.0] if self.keyword and self.keyword in t else [0.0, 1.0])
        return out


def test_split_segments_japanese():
    text = "これは長めの文1です、十分な文字数。これは長めの文2です、こちらも十分。"
    segs = split_segments(text)
    assert "これは長めの文1です、十分な文字数。" in segs
    assert "これは長めの文2です、こちらも十分。" in segs


def test_split_segments_short_merged_with_next():
    text = "短い。長めの後続セグメントになる文章です。"
    segs = split_segments(text)
    assert any("短い" in s and "長めの後続" in s for s in segs)


def test_verify_excerpts_accept_when_segment_matches():
    fake = FakeEmbedder(keyword="テスト")
    results = verify_excerpts(
        "前置き。これはテストです。", ["テスト"], threshold=0.9, embedder=fake
    )
    accept, sim = results[0]
    assert accept is True
    assert sim > 0.9


def test_verify_excerpts_reject_when_no_match():
    fake = FakeEmbedder(keyword="match")
    results = verify_excerpts(
        "not related text", ["match here"], threshold=0.9, embedder=fake
    )
    accept, sim = results[0]
    assert accept is False
    assert sim < 0.9


def test_filter_grounded():
    notes = [
        ExtractedNote(
            type="feedback",
            topic="t",
            tags=[],
            content="c1",
            source_excerpt="real",
        ),
        ExtractedNote(
            type="feedback",
            topic="t",
            tags=[],
            content="c2",
            source_excerpt="hallucinated",
        ),
    ]
    fake = FakeEmbedder(keyword="real")
    accepted, rejected = filter_grounded(
        "real text", notes, threshold=0.9, embedder=fake
    )
    assert len(accepted) == 1
    assert accepted[0].content == "c1"
    assert len(rejected) == 1
    assert rejected[0][0].content == "c2"
