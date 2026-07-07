"""service層 + syncのend-to-endテスト (embedderはFake Protocol実装)。"""

import json
from unittest.mock import patch

import numpy as np

from kakolog.mokuroku.db import EMBEDDING_DIM
from kakolog.mokuroku.models import ExtractedNote, ExtractionReport
from kakolog.mokuroku.repository import get_entry_by_id, list_topics
from kakolog.mokuroku.serializers import search_result_to_dict
from kakolog.mokuroku.service.add import add_note
from kakolog.mokuroku.service.extract import _write_status, extract_and_save
from kakolog.mokuroku.service.remove import remove
from kakolog.mokuroku.service.search import search
from kakolog.mokuroku.service.topics import list_tags
from kakolog.mokuroku.service.topics import list_topics as svc_list_topics
from kakolog.mokuroku.sync import lazy_sync


class FixedEmbedder:
    """常に同じ (またはseedで決まる) ベクトルを返すFake。"""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        self._vec = v.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._vec

    def embed_document(self, text: str) -> list[float]:
        return self._vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec for _ in texts]


def test_add_note_writes_file_and_db(mokuroku_db, mokuroku_root):
    note = ExtractedNote(
        type="feedback",
        topic="kakolog/testing",
        tags=["t"],
        content="本文",
        source_excerpt="引用",
    )
    saved = add_note(
        note,
        source_session_id="sess1",
        root=mokuroku_root,
        embedder=FixedEmbedder(1),
    )

    file_path = mokuroku_root / "kakolog" / "testing" / f"{saved.id}.md"
    assert file_path.exists()
    db_entry = get_entry_by_id(saved.id)
    assert db_entry is not None
    assert db_entry.topic == "kakolog/testing"
    assert db_entry.source_session_id == "sess1"
    assert db_entry.tags == ("t",)


def test_search_by_query(mokuroku_db, mokuroku_root):
    embedder = FixedEmbedder(42)
    for i in range(3):
        add_note(
            ExtractedNote(
                type="feedback",
                topic="a",
                tags=[],
                content=f"本文{i}",
                source_excerpt="x",
            ),
            root=mokuroku_root,
            embedder=embedder,
        )

    results = search(query="dummy", limit=3, embedder=embedder)
    assert len(results) == 3


def test_search_filter_by_type(mokuroku_db, mokuroku_root):
    embedder = FixedEmbedder(7)
    add_note(
        ExtractedNote(
            type="feedback", topic="a", tags=[], content="x", source_excerpt="y"
        ),
        root=mokuroku_root,
        embedder=embedder,
    )
    add_note(
        ExtractedNote(
            type="project", topic="b", tags=[], content="x2", source_excerpt="y2"
        ),
        root=mokuroku_root,
        embedder=embedder,
    )

    results = search(query="q", type_="feedback", embedder=embedder)
    assert all(r.entry.type == "feedback" for r in results)
    assert len(results) == 1


def test_search_no_query(mokuroku_db, mokuroku_root):
    embedder = FixedEmbedder(1)
    add_note(
        ExtractedNote(
            type="feedback",
            topic="kakolog/x",
            tags=["t"],
            content="c",
            source_excerpt="s",
        ),
        root=mokuroku_root,
        embedder=embedder,
    )

    results = search(topic_prefix="kakolog")
    assert len(results) == 1
    assert results[0].entry.topic == "kakolog/x"
    payload = search_result_to_dict(results[0])
    assert payload["topic"] == "kakolog/x"
    assert payload["tags"] == ["t"]


def test_remove(mokuroku_db, mokuroku_root):
    embedder = FixedEmbedder(2)
    saved = add_note(
        ExtractedNote(
            type="feedback",
            topic="kakolog/x",
            tags=[],
            content="本文",
            source_excerpt="s",
        ),
        root=mokuroku_root,
        embedder=embedder,
    )
    file_path = mokuroku_root / "kakolog" / "x" / f"{saved.id}.md"
    assert file_path.exists()
    assert get_entry_by_id(saved.id) is not None

    ok = remove(saved.id, root=mokuroku_root)
    assert ok is True
    assert get_entry_by_id(saved.id) is None
    assert not file_path.exists()


def test_lazy_sync_picks_up_manual_edit(mokuroku_db, mokuroku_root):
    """ユーザーが手動で .md を書いた場合に lazy_sync が DB に取り込むこと。"""
    md = mokuroku_root / "manual" / "note" / "01MANUAL00000000000000000A.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        """---
id: 01MANUAL00000000000000000A
type: project
tags: [hand]
created_at: 2026-06-30T12:00:00+00:00
source_session_id: null
source_excerpt: 手動引用
conflicts_with: []
---
手動で書いたノート本文
""",
        encoding="utf-8",
    )

    embedder = FixedEmbedder(3)
    report = lazy_sync(root=mokuroku_root, embedder=embedder)

    assert report.embedded_notes == 1
    assert report.touched_notes == 0
    assert report.upserted_notes == 1  # 後方互換 alias
    db_entry = get_entry_by_id("01MANUAL00000000000000000A")
    assert db_entry is not None
    assert db_entry.topic == "manual/note"


def test_lazy_sync_unchanged_note_skips_embed(mokuroku_db, mokuroku_root):
    """既存noteがそのまま残っている場合、再embed されず touch だけ走る。"""
    import os

    embedder = FixedEmbedder(11)
    saved = add_note(
        ExtractedNote(
            type="feedback",
            topic="kakolog/cache",
            tags=[],
            content="再embed されないはず",
            source_excerpt="s",
        ),
        root=mokuroku_root,
        embedder=embedder,
    )
    file_path = mokuroku_root / "kakolog" / "cache" / f"{saved.id}.md"
    # mtime を未来に更新するが本文は変えない
    future = file_path.stat().st_mtime + 10
    os.utime(file_path, (future, future))

    report = lazy_sync(root=mokuroku_root, embedder=embedder)
    assert report.embedded_notes == 0
    assert report.touched_notes == 1
    assert get_entry_by_id(saved.id) is not None


def test_lazy_sync_changed_note_re_embedded(mokuroku_db, mokuroku_root):
    """ファイル内のcontent書き換えで該当noteだけ再embed される。"""
    embedder = FixedEmbedder(12)
    saved = add_note(
        ExtractedNote(
            type="feedback",
            topic="kakolog/edit",
            tags=[],
            content="旧本文",
            source_excerpt="s",
        ),
        root=mokuroku_root,
        embedder=embedder,
    )
    file_path = mokuroku_root / "kakolog" / "edit" / f"{saved.id}.md"
    # 本文だけ書き換える (同一 id・新content)
    text = file_path.read_text(encoding="utf-8")
    file_path.write_text(text.replace("旧本文", "新本文"), encoding="utf-8")

    report = lazy_sync(root=mokuroku_root, embedder=embedder)
    assert report.embedded_notes == 1
    assert report.touched_notes == 0
    got = get_entry_by_id(saved.id)
    assert got is not None
    assert got.content == "新本文"


def test_lazy_sync_removes_when_file_gone(mokuroku_db, mokuroku_root):
    embedder = FixedEmbedder(4)
    saved = add_note(
        ExtractedNote(
            type="feedback",
            topic="kakolog/x",
            tags=[],
            content="c",
            source_excerpt="s",
        ),
        root=mokuroku_root,
        embedder=embedder,
    )

    file_path = mokuroku_root / "kakolog" / "x" / f"{saved.id}.md"
    file_path.unlink()

    report = lazy_sync(root=mokuroku_root, embedder=embedder)
    assert str(file_path) in report.deleted_files
    assert get_entry_by_id(saved.id) is None


def test_list_topics_and_tags_service(mokuroku_db, mokuroku_root):
    embedder = FixedEmbedder(5)
    add_note(
        ExtractedNote(
            type="feedback",
            topic="kakolog/x",
            tags=["a"],
            content="c1",
            source_excerpt="s",
        ),
        root=mokuroku_root,
        embedder=embedder,
    )

    topics = svc_list_topics()
    assert {"topic": "kakolog/x", "count": 1} in topics
    tags = list_tags()
    assert {"tag": "a", "count": 1} in tags

    # repository.list_topics 直接呼び出し
    assert ("kakolog/x", 1) in list_topics()


def test_write_status_writes_json(tmp_path):
    """_write_status が JSON ファイルを書き出し、内容が読み戻せる。"""
    status_path = tmp_path / "status.json"
    _write_status(
        ExtractionReport(extracted=3, saved=2, rejected=1),
        session_id="sess-1",
        transcript_path="/tmp/t.jsonl",
        status_path=status_path,
    )
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["session_id"] == "sess-1"
    assert data["transcript_path"] == "/tmp/t.jsonl"
    assert data["extracted"] == 3
    assert data["saved"] == 2
    assert data["rejected"] == 1
    assert data["error"] is None
    assert "timestamp" in data


def test_write_status_records_error(tmp_path):
    """エラー時も error フィールドが書き出される。"""
    status_path = tmp_path / "status.json"
    _write_status(
        ExtractionReport(error="boom"),
        session_id="sess-2",
        transcript_path="/tmp/t.jsonl",
        status_path=status_path,
    )
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["error"] == "boom"


def test_write_status_swallows_oserror(tmp_path, caplog):
    """書き込み先がディレクトリ作成不能でも例外を伝播せずログのみ。"""
    import logging

    caplog.set_level(logging.WARNING, logger="kakolog.mokuroku.service.extract")
    bad_path = tmp_path / "not_a_dir_file"
    bad_path.write_text("")  # ファイルがparent扱いになり mkdir で失敗
    status_path = bad_path / "status.json"
    _write_status(
        ExtractionReport(),
        session_id="sess",
        transcript_path="/tmp/t.jsonl",
        status_path=status_path,
    )
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "mokuroku status write failed" in msg


def test_extract_and_save_swallows_unexpected_exception(
    tmp_path, monkeypatch, mokuroku_db, mokuroku_root
):
    """_run_extraction が予期しない例外を投げても、握りつぶして status を書く。"""
    status_path = tmp_path / "status.json"
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    from unittest.mock import patch as _patch

    embedder = FixedEmbedder()
    with (
        _patch(
            "kakolog.mokuroku.service.extract._run_extraction",
            side_effect=RuntimeError("kaboom"),
        ),
        _patch(
            "kakolog.mokuroku.service.extract.get_default_embedder",
            return_value=embedder,
        ),
    ):
        report = extract_and_save("sess-err", "/tmp/whatever.jsonl")
    assert "kaboom" in (report.error or "")
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert "kaboom" in (data["error"] or "")


def test_extract_and_save_writes_status_on_empty_transcript(
    tmp_path, monkeypatch, mokuroku_db, mokuroku_root
):
    """transcript が空のときも status が書かれる (saved=0)。"""
    status_path = tmp_path / "status.json"
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("")
    embedder = FixedEmbedder()
    with patch(
        "kakolog.mokuroku.service.extract.get_default_embedder", return_value=embedder
    ):
        report = extract_and_save("sess-3", str(empty_jsonl))
    assert report.saved == 0
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["session_id"] == "sess-3"
    assert data["saved"] == 0


def test_extract_and_save_skips_excluded_session(
    tmp_path, monkeypatch, mokuroku_db, mokuroku_root
):
    """除外対象セッションでは抽出LLMを呼ばず skipped=True で返す。"""
    status_path = tmp_path / "status.json"
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    embedder = FixedEmbedder()
    with (
        patch(
            "kakolog.mokuroku.service.extract.is_excluded_source",
            return_value=True,
        ),
        patch("kakolog.mokuroku.service.extract._extract_notes_via_llm") as mock_llm,
        patch(
            "kakolog.mokuroku.service.extract.get_default_embedder",
            return_value=embedder,
        ),
    ):
        report = extract_and_save("sess-ex", "/tmp/t.jsonl", cwd="/excluded/proj")
    assert report.skipped is True
    assert report.saved == 0
    mock_llm.assert_not_called()
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["skipped"] is True


def test_persist_notes_dedupes_similar_note(
    tmp_path, monkeypatch, mokuroku_db, mokuroku_root
):
    """既存ノートと類似度が高い抽出ノートはinsertされずdedupedに数えられる。"""
    status_path = tmp_path / "status.json"
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-dup",
                "timestamp": "2026-07-08T10:00:00Z",
                "message": {"role": "user", "content": "Pythonは3.11を使う"},
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "sessionId": "sess-dup",
                "timestamp": "2026-07-08T10:00:01Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "了解しました"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # FixedEmbedderは全テキストに同一ベクトルを返すので、2件目は必ず類似ヒットする
    notes = [
        ExtractedNote(
            type="project",
            topic="kakolog/python",
            tags=[],
            content="Pythonは3.11を使う",
            source_excerpt="Pythonは3.11を使う",
        ),
        ExtractedNote(
            type="project",
            topic="kakolog/python/version",
            tags=[],
            content="Python 3.11を利用する方針",
            source_excerpt="Pythonは3.11を使う",
        ),
    ]
    embedder = FixedEmbedder()
    with (
        patch(
            "kakolog.mokuroku.service.extract.is_excluded_source",
            return_value=False,
        ),
        patch(
            "kakolog.mokuroku.service.extract._extract_notes_via_llm",
            return_value=notes,
        ),
        patch(
            "kakolog.mokuroku.service.extract.filter_grounded",
            return_value=(notes, []),
        ),
        patch(
            "kakolog.mokuroku.service.extract.get_default_embedder",
            return_value=embedder,
        ),
    ):
        report = extract_and_save("sess-dup", str(transcript))
    assert report.saved == 1
    assert report.deduped == 1
    assert ("kakolog/python", 1) in list_topics()
    assert ("kakolog/python/version", 1) not in list_topics()
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["deduped"] == 1


def test_extract_and_save_writes_status_with_extracted_notes(
    tmp_path, monkeypatch, mokuroku_db, mokuroku_root
):
    """抽出LLMが返したノートが saved されたとき status に件数が反映される。"""
    status_path = tmp_path / "status.json"
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    # トランスクリプトを最低限のJSONLで作る
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-4",
                "timestamp": "2026-06-30T10:00:00Z",
                "message": {"role": "user", "content": "Pythonは3.11を使う"},
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "sessionId": "sess-4",
                "timestamp": "2026-06-30T10:00:01Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "了解しました"}],
                },
            }
        )
        + "\n"
    )
    fake_note = ExtractedNote(
        type="project",
        topic="kakolog/python",
        tags=[],
        content="Pythonは3.11を使う",
        source_excerpt="Pythonは3.11を使う",
    )
    embedder = FixedEmbedder()
    with (
        patch(
            "kakolog.mokuroku.service.extract._extract_notes_via_llm",
            return_value=[fake_note],
        ),
        patch(
            "kakolog.mokuroku.service.extract.filter_grounded",
            return_value=([fake_note], []),
        ),
        patch(
            "kakolog.mokuroku.service.extract.get_default_embedder",
            return_value=embedder,
        ),
    ):
        report = extract_and_save("sess-4", str(transcript))
    assert report.extracted == 1
    assert report.saved == 1
    data = json.loads(status_path.read_text(encoding="utf-8"))
    assert data["extracted"] == 1
    assert data["saved"] == 1
    assert data["session_id"] == "sess-4"
