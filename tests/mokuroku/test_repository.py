"""repository.py の単体テスト。"""

from datetime import datetime, timezone

import pytest

from kakolog.mokuroku.db import transaction
from kakolog.mokuroku.repository import (
    EntryToSave,
    delete_entries_by_file,
    delete_entry,
    fetch_embeddings_by_ids,
    fetch_hashes_by_file,
    get_entry_by_id,
    hash_content,
    insert_entry,
    list_entries,
    list_file_paths,
    list_tags,
    list_topics,
    search_vec,
    touch_entry,
    update_entry_location,
    upsert_entry,
)


def _make_entry(
    id_: str,
    topic: str = "kakolog/testing",
    type_: str = "feedback",
    tags: tuple[str, ...] = ("testing",),
    content: str = "ファクト本文",
) -> EntryToSave:
    return EntryToSave(
        id=id_,
        type=type_,
        topic=topic,
        tags=tags,
        content=content,
        content_hash="h-" + id_[:8],
        source_excerpt="引用",
        source_session_id="sess1",
        file_path=f"/tmp/{topic.replace('/', '_')}.md",
        file_mtime=1.0,
        created_at=datetime(2026, 6, 30, 12, 0, 0, tzinfo=timezone.utc),
    )


def test_write_outside_transaction_raises(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with pytest.raises(RuntimeError):
        insert_entry(e, sample_embedding)


def test_insert_and_get(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
    got = get_entry_by_id(e.id)
    assert got is not None
    assert got.id == e.id
    assert got.topic == "kakolog/testing"
    assert got.tags == ("testing",)


def test_upsert_replaces(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
    e2 = _make_entry("01AAAA0000000000000000000A", topic="kakolog/updated")
    with transaction():
        upsert_entry(e2, sample_embedding)
    got = get_entry_by_id(e.id)
    assert got is not None
    assert got.topic == "kakolog/updated"


def test_delete(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
        assert delete_entry(e.id) is True
    assert get_entry_by_id(e.id) is None
    with transaction():
        assert delete_entry(e.id) is False


def test_delete_by_file(mokuroku_db, sample_embedding):
    e1 = _make_entry("01AAAA0000000000000000000A")
    e2 = _make_entry("01BBBB0000000000000000000B")
    with transaction():
        insert_entry(e1, sample_embedding)
        insert_entry(e2, sample_embedding)
        ids = delete_entries_by_file(e1.file_path)
    assert set(ids) == {e1.id, e2.id}
    assert list_file_paths() == []


def test_list_topics_and_tags(mokuroku_db, sample_embedding):
    with transaction():
        insert_entry(
            _make_entry("01AAAA0000000000000000000A", topic="kakolog/a", tags=("x",)),
            sample_embedding,
        )
        insert_entry(
            _make_entry(
                "01BBBB0000000000000000000B", topic="kakolog/b", tags=("x", "y")
            ),
            sample_embedding,
        )
    topics = list_topics()
    assert ("kakolog/a", 1) in topics
    assert ("kakolog/b", 1) in topics

    topics_prefix = list_topics("kakolog")
    assert {t[0] for t in topics_prefix} == {"kakolog/a", "kakolog/b"}

    counts = dict(list_tags())
    assert counts["x"] == 2
    assert counts["y"] == 1


def test_list_entries_topic_prefix(mokuroku_db, sample_embedding):
    with transaction():
        insert_entry(
            _make_entry("01AAAA0000000000000000000A", topic="kakolog/a"),
            sample_embedding,
        )
        insert_entry(
            _make_entry("01BBBB0000000000000000000B", topic="other/b"),
            sample_embedding,
        )
    entries = list_entries(topic_prefix="kakolog")
    assert [e.id for e in entries] == ["01AAAA0000000000000000000A"]


def test_list_entries_tags_filter(mokuroku_db, sample_embedding):
    with transaction():
        insert_entry(
            _make_entry("01AAAA0000000000000000000A", tags=("a", "b")),
            sample_embedding,
        )
        insert_entry(
            _make_entry("01BBBB0000000000000000000B", tags=("a",)),
            sample_embedding,
        )
    entries = list_entries(tags=["b"])
    assert [e.id for e in entries] == ["01AAAA0000000000000000000A"]


def test_search_vec_returns_close_first(mokuroku_db):
    import numpy as np

    e1_emb = np.zeros(256, dtype=np.float32)
    e1_emb[0] = 1.0
    e2_emb = np.zeros(256, dtype=np.float32)
    e2_emb[1] = 1.0
    with transaction():
        insert_entry(_make_entry("01AAAA0000000000000000000A"), e1_emb.tolist())
        insert_entry(_make_entry("01BBBB0000000000000000000B"), e2_emb.tolist())
    results = search_vec(e1_emb.tolist(), limit=2)
    assert results[0][0] == "01AAAA0000000000000000000A"


def test_touch_entry_requires_transaction(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
    with pytest.raises(RuntimeError):
        touch_entry(e.id)
    with transaction():
        touch_entry(e.id)


def test_fetch_embeddings(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
    emb_map = fetch_embeddings_by_ids([e.id])
    assert e.id in emb_map
    assert emb_map[e.id].shape == (256,)


def test_hash_content_stable():
    assert hash_content("abc") == hash_content("abc")
    assert hash_content("abc") != hash_content("abd")


def test_fetch_hashes_by_file(mokuroku_db, sample_embedding):
    e1 = _make_entry("01AAAA0000000000000000000A")
    e2 = _make_entry("01BBBB0000000000000000000B")
    with transaction():
        insert_entry(e1, sample_embedding)
        insert_entry(e2, sample_embedding)
    hashes = fetch_hashes_by_file(e1.file_path)
    assert hashes == {e1.id: e1.content_hash, e2.id: e2.content_hash}


def test_update_entry_location(mokuroku_db, sample_embedding):
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
        update_entry_location(e.id, "/new/path.md", 999.5)
    got = get_entry_by_id(e.id)
    assert got is not None
    assert got.file_path == "/new/path.md"
    assert got.file_mtime == 999.5
    # content_hash は変わらない
    assert got.content_hash == e.content_hash


def test_upsert_does_not_touch_last_accessed_at(mokuroku_db, sample_embedding):
    """lazy_sync の re-upsert で last_accessed_at が created_at に巻き戻らないこと。"""
    e = _make_entry("01AAAA0000000000000000000A")
    with transaction():
        insert_entry(e, sample_embedding)
    # ヒットでアクセス時刻を進める
    with transaction():
        touch_entry(e.id)
    before = get_entry_by_id(e.id)
    assert before is not None
    # 内容変更で upsert (差分検出経由)
    e2 = _make_entry("01AAAA0000000000000000000A", content="改変")
    with transaction():
        upsert_entry(e2, sample_embedding)
    after = get_entry_by_id(e.id)
    assert after is not None
    assert after.content == "改変"
    # last_accessed_at は touch_entry で進めた時刻のまま (created_at に巻き戻らない)
    assert after.last_accessed_at == before.last_accessed_at
