import numpy as np

from kakolog.db import EMBEDDING_DIM


class TestTouchMemories:
    def test_increments_access_count(self, db_conn):
        """access_countがインクリメントされlast_accessed_atが更新される。"""
        from kakolog.db import transaction
        from kakolog.repository import (
            MemoryToSave,
            find_memory_by_content,
            insert_memory,
        )
        from kakolog.service import touch_memories

        with transaction():
            insert_memory(
                MemoryToSave(
                    session_id="s1",
                    user_turn="U",
                    agent_turn="A",
                    content="U: U\nA: A",
                    embedding=np.zeros(EMBEDDING_DIM).tolist(),
                )
            )

        memory = find_memory_by_content("U: U\nA: A")
        assert memory.access_count == 0
        old_accessed = memory.last_accessed_at

        with transaction():
            touch_memories([memory])

        updated = find_memory_by_content("U: U\nA: A")
        assert updated.access_count == 1
        assert updated.last_accessed_at.replace(tzinfo=None) > old_accessed.replace(
            tzinfo=None
        )

    def test_touch_multiple(self, db_conn):
        """複数メモリを一括更新できる。"""
        from kakolog.db import transaction
        from kakolog.repository import (
            MemoryToSave,
            fetch_memories_by_ids,
            insert_memory,
        )
        from kakolog.service import touch_memories

        with transaction():
            id1 = insert_memory(
                MemoryToSave(
                    session_id="s1",
                    user_turn="U1",
                    agent_turn="A1",
                    content="U: U1\nA: A1",
                    embedding=np.zeros(EMBEDDING_DIM).tolist(),
                )
            )
            id2 = insert_memory(
                MemoryToSave(
                    session_id="s1",
                    user_turn="U2",
                    agent_turn="A2",
                    content="U: U2\nA: A2",
                    embedding=np.ones(EMBEDDING_DIM).tolist(),
                )
            )

        memories = fetch_memories_by_ids([id1, id2])
        with transaction():
            touch_memories(memories)

        updated = fetch_memories_by_ids([id1, id2])
        for m in updated:
            assert m.access_count == 1


class TestFindSimilar:
    def test_returns_similar_memory(self, db_conn):
        """類似度が閾値以上のメモリを返す。"""
        from kakolog.db import transaction
        from kakolog.repository import MemoryToSave, insert_memory
        from kakolog.service.similarity import _find_similar

        vec = np.random.randn(EMBEDDING_DIM).astype(np.float32)
        vec /= np.linalg.norm(vec)
        embedding = vec.tolist()

        with transaction():
            insert_memory(
                MemoryToSave(
                    session_id="s1",
                    user_turn="U",
                    agent_turn="A",
                    content="U: U\nA: A",
                    embedding=embedding,
                    project_path="/proj",
                )
            )

        result = _find_similar(embedding, "/proj")
        assert result is not None
        assert result.content == "U: U\nA: A"

    def test_returns_none_for_different_project(self, db_conn):
        """異なるproject_pathのメモリは返さない。"""
        from kakolog.db import transaction
        from kakolog.repository import MemoryToSave, insert_memory
        from kakolog.service.similarity import _find_similar

        vec = np.random.randn(EMBEDDING_DIM).astype(np.float32)
        vec /= np.linalg.norm(vec)
        embedding = vec.tolist()

        with transaction():
            insert_memory(
                MemoryToSave(
                    session_id="s1",
                    user_turn="U",
                    agent_turn="A",
                    content="U: U\nA: A",
                    embedding=embedding,
                    project_path="/proj-a",
                )
            )

        result = _find_similar(embedding, "/proj-b")
        assert result is None

    def test_returns_none_for_low_similarity(self, db_conn):
        """類似度が閾値未満ならNoneを返す。"""
        from kakolog.db import transaction
        from kakolog.repository import MemoryToSave, insert_memory
        from kakolog.service.similarity import _find_similar

        vec1 = np.random.randn(EMBEDDING_DIM).astype(np.float32)
        vec1 /= np.linalg.norm(vec1)
        vec2 = -vec1  # 正反対のベクトル（類似度 -1.0）

        with transaction():
            insert_memory(
                MemoryToSave(
                    session_id="s1",
                    user_turn="U",
                    agent_turn="A",
                    content="U: U\nA: A",
                    embedding=vec1.tolist(),
                    project_path="/proj",
                )
            )

        result = _find_similar(vec2.tolist(), "/proj")
        assert result is None
