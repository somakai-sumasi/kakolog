import sqlite3
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import sqlite_vec

from kakolog.db import EMBEDDING_DIM, _init_db, _local


@pytest.fixture()
def db_conn():
    """in-memory SQLite + sqlite-vec 拡張付き接続。
    thread-local (_local.conn) にセットするのでrepository関数がそのまま動く。"""
    conn = sqlite3.connect(
        ":memory:", detect_types=sqlite3.PARSE_DECLTYPES, isolation_level=None
    )
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    _init_db(conn)
    _local.conn = conn
    _local.tx_depth = 0
    yield conn
    _local.conn = None
    _local.tx_depth = 0
    conn.close()


@pytest.fixture()
def sample_embedding():
    """テスト用256次元ベクトル (正規化済み)"""
    vec = np.random.randn(EMBEDDING_DIM).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec.tolist()


@pytest.fixture()
def mock_embedder():
    """embedder.get_model() をモックして実モデルのロードを回避"""
    fake_model = MagicMock()
    fake_model.encode.return_value = np.random.randn(EMBEDDING_DIM).astype(np.float32)
    with patch("kakolog.embedder.get_model", return_value=fake_model):
        yield fake_model


@pytest.fixture()
def tmp_config(tmp_path):
    """config.py の CONFIG_PATH を一時ディレクトリに差し替え"""
    from kakolog.config import _get_exclude_paths_cached

    config_path = tmp_path / "config.json"
    with patch("kakolog.config.CONFIG_PATH", config_path):
        _get_exclude_paths_cached.cache_clear()
        yield config_path
    _get_exclude_paths_cached.cache_clear()
