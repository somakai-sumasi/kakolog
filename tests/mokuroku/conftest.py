"""mokuroku層のテスト共通フィクスチャ。"""

import sqlite3
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import sqlite_vec

from kakolog.mokuroku.db import EMBEDDING_DIM, _current_conn, _init_db


@pytest.fixture()
def mokuroku_db():
    """in-memory SQLite + sqlite-vec 拡張付き接続をmokuroku用 _current_conn にセット。"""
    conn = sqlite3.connect(":memory:", detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    _init_db(conn)
    token = _current_conn.set(conn)
    yield conn
    _current_conn.reset(token)
    conn.close()


@pytest.fixture()
def sample_embedding():
    vec = np.random.randn(EMBEDDING_DIM).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec.tolist()


@pytest.fixture()
def mock_embedder():
    """embedder.get_model() をモックして実モデルロードを回避。"""
    fake_model = MagicMock()
    fake_model.encode.return_value = np.random.randn(EMBEDDING_DIM).astype(np.float32)
    with patch("kakolog.embedder.get_model", return_value=fake_model):
        yield fake_model


@pytest.fixture()
def mokuroku_root(tmp_path, monkeypatch):
    """ROOT_DIR を一時ディレクトリに差し替える。"""
    root = tmp_path / "mokuroku"
    root.mkdir()
    monkeypatch.setattr("kakolog.mokuroku.config.ROOT_DIR", root)
    monkeypatch.setattr("kakolog.mokuroku.file_io.ROOT_DIR", root)
    return root
