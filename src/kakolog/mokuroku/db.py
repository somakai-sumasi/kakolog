"""mokuroku.db の接続管理とスキーマ初期化。"""

import re
import sqlite3
from contextvars import ContextVar
from pathlib import Path

import sqlite_vec

from ..db import _parse_timestamp  # noqa: F401  (TIMESTAMPコンバータ登録の副作用が必要)
from .config import DB_PATH

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

EMBEDDING_DIM = 256

_current_conn: ContextVar[sqlite3.Connection] = ContextVar("_mokuroku_current_conn")


def _open_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    _init_db(conn)
    return conn


def get_conn() -> sqlite3.Connection:
    try:
        return _current_conn.get()
    except LookupError:
        conn = _open_conn()
        _current_conn.set(conn)
        return conn


_tx_depth: ContextVar[int] = ContextVar("_mokuroku_tx_depth", default=0)


class transaction:
    """mokuroku.db 用の書き込みトランザクション。ネスト対応。

    `with transaction() as conn:` で接続を取り出せる。最外側のみcommit/rollback。
    部分ロールバック非対応 (SAVEPOINTは使わない)。内側で例外が発生した場合は
    最外側まで伝播してから全体rollback。
    """

    def __init__(self) -> None:
        self.conn: sqlite3.Connection | None = None
        self._is_outermost = False

    def __enter__(self) -> sqlite3.Connection:
        depth = _tx_depth.get()
        self._is_outermost = depth == 0
        _tx_depth.set(depth + 1)
        self.conn = get_conn()
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        _tx_depth.set(_tx_depth.get() - 1)
        if self._is_outermost and self.conn:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        return False


def _init_db(conn: sqlite3.Connection) -> None:
    """スキーマ作成は冪等。失敗は呼び出し側に伝播する。"""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS mokuroku(
            row_id INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            type TEXT NOT NULL,
            topic TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL DEFAULT '',
            source_excerpt TEXT NOT NULL,
            source_session_id TEXT,
            file_path TEXT NOT NULL,
            file_mtime REAL NOT NULL,
            conflicts_with TEXT NOT NULL DEFAULT '[]',
            created_at TIMESTAMP NOT NULL,
            last_accessed_at TIMESTAMP NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_mokuroku_topic ON mokuroku(topic);
        CREATE INDEX IF NOT EXISTS idx_mokuroku_type ON mokuroku(type);
        CREATE INDEX IF NOT EXISTS idx_mokuroku_file_path ON mokuroku(file_path);
    """)
    _add_column_if_missing(conn, "mokuroku", "content_hash", "TEXT NOT NULL DEFAULT ''")
    _ensure_vec_table(conn)
    conn.commit()


def _add_column_if_missing(
    conn: sqlite3.Connection, table: str, column: str, ddl: str
) -> None:
    """既存DB向けの軽量マイグレーション。条件付きで ALTER TABLE する。

    呼び出し側 (本モジュール内のみ想定) は識別子の安全性を保証する責任があるが、
    将来の誤用を防ぐため簡易バリデーションを行う。
    """
    if not _SQL_IDENT_RE.match(table) or not _SQL_IDENT_RE.match(column):
        raise ValueError(f"invalid SQL identifier: table={table!r} column={column!r}")
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    if any(r["name"] == column for r in rows):
        return
    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _ensure_vec_table(conn: sqlite3.Connection) -> None:
    """vec0 仮想テーブルは CREATE IF NOT EXISTS が使えないので存在確認する。

    sqlite-vec 自体の読込失敗 (other OperationalError) は伝播させる。
    """
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'vec_mokuroku'"
    ).fetchone()
    if exists:
        return
    conn.execute(f"""
        CREATE VIRTUAL TABLE vec_mokuroku USING vec0(
            row_id integer primary key,
            embedding float[{EMBEDDING_DIM}]
        )
    """)
