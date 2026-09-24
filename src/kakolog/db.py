import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import sqlite_vec

DEFAULT_DB_PATH = Path.home() / ".kakolog" / "memory.db"
EMBEDDING_DIM = 256
PARSER_VERSION = 1
BUSY_TIMEOUT_MS = 5000


def _parse_timestamp(val: bytes) -> datetime:
    """TIMESTAMP型カラムのカスタムコンバータ。"Z"付きISO8601にも対応。"""
    s = val.decode()
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


sqlite3.register_converter("TIMESTAMP", _parse_timestamp)


class _Local(threading.local):
    """スレッドローカルなDB接続とトランザクション深度。

    contextvarsではなくthread-localで管理する。asyncio.to_threadは
    contextvarsをworkerにコピーするため、親コンテキストで作られた接続が
    スレッドを跨いで共有されcheck_same_threadエラーになり得る。
    """

    conn: sqlite3.Connection | None = None
    tx_depth: int = 0


_local = _Local()

# スキーマ初期化はプロセス内で1回だけ実行する
# (複数スレッドの初回接続が同時にDDL+commitを走らせるロック競合を避ける)
_schema_lock = threading.Lock()
_schema_ready: set[str] = set()


def _open_conn(db_path: Path | None = None) -> sqlite3.Connection:
    """DB接続を作成し、拡張ロード+PRAGMA設定を行う。

    db_path 未指定時は呼び出し時点の DEFAULT_DB_PATH を使う (遅延束縛。
    テストやスクリプトが import 後に DEFAULT_DB_PATH を差し替えられるように)。"""
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        detect_types=sqlite3.PARSE_DECLTYPES,
        isolation_level=None,  # autocommit。書き込みはtransaction()のBEGIN IMMEDIATEで明示管理
    )
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    key = str(db_path)
    with _schema_lock:
        if key not in _schema_ready:
            _init_db(conn)
            _schema_ready.add(key)
    return conn


def get_conn() -> sqlite3.Connection:
    """現在のスレッドのDB接続を取得する。未接続なら自動で作成する。"""
    if _local.conn is None:
        _local.conn = _open_conn()
    return _local.conn


class transaction:
    """書き込みトランザクション用のContext Manager。

    最外側でBEGIN IMMEDIATEを発行し、writerロックを早期取得する。
    ネスト対応: 最外側のみcommit/rollbackを実行する。
    部分ロールバック非対応（SAVEPOINTは使わない）。
    内側で例外が発生した場合は最外側まで伝播してから全体rollback。
    embedding計算などの重い処理はトランザクションの外で行うこと。"""

    def __init__(self):
        self.conn: sqlite3.Connection | None = None
        self._is_outermost = False

    def __enter__(self) -> None:
        # depth の加算は失敗し得る処理 (接続取得・BEGIN) の後に行う。
        # __enter__ 内の例外では __exit__ が呼ばれないため、先に加算すると
        # depth がリークして以後の transaction が BEGIN/commit されなくなる
        self._is_outermost = _local.tx_depth == 0
        self.conn = get_conn()
        if self._is_outermost:
            self.conn.execute("BEGIN IMMEDIATE")
        _local.tx_depth += 1

    def __exit__(self, exc_type, exc_val, exc_tb):
        _local.tx_depth -= 1
        if self._is_outermost and self.conn:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        return False


def _migrate_existing(conn: sqlite3.Connection) -> None:
    """既存DBへのカラム追加 (migrations/0002_pull_ingest.sql と同内容)。
    新規DBはCREATE TABLE側に含まれるので何もしない。"""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
    if cols and "source_user_uuid" not in cols:
        conn.execute("ALTER TABLE memories ADD COLUMN source_user_uuid TEXT")


def _init_db(conn: sqlite3.Connection) -> None:
    _migrate_existing(conn)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS memories(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_turn TEXT NOT NULL,
            agent_turn TEXT NOT NULL,
            content TEXT NOT NULL,
            project_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            access_count INTEGER DEFAULT 0,
            source_user_uuid TEXT
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_source_user_uuid
            ON memories(source_user_uuid);

        CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories USING fts5(
            content,
            content=memories,
            content_rowid=id,
            tokenize='trigram'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO fts_memories(rowid, content)
            VALUES (new.id, new.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO fts_memories(fts_memories, rowid, content)
            VALUES ('delete', old.id, old.content);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO fts_memories(fts_memories, rowid, content)
            VALUES ('delete', old.id, old.content);
            INSERT INTO fts_memories(rowid, content)
            VALUES (new.id, new.content);
        END;

        CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            source_uuid TEXT NOT NULL,
            block_index INTEGER NOT NULL,
            parent_uuid TEXT,
            type TEXT NOT NULL,
            role TEXT,
            is_sidechain INTEGER NOT NULL DEFAULT 0,
            timestamp TIMESTAMP NOT NULL,
            text TEXT NOT NULL,
            tool_name TEXT,
            tool_use_id TEXT,
            file_path TEXT,
            command TEXT,
            payload_json TEXT,
            parser_version INTEGER NOT NULL,
            UNIQUE(source_uuid, type, block_index)
        );

        CREATE INDEX IF NOT EXISTS idx_events_session_ts
            ON events(session_id, timestamp);
        CREATE INDEX IF NOT EXISTS idx_events_file_path
            ON events(file_path) WHERE file_path IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_events_tool_use_id
            ON events(tool_use_id) WHERE tool_use_id IS NOT NULL;

        CREATE VIRTUAL TABLE IF NOT EXISTS fts_events USING fts5(
            text,
            content=events,
            content_rowid=id,
            tokenize='trigram'
        );

        CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
            INSERT INTO fts_events(rowid, text)
            VALUES (new.id, new.text);
        END;

        CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
            INSERT INTO fts_events(fts_events, rowid, text)
            VALUES ('delete', old.id, old.text);
        END;

        CREATE TRIGGER IF NOT EXISTS events_au AFTER UPDATE ON events BEGIN
            INSERT INTO fts_events(fts_events, rowid, text)
            VALUES ('delete', old.id, old.text);
            INSERT INTO fts_events(rowid, text)
            VALUES (new.id, new.text);
        END;

        CREATE TABLE IF NOT EXISTS session_meta(
            session_id TEXT PRIMARY KEY,
            ai_title TEXT,
            cwd TEXT,
            entrypoint TEXT,
            first_timestamp TIMESTAMP,
            last_indexed_at TIMESTAMP NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ingest_cursor(
            session_id TEXT PRIMARY KEY,
            transcript_path TEXT NOT NULL,
            last_message_uuid TEXT NOT NULL,
            last_indexed_at TIMESTAMP NOT NULL,
            file_mtime REAL NOT NULL,
            file_size INTEGER NOT NULL,
            memories_boundary_uuid TEXT,
            skip_ingest INTEGER NOT NULL DEFAULT 0,
            mokuroku_extracted_event_id INTEGER,
            mokuroku_last_attempt_at TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS ingest_failures(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transcript_path TEXT NOT NULL,
            byte_offset INTEGER NOT NULL,
            line_hash TEXT NOT NULL,
            raw_line TEXT NOT NULL,
            error TEXT NOT NULL,
            retried INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(transcript_path, byte_offset, line_hash)
        );
    """)

    # vec0テーブルはCREATE IF NOT EXISTSが使えないのでtry
    try:
        conn.execute(f"""
            CREATE VIRTUAL TABLE vec_memories USING vec0(
                memory_id integer primary key,
                embedding float[{EMBEDDING_DIM}]
            )
        """)
    except sqlite3.OperationalError:
        pass  # already exists

    conn.commit()
