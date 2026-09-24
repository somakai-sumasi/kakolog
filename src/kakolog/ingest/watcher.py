"""fs watch デーモン (docs/pull-ingest-design.md 1章・2章・6章)。

- watchdog Observer は独自スレッド (FSEvents)。検知パスを Queue に積む
- consumer スレッドは1本 (SQLite writer 単一化 + embedding CPU 独占回避)
- 処理待ちは dirty フラグ方式 (処理中に届いた再通知を捨てない)
- 起動時キャッチアップは watcher 開始の後に走らせる (取りこぼし対策)
- FSEvents の通知欠落に備え、1時間ごとに (mtime, size) 比較の再走査を行う
"""

import logging
import os
import queue
import sqlite3
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from .. import events_repository as ev_repo
from ..db import transaction
from .service import ingest_transcript

logger = logging.getLogger(__name__)

PROJECTS_DIR = Path.home() / ".claude" / "projects"
RESCAN_INTERVAL_SEC = 3600
QUEUE_IDLE_TIMEOUT_SEC = 5.0

_SENTINEL = None


class _JsonlHandler(FileSystemEventHandler):
    def __init__(self, manager: "IngestManager"):
        self._manager = manager

    def _maybe_notify(self, path: str) -> None:
        if path.endswith(".jsonl"):
            self._manager.notify(path)

    def on_created(self, event):
        if not event.is_directory:
            self._maybe_notify(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._maybe_notify(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._maybe_notify(event.dest_path)


class IngestManager:
    """watcher / consumer / 定期再走査の3スレッドを束ねる。"""

    def __init__(self, projects_dir: Path = PROJECTS_DIR):
        self._projects_dir = projects_dir
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._dirty: set[str] = set()
        self._stop_event = threading.Event()
        self._observer: Observer | None = None
        self._consumer: threading.Thread | None = None
        self._rescan: threading.Thread | None = None

    # --- イベント受付 (watcher スレッドから呼ばれる) ---

    def notify(self, path: str) -> None:
        with self._lock:
            if path in self._pending:
                self._dirty.add(path)
                return
            self._pending.add(path)
        self._queue.put(path)

    # --- ライフサイクル ---

    def start(self) -> None:
        # watcher を初期走査より先に開始する。逆順だと
        # 「走査後〜watcher 登録前」の追記が次回再起動まで未取込になる
        self._projects_dir.mkdir(parents=True, exist_ok=True)
        self._observer = Observer()
        self._observer.schedule(
            _JsonlHandler(self), str(self._projects_dir), recursive=True
        )
        self._observer.start()

        self._consumer = threading.Thread(
            target=self._consume_loop, name="kakolog-ingest", daemon=True
        )
        self._consumer.start()

        self._rescan = threading.Thread(
            target=self._rescan_loop, name="kakolog-rescan", daemon=True
        )
        self._rescan.start()
        logger.info("ingest watcher started: %s", self._projects_dir)

    def stop(self) -> None:
        self._stop_event.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=10)
        self._queue.put(_SENTINEL)
        if self._consumer is not None:
            self._consumer.join(timeout=30)
        if self._rescan is not None:
            self._rescan.join(timeout=10)
        logger.info("ingest watcher stopped")

    # --- consumer ---

    def _consume_loop(self) -> None:
        while True:
            try:
                path = self._queue.get(timeout=QUEUE_IDLE_TIMEOUT_SEC)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue
            if path is _SENTINEL:
                return
            self._ingest_with_dirty_retry(path)

    def _ingest_with_dirty_retry(self, path: str) -> None:
        while True:
            with self._lock:
                self._dirty.discard(path)
            try:
                ingest_transcript(path)
            except sqlite3.OperationalError:
                # writer lock 競合 (busy_timeout 超過)。取込は冪等なので
                # 短時間の再試行を1回だけ入れる。それでも失敗したら
                # 次の modify イベントか1時間ごとの再走査に任せる
                logger.warning("ingest busy, retrying once: %s", path)
                time.sleep(1.0)
                try:
                    ingest_transcript(path)
                except Exception:
                    logger.exception("ingest retry failed: %s", path)
            except Exception:
                logger.exception("ingest failed: %s", path)
            with self._lock:
                if path in self._dirty:
                    continue  # 処理中に再通知が届いた。もう1周する
                self._pending.discard(path)
                return

    # --- 定期再走査 (初回キャッチアップ兼用) ---

    def _rescan_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.scan_once()
            except Exception:
                logger.exception("rescan failed")
            if self._stop_event.wait(RESCAN_INTERVAL_SEC):
                return

    def scan_once(self) -> int:
        """全 transcript を走査し、(mtime, size) が変わったものを enqueue する。
        戻り値は enqueue 件数。"""
        cursors = {c.session_id: c for c in ev_repo.list_cursors()}
        seen_sessions: set[str] = set()
        enqueued = 0
        for path in self._projects_dir.glob("**/*.jsonl"):
            session_id = path.stem
            seen_sessions.add(session_id)
            try:
                st = os.stat(path)
            except OSError:
                continue
            cursor = cursors.get(session_id)
            if cursor is None or (
                cursor.file_mtime != st.st_mtime or cursor.file_size != st.st_size
            ):
                self.notify(str(path))
                enqueued += 1

        # transcript が消えた cursor 行は掃除する (events / memories は削除しない)
        for session_id, cursor in cursors.items():
            if session_id in seen_sessions:
                continue
            if not os.path.exists(cursor.transcript_path):
                with transaction():
                    ev_repo.delete_cursor(session_id)
        return enqueued
