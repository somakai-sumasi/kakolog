"""pull型インジェスト (parser / service / mokuroku_bridge) のテスト。"""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest

from kakolog.db import EMBEDDING_DIM
from kakolog.ingest.parser import (
    COMPACT_SUMMARY_MARKER,
    parse_record,
)

TS = "2026-09-18T00:00:00Z"


def user_rec(uuid, text, parent=None, cwd="/proj", ts=TS, **kw):
    rec = {
        "type": "user",
        "uuid": uuid,
        "parentUuid": parent,
        "isSidechain": False,
        "cwd": cwd,
        "entrypoint": "cli",
        "sessionId": "sess1",
        "timestamp": ts,
        "message": {"role": "user", "content": text},
    }
    rec.update(kw)
    return rec


def assistant_rec(uuid, blocks, parent, cwd="/proj", ts=TS, **kw):
    rec = {
        "type": "assistant",
        "uuid": uuid,
        "parentUuid": parent,
        "isSidechain": False,
        "cwd": cwd,
        "entrypoint": "cli",
        "sessionId": "sess1",
        "timestamp": ts,
        "message": {"role": "assistant", "content": blocks},
    }
    rec.update(kw)
    return rec


def text_block(text):
    return {"type": "text", "text": text}


def write_jsonl(path, records, tail=None):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if tail is not None:
            f.write(tail)  # 改行なし = 書き込み途中の行


def one_hot(index):
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec[index % EMBEDDING_DIM] = 1.0
    return vec.tolist()


@pytest.fixture()
def mock_embed():
    """テキストごとに決定的なone-hotベクトルを返す (異なるテキスト間の類似度は0)。"""

    def fake(texts):
        return [one_hot(hash(t)) for t in texts]

    with patch("kakolog.ingest.service.embed_documents", side_effect=fake) as m:
        yield m


class TestParser:
    def test_user_str_content(self):
        parsed = parse_record(user_rec("u1", "こんにちは"))
        assert parsed.kind == "events"
        assert parsed.uuid == "u1"
        assert len(parsed.events) == 1
        e = parsed.events[0]
        assert e.type == "user_message"
        assert e.text == "こんにちは"
        assert e.block_index == 0

    def test_assistant_blocks_stable_index(self):
        blocks = [
            {"type": "thinking", "thinking": "..."},
            text_block("回答"),
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "Bash",
                "input": {"command": "ls -la"},
            },
        ]
        parsed = parse_record(assistant_rec("a1", blocks, "u1"))
        # thinkingはスキップされるがblock_indexは元配列の出現順を維持
        assert [(e.type, e.block_index) for e in parsed.events] == [
            ("assistant_message", 1),
            ("tool_use", 2),
        ]
        tool = parsed.events[1]
        assert tool.text == "Bash: ls -la"
        assert tool.command == "ls -la"
        assert tool.tool_use_id == "toolu_1"

    def test_tool_result_in_user_record(self):
        rec = user_rec("u2", None, parent="a1")
        rec["message"]["content"] = [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": "total 8\ndrwxr-xr-x",
            }
        ]
        parsed = parse_record(rec)
        assert len(parsed.events) == 1
        e = parsed.events[0]
        assert e.type == "tool_result"
        assert "total 8" in e.text
        assert e.tool_use_id == "toolu_1"

    def test_compact_summary_marker(self):
        rec = user_rec("u3", "要約テキスト", isCompactSummary=True)
        parsed = parse_record(rec)
        assert parsed.events[0].payload_json == COMPACT_SUMMARY_MARKER

    def test_drop_types(self):
        for t in ("last-prompt", "mode", "cost-state", "queue-operation"):
            assert parse_record({"type": t}).kind == "drop"

    def test_ai_title(self):
        parsed = parse_record({"type": "ai-title", "aiTitle": "設計の相談"})
        assert parsed.kind == "ai_title"
        assert parsed.ai_title == "設計の相談"

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError):
            parse_record({"type": "brand-new-type"})

    def test_file_history_delta_stable_index(self):
        rec = {
            "type": "file-history-delta",
            "messageId": "a1",
            "trackingPath": "src/main.py",
            "backup": {"backupTime": "2026-09-18T00:00:00Z"},
            "timestamp": TS,
        }
        p1 = parse_record(rec)
        p2 = parse_record(rec)
        assert p1.events[0].block_index == p2.events[0].block_index
        assert p1.events[0].type == "file_edit"
        assert p1.events[0].file_path == "src/main.py"
        assert p1.uuid is None  # uuid無しレコード (cursor対象外)


class TestIngestTranscript:
    def _ingest(self, path):
        from kakolog.ingest.service import ingest_transcript

        return ingest_transcript(str(path))

    def _basic_records(self):
        return [
            user_rec("u1", "SQLiteでFTS5のtrigram tokenizerを使う方法を教えて"),
            assistant_rec(
                "a1",
                [text_block("CREATE VIRTUAL TABLEでtokenize='trigram'を指定します。")],
                "u1",
            ),
        ]

    def test_full_ingest_and_cursor(self, db_conn, tmp_path, tmp_config, mock_embed):
        from kakolog import events_repository as ev_repo

        path = tmp_path / "sess1.jsonl"
        write_jsonl(path, self._basic_records())
        result = self._ingest(path)

        assert result.events_inserted == 2
        assert result.memories_upserted == 1
        cursor = ev_repo.get_cursor("sess1")
        assert cursor.last_message_uuid == "a1"
        assert cursor.file_size > 0

        row = db_conn.execute(
            "SELECT source_user_uuid, content FROM memories"
        ).fetchone()
        assert row["source_user_uuid"] == "u1"
        assert "trigram" in row["content"]

        meta = db_conn.execute("SELECT cwd FROM session_meta").fetchone()
        assert meta["cwd"] == "/proj"

    def test_incremental_append_updates_memory(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        path = tmp_path / "sess1.jsonl"
        records = self._basic_records()
        write_jsonl(path, records)
        self._ingest(path)
        mem1 = db_conn.execute("SELECT id, content FROM memories").fetchone()

        # 続き発話をappend → 同一rowがUPDATEされる
        records.append(
            assistant_rec(
                "a2", [text_block("なおtrigramは3文字未満のクエリに弱いです。")], "a1"
            )
        )
        write_jsonl(path, records)
        result = self._ingest(path)

        assert result.events_inserted == 1
        rows = db_conn.execute("SELECT id, content FROM memories").fetchall()
        assert len(rows) == 1
        assert rows[0]["id"] == mem1["id"]
        assert "3文字未満" in rows[0]["content"]

    def test_reread_is_idempotent(self, db_conn, tmp_path, tmp_config, mock_embed):
        path = tmp_path / "sess1.jsonl"
        write_jsonl(path, self._basic_records())
        self._ingest(path)
        # cursor uuidが本文に見つからないケース → 全読みしつつ冪等キーでskip
        db_conn.execute(
            "UPDATE ingest_cursor SET last_message_uuid = 'gone', file_mtime = 0"
        )
        result = self._ingest(path)
        assert result.events_inserted == 0
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
        assert db_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1

    def test_incomplete_tail_halts(self, db_conn, tmp_path, tmp_config, mock_embed):
        path = tmp_path / "sess1.jsonl"
        write_jsonl(path, self._basic_records(), tail='{"type": "user", "uu')
        result = self._ingest(path)
        assert result.halted_incomplete
        assert result.events_inserted == 2  # 完成済みの行は取り込む
        # 行が完成したら次のingestで取り込まれる
        records = self._basic_records()
        records.append(
            user_rec("u2", "続きの質問です。バックアップはどうすれば?", parent="a1")
        )
        write_jsonl(path, records)
        result2 = self._ingest(path)
        assert not result2.halted_incomplete
        assert result2.events_inserted == 1

    def test_poison_line_quarantined(self, db_conn, tmp_path, tmp_config, mock_embed):
        path = tmp_path / "sess1.jsonl"
        records = self._basic_records()
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(records[0], ensure_ascii=False) + "\n")
            f.write("{broken json line}\n")
            f.write(json.dumps(records[1], ensure_ascii=False) + "\n")
        result = self._ingest(path)
        assert result.failures == 1
        assert result.events_inserted == 2  # poison以降も取り込む
        fail = db_conn.execute("SELECT raw_line, error FROM ingest_failures").fetchone()
        assert fail["raw_line"] == "{broken json line}"

    def test_unknown_type_quarantined_cursor_advances(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        from kakolog import events_repository as ev_repo

        path = tmp_path / "sess1.jsonl"
        records = self._basic_records()
        records.append({"type": "brand-new-type", "uuid": "x1", "timestamp": TS})
        write_jsonl(path, records)
        result = self._ingest(path)
        assert result.failures == 1
        assert ev_repo.get_cursor("sess1").last_message_uuid == "x1"

    def test_excluded_cwd_skips_all_layers(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        from kakolog import events_repository as ev_repo
        from kakolog.config import add_exclude_path

        add_exclude_path("/proj")
        path = tmp_path / "sess1.jsonl"
        write_jsonl(path, self._basic_records())
        result = self._ingest(path)

        assert result.events_inserted == 0
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        assert db_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
        # 除外中もcursorは追従させ、中身だけ捨てる
        assert ev_repo.get_cursor("sess1").last_message_uuid == "a1"

    def test_sdk_cli_skips(self, db_conn, tmp_path, tmp_config, mock_embed):
        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", "自動実行の質問", entrypoint="sdk-cli"),
            assistant_rec(
                "a1", [text_block("自動実行の回答です")], "u1", entrypoint="sdk-cli"
            ),
        ]
        write_jsonl(path, records)
        result = self._ingest(path)
        assert result.events_inserted == 0
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0

    def test_sidechain_events_only(self, db_conn, tmp_path, tmp_config, mock_embed):
        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", "サブエージェントへの指示プロンプトをここに書く"),
            assistant_rec(
                "a1", [text_block("サブエージェントとしての回答です。")], "u1"
            ),
        ]
        for r in records:
            r["isSidechain"] = True
        write_jsonl(path, records)
        result = self._ingest(path)
        # eventsにはis_sidechain=1で取込、memoriesは作らない
        assert result.events_inserted == 2
        rows = db_conn.execute("SELECT is_sidechain FROM events").fetchall()
        assert all(r[0] == 1 for r in rows)
        assert db_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0

    def test_legacy_boundary_cutover(self, db_conn, tmp_path, tmp_config, mock_embed):
        from kakolog import events_repository as ev_repo

        # 旧方式で保存済みのmemoriesがあるsession
        db_conn.execute(
            "INSERT INTO memories(session_id, user_turn, agent_turn, content)"
            " VALUES ('sess1', 'u', 'a', 'legacy content')"
        )
        path = tmp_path / "sess1.jsonl"
        write_jsonl(path, self._basic_records())
        result = self._ingest(path)

        # eventsは全量バックフィル、memoriesは境界以前をスキップ
        assert result.events_inserted == 2
        assert result.memories_upserted == 0
        cursor = ev_repo.get_cursor("sess1")
        assert cursor.memories_boundary_uuid == "a1"
        assert db_conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1

        # resumeで境界以降に追記されたペアは通常取込
        records = self._basic_records()
        records += [
            user_rec("u2", "resumeで追加の質問。WALモードの利点を教えて", parent="a1"),
            assistant_rec(
                "a2",
                [text_block("WALはreaderとwriterが並行できるのが利点です。")],
                "u2",
            ),
        ]
        write_jsonl(path, records)
        result2 = self._ingest(path)
        assert result2.memories_upserted == 1
        row = db_conn.execute(
            "SELECT content FROM memories WHERE source_user_uuid = 'u2'"
        ).fetchone()
        assert "WAL" in row["content"]

    def test_delete_session_tombstone(self, db_conn, tmp_path, tmp_config, mock_embed):
        from kakolog.service.delete import delete_session, restore_session

        path = tmp_path / "sess1.jsonl"
        write_jsonl(path, self._basic_records())
        self._ingest(path)

        report = delete_session("sess1")
        assert report["events_deleted"] == 2
        assert report["memories_deleted"] == 1
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0

        # tombstone中はcatch-upで再取込されない (中身破棄・cursor追従)
        db_conn.execute(
            "UPDATE ingest_cursor SET last_message_uuid = '', file_mtime = 0"
        )
        self._ingest(path)
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0

        # restoreでcursorリセット → 全読みで復元
        restore_session("sess1")
        result = self._ingest(path)
        assert result.events_inserted == 2


class TestMokurokuBridge:
    def _cursor(self, **kw):
        from kakolog.events_repository import IngestCursor

        base = dict(
            session_id="sess1",
            transcript_path="/tmp/sess1.jsonl",
            last_message_uuid="a1",
            last_indexed_at=datetime.now(timezone.utc),
            file_mtime=(datetime.now(timezone.utc) - timedelta(hours=2)).timestamp(),
            file_size=100,
            memories_boundary_uuid=None,
            skip_ingest=0,
            mokuroku_extracted_event_id=None,
            mokuroku_last_attempt_at=None,
        )
        base.update(kw)
        return IngestCursor(**base)

    def test_due_when_idle_with_pair(self, db_conn, tmp_path, tmp_config, mock_embed):
        from kakolog.ingest.mokuroku_bridge import is_extraction_due
        from kakolog.ingest.service import ingest_transcript

        path = tmp_path / "sess1.jsonl"
        write_jsonl(
            path,
            [
                user_rec("u1", "アイドル検知の条件を教えて"),
                assistant_rec(
                    "a1", [text_block("最終追記から60分経過が条件です。")], "u1"
                ),
            ],
        )
        ingest_transcript(str(path))
        assert is_extraction_due(self._cursor())

    def test_not_due_when_recent(self, db_conn):
        from kakolog.ingest.mokuroku_bridge import is_extraction_due

        cursor = self._cursor(file_mtime=datetime.now(timezone.utc).timestamp())
        assert not is_extraction_due(cursor)

    def test_not_due_when_tombstoned(self, db_conn):
        from kakolog.ingest.mokuroku_bridge import is_extraction_due

        assert not is_extraction_due(self._cursor(skip_ingest=1))

    def test_not_due_within_retry_backoff(self, db_conn):
        from kakolog.ingest.mokuroku_bridge import is_extraction_due

        cursor = self._cursor(
            mokuroku_last_attempt_at=datetime.now(timezone.utc) - timedelta(hours=1)
        )
        assert not is_extraction_due(cursor)


class TestRootUserFallback:
    def test_chain_broken_by_thinking_only_assistant(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """thinkingのみのassistantレコードはevents行を生まず遡及が途切れる。
        追記順フォールバックで起点userを解決できること。"""
        from kakolog.ingest.service import ingest_transcript

        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", "遡及フォールバックの確認をしたい。動作を説明して"),
            assistant_rec("a0", [{"type": "thinking", "thinking": "…"}], "u1"),
            assistant_rec(
                "a1",
                [
                    text_block(
                        "thinkingのみのレコードを跨いでも起点userに辿り着きます。"
                    )
                ],
                "a0",
            ),
        ]
        write_jsonl(path, records)
        result = ingest_transcript(str(path))
        assert result.memories_upserted == 1
        row = db_conn.execute("SELECT source_user_uuid FROM memories").fetchone()
        assert row["source_user_uuid"] == "u1"


class TestWatcherScan:
    def test_scan_once_enqueues_and_ingests(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """FSEventsに依存しない定期再走査パス: (mtime, size) 比較 → enqueue → 取込。"""
        from kakolog.ingest.watcher import IngestManager

        projects = tmp_path / "projects"
        projects.mkdir()
        path = projects / "sess1.jsonl"
        write_jsonl(
            path,
            [
                user_rec("u1", "watcherの再走査パスをテストする質問です"),
                assistant_rec(
                    "a1", [text_block("scan_onceが差分を検知してenqueueします。")], "u1"
                ),
            ],
        )
        manager = IngestManager(projects_dir=projects)
        assert manager.scan_once() == 1

        # consumerスレッドは起動せず、queueから手動で1件処理する
        queued = manager._queue.get_nowait()
        manager._ingest_with_dirty_retry(queued)
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2

        # 変更が無ければ再走査してもenqueueされない
        assert manager.scan_once() == 0


class TestBoundarySelection:
    def test_legacy_boundary_skips_non_event_tail(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """transcript末尾がevents行を生まないレコード (テキスト無しattachment) でも、
        境界はevents行を生む最後のuuidになり、再起動後もmemories取込が再開できる。"""
        from kakolog import events_repository as ev_repo
        from kakolog.ingest.service import ingest_transcript

        db_conn.execute(
            "INSERT INTO memories(session_id, user_turn, agent_turn, content)"
            " VALUES ('sess1', 'u', 'a', 'legacy content')"
        )
        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", "境界選定の確認をするための質問です"),
            assistant_rec(
                "a1", [text_block("これは境界レコードになる回答です。")], "u1"
            ),
            {
                "type": "attachment",
                "uuid": "att1",
                "parentUuid": "a1",
                "isSidechain": False,
                "timestamp": TS,
                "cwd": "/proj",
                "entrypoint": "cli",
                "sessionId": "sess1",
                "attachment": {"type": "environment", "snapshot": {}},
            },
        ]
        write_jsonl(path, records)
        ingest_transcript(str(path))
        cursor = ev_repo.get_cursor("sess1")
        assert cursor.memories_boundary_uuid == "a1"  # att1ではない
        assert cursor.last_message_uuid == "att1"

        # 別プロセス起動を模して追記分を取込 → memories再開
        records += [
            user_rec("u2", "追記の質問。境界通過後の取込を確認したい", parent="att1"),
            assistant_rec(
                "a2", [text_block("境界通過後なのでmemoriesに保存されます。")], "u2"
            ),
        ]
        write_jsonl(path, records)
        result = ingest_transcript(str(path))
        assert result.memories_upserted == 1


class TestReviewFixes:
    """Codex / Fable レビュー指摘の回帰テスト。"""

    def test_tx_depth_not_leaked_on_begin_failure(self, db_conn):
        import sqlite3

        from kakolog import db

        class FailingBeginConn:
            def execute(self, sql, *args):
                if sql == "BEGIN IMMEDIATE":
                    raise sqlite3.OperationalError("database is locked")
                return db_conn.execute(sql, *args)

        with patch.object(db, "get_conn", return_value=FailingBeginConn()):
            with pytest.raises(sqlite3.OperationalError):
                with db.transaction():
                    pass
        assert db._local.tx_depth == 0
        # 以後の transaction が正常に BEGIN/commit されること
        with db.transaction():
            db_conn.execute(
                "INSERT INTO session_meta(session_id, last_indexed_at)"
                " VALUES ('recover', '2026-01-01T00:00:00+00:00')"
            )
        assert (
            db_conn.execute(
                "SELECT COUNT(*) FROM session_meta WHERE session_id='recover'"
            ).fetchone()[0]
            == 1
        )

    def test_exact_match_other_session_not_bound(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """本文完全一致のlegacy行が別sessionのものならuuidを紐付けず、
        続き発話のUPDATEが他sessionの記憶を上書きしない。"""
        from kakolog.ingest.service import ingest_transcript

        user = "SQLiteでFTS5のtrigram tokenizerを使う方法を教えて"
        agent = "CREATE VIRTUAL TABLEでtokenize='trigram'を指定します。"
        legacy_content = f"U: {user}\nA: {agent}"
        db_conn.execute(
            "INSERT INTO memories(session_id, user_turn, agent_turn, content, project_path)"
            " VALUES ('other-sess', ?, ?, ?, '/proj')",
            [user, agent, legacy_content],
        )

        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", user),
            assistant_rec("a1", [text_block(agent)], "u1"),
        ]
        write_jsonl(path, records)
        ingest_transcript(str(path))

        # 完全一致safety netでinsertはスキップ、ただしuuidは紐付けない
        rows = db_conn.execute(
            "SELECT session_id, source_user_uuid FROM memories"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["source_user_uuid"] is None

        # 続き発話 → 他sessionの行はUPDATEされず、新規行がinsertされる
        records.append(
            assistant_rec(
                "a2", [text_block("補足: trigramは部分一致に強いです。")], "a1"
            )
        )
        write_jsonl(path, records)
        ingest_transcript(str(path))
        legacy = db_conn.execute(
            "SELECT content FROM memories WHERE session_id = 'other-sess'"
        ).fetchone()
        assert legacy["content"] == legacy_content
        assert (
            db_conn.execute(
                "SELECT COUNT(*) FROM memories WHERE session_id = 'sess1'"
            ).fetchone()[0]
            == 1
        )

    def test_cwd_change_to_excluded_midsession(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """セッション途中で除外プロジェクトへcdした場合、以降のレコードは除外される。"""
        from kakolog.config import add_exclude_path
        from kakolog.ingest.service import ingest_transcript

        add_exclude_path("/secret")
        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", "通常プロジェクトでの質問です。取り込まれるはず"),
            assistant_rec("a1", [text_block("こちらは取り込まれる回答です。")], "u1"),
            user_rec(
                "u2",
                "秘密プロジェクトでの質問。除外されるはず",
                parent="a1",
                cwd="/secret",
            ),
            assistant_rec(
                "a2", [text_block("除外される回答です。")], "u2", cwd="/secret"
            ),
        ]
        write_jsonl(path, records)
        ingest_transcript(str(path))

        uuids = {
            r[0] for r in db_conn.execute("SELECT source_uuid FROM events").fetchall()
        }
        assert uuids == {"u1", "a1"}
        # 除外中もcursorは追従する
        from kakolog import events_repository as ev_repo

        assert ev_repo.get_cursor("sess1").last_message_uuid == "a2"

    def test_ai_title_not_persisted_for_sdk_cli(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """ai-titleが先行してもsdk-cli判明後にsession_metaが残らない。"""
        from kakolog.ingest.service import ingest_transcript

        path = tmp_path / "sess1.jsonl"
        records = [
            {"type": "ai-title", "aiTitle": "自動実行セッション"},
            user_rec("u1", "自動実行の質問", entrypoint="sdk-cli"),
            assistant_rec(
                "a1", [text_block("自動実行の回答です")], "u1", entrypoint="sdk-cli"
            ),
        ]
        write_jsonl(path, records)
        ingest_transcript(str(path))
        assert db_conn.execute("SELECT COUNT(*) FROM session_meta").fetchone()[0] == 0
        assert db_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0

    def test_mokuroku_boundary_stops_before_unpaired_user(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """境界は「レンダリングに含めた最後のid」まで。末尾の未完結userは通過しない。
        成功時はattemptを記録しない (バックオフは失敗時限定)。"""
        from unittest.mock import MagicMock

        from kakolog import events_repository as ev_repo
        from kakolog.ingest import mokuroku_bridge
        from kakolog.ingest.service import ingest_transcript

        path = tmp_path / "sess1.jsonl"
        records = [
            user_rec("u1", "mokuroku境界テストのための質問です"),
            assistant_rec("a1", [text_block("境界に含まれる回答です。")], "u1"),
            user_rec("u2", "まだassistantが応答していない質問", parent="a1"),
        ]
        write_jsonl(path, records)
        ingest_transcript(str(path))

        a1_id = db_conn.execute(
            "SELECT id FROM events WHERE source_uuid = 'a1'"
        ).fetchone()[0]
        u2_id = db_conn.execute(
            "SELECT id FROM events WHERE source_uuid = 'u2'"
        ).fetchone()[0]

        report = MagicMock(error=None, saved=1)
        with (
            patch.object(mokuroku_bridge, "is_extraction_due", return_value=True),
            patch(
                "kakolog.mokuroku.service.extract.extract_and_save_from_text",
                return_value=report,
            ) as m,
        ):
            assert mokuroku_bridge.run_extraction("sess1")
            assert "USER:" in m.call_args[0][1]

            cursor = ev_repo.get_cursor("sess1")
            assert cursor.mokuroku_extracted_event_id == a1_id
            assert cursor.mokuroku_extracted_event_id < u2_id
            assert cursor.mokuroku_last_attempt_at is None  # 成功時は記録しない

            # 2回目: 境界以降はu2のみ → 空レンダリング → attemptだけ記録
            assert not mokuroku_bridge.run_extraction("sess1")
            cursor = ev_repo.get_cursor("sess1")
            assert cursor.mokuroku_extracted_event_id == a1_id
            assert cursor.mokuroku_last_attempt_at is not None

    def test_has_complete_pair_requires_user_after_boundary(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """境界前のuserへのassistant続き発話だけでは発火しない。"""
        from kakolog import events_repository as ev_repo
        from kakolog.ingest.service import ingest_transcript

        path = tmp_path / "sess1.jsonl"
        write_jsonl(
            path,
            [
                user_rec("u1", "完結ペア判定のテスト質問です"),
                assistant_rec("a1", [text_block("最初の回答です。")], "u1"),
            ],
        )
        ingest_transcript(str(path))
        u1_id = db_conn.execute(
            "SELECT id FROM events WHERE source_uuid = 'u1'"
        ).fetchone()[0]

        assert ev_repo.has_complete_pair_after("sess1", None)
        # 境界がu1の後 → assistantはあるがuserが境界前 → False
        assert not ev_repo.has_complete_pair_after("sess1", u1_id)

    def test_retry_failures_reprocesses_quarantined_line(
        self, db_conn, tmp_path, tmp_config, mock_embed
    ):
        """隔離済みレコードをparser修正後に再処理できる。"""
        from kakolog import events_repository as ev_repo
        from kakolog.db import transaction
        from kakolog.ingest.service import retry_failures

        path = tmp_path / "sess1.jsonl"
        # 「当時はparse不能だったが現行parserでは処理できる」行を模す
        valid_line = json.dumps(user_rec("u9", "隔離から復帰するレコードです"))
        with transaction():
            ev_repo.quarantine_line(str(path), 0, valid_line, "old parser error")
        result = retry_failures()
        assert result == {"processed": 1, "succeeded": 1}
        assert (
            db_conn.execute(
                "SELECT COUNT(*) FROM events WHERE source_uuid = 'u9'"
            ).fetchone()[0]
            == 1
        )
        assert (
            db_conn.execute("SELECT COUNT(*) FROM ingest_failures").fetchone()[0] == 0
        )
