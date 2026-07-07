"""CLI の mokuroku サブコマンドテスト。"""

import json
from unittest.mock import patch

import numpy as np

from kakolog.cli import main
from kakolog.mokuroku.db import EMBEDDING_DIM
from kakolog.mokuroku.models import ExtractedNote
from kakolog.mokuroku.repository import get_entry_by_id, list_entries
from kakolog.mokuroku.service.add import add_note


class _Fixed:
    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        self._v = v.tolist()

    def embed_query(self, _: str) -> list[float]:
        return self._v

    def embed_document(self, _: str) -> list[float]:
        return self._v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._v for _ in texts]


def _seed_notes(root, topics: list[str], embedder) -> list[str]:
    ids = []
    for t in topics:
        n = add_note(
            ExtractedNote(
                type="feedback",
                topic=t,
                tags=[],
                content=f"本文 for {t}",
                source_excerpt="s",
            ),
            root=root,
            embedder=embedder,
        )
        ids.append(n.id)
    return ids


def test_cli_list_topics(mokuroku_db, mokuroku_root, capsys):
    _seed_notes(mokuroku_root, ["bench/a", "bench/b", "other"], _Fixed(1))
    main(["mokuroku", "list-topics", "--prefix", "bench"])
    out = capsys.readouterr().out
    assert "bench/a" in out
    assert "bench/b" in out
    assert "other" not in out


def test_cli_remove_by_id(mokuroku_db, mokuroku_root, capsys):
    ids = _seed_notes(mokuroku_root, ["bench/a"], _Fixed(2))
    main(["mokuroku", "remove", "--id", ids[0]])
    out = capsys.readouterr().out
    assert "removed: True" in out
    assert get_entry_by_id(ids[0]) is None


def test_cli_remove_topic_prefix(mokuroku_db, mokuroku_root, capsys):
    _seed_notes(mokuroku_root, ["bench/a", "bench/b", "bench/c", "other/x"], _Fixed(3))
    main(["mokuroku", "remove", "--topic-prefix", "bench/", "--yes"])
    out = capsys.readouterr().out
    assert "removed: 3/3" in out
    assert list_entries(topic_prefix="bench") == []
    # other は残る
    assert any(e.topic == "other/x" for e in list_entries(topic_prefix="other"))


def test_cli_remove_topic_prefix_aborts_on_no_confirmation(
    mokuroku_db, mokuroku_root, capsys
):
    _seed_notes(mokuroku_root, ["bench/a"], _Fixed(4))
    with patch("builtins.input", return_value="n"):
        main(["mokuroku", "remove", "--topic-prefix", "bench/"])
    out = capsys.readouterr().out
    assert "Aborted." in out
    assert list_entries(topic_prefix="bench") != []


def test_cli_status_no_file(tmp_path, monkeypatch, capsys):
    """ステータスファイルが無いときは案内文を出す。"""
    status_path = tmp_path / "missing.json"
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    main(["mokuroku", "status"])
    out = capsys.readouterr().out
    assert "No extraction has run yet." in out


def test_cli_status_prints_fields(tmp_path, monkeypatch, capsys):
    """ステータスファイルの主要フィールドが表示される。"""
    status_path = tmp_path / "status.json"
    status_path.write_text(
        json.dumps(
            {
                "timestamp": "2026-06-30T19:00:00+09:00",
                "session_id": "sess-abc",
                "transcript_path": "/tmp/t.jsonl",
                "extracted": 3,
                "saved": 2,
                "rejected": 1,
                "error": None,
            }
        )
    )
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    main(["mokuroku", "status"])
    out = capsys.readouterr().out
    assert "sess-abc" in out
    assert "/tmp/t.jsonl" in out
    assert "extracted:       3" in out
    assert "saved:           2" in out
    assert "rejected:        1" in out


def test_cli_status_shows_error(tmp_path, monkeypatch, capsys):
    """error フィールドがあれば表示される。"""
    status_path = tmp_path / "status.json"
    status_path.write_text(
        json.dumps(
            {
                "timestamp": "2026-06-30T19:00:00+09:00",
                "session_id": "sess",
                "transcript_path": "/tmp/t.jsonl",
                "extracted": 0,
                "saved": 0,
                "rejected": 0,
                "error": "boom",
            }
        )
    )
    monkeypatch.setattr("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path)
    main(["mokuroku", "status"])
    out = capsys.readouterr().out
    assert "error:           boom" in out


def test_cli_reset_with_yes_clears_everything(mokuroku_db, mokuroku_root, capsys):
    _seed_notes(mokuroku_root, ["bench/a"], _Fixed(5))
    db_path = mokuroku_root.parent / "mokuroku-cli.db"
    db_path.touch()
    status_path = mokuroku_root.parent / "mokuroku-last-extraction.json"
    status_path.write_text('{"session_id":"x"}')
    # service.reset_store は呼び出しごとに mokuroku.config 属性を参照するので、
    # monkeypatch でモジュール属性を差し替えるだけで一時値を効かせられる。
    with (
        patch("kakolog.mokuroku.config.ROOT_DIR", mokuroku_root),
        patch("kakolog.mokuroku.config.DB_PATH", db_path),
        patch("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path),
    ):
        main(["mokuroku", "reset", "--yes"])
    out = capsys.readouterr().out
    assert "mokuroku reset complete." in out
    assert "status removed: True" in out
    assert not mokuroku_root.exists()
    assert not db_path.exists()
    assert not status_path.exists()


def test_cli_reset_when_status_file_missing(mokuroku_db, mokuroku_root, capsys):
    """ステータスファイルが元々無い場合、reset は removed_status=False を返して正常終了する。"""
    db_path = mokuroku_root.parent / "mokuroku-cli.db"
    db_path.touch()
    status_path = mokuroku_root.parent / "does-not-exist.json"
    with (
        patch("kakolog.mokuroku.config.ROOT_DIR", mokuroku_root),
        patch("kakolog.mokuroku.config.DB_PATH", db_path),
        patch("kakolog.mokuroku.config.STATUS_FILE_PATH", status_path),
    ):
        main(["mokuroku", "reset", "--yes"])
    out = capsys.readouterr().out
    assert "status removed: False" in out
