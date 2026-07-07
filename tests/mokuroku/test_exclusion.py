"""adapters/exclusion のテスト。"""

import json

from kakolog.mokuroku.adapters.exclusion import is_excluded_source


def _write_transcript(tmp_path, cwd: str, entrypoint: str = "cli") -> str:
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "user",
                "cwd": cwd,
                "entrypoint": entrypoint,
                "timestamp": "2026-07-08T10:00:00Z",
                "message": {"role": "user", "content": "hello"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return str(transcript)


def test_excluded_by_cwd_argument(tmp_path, monkeypatch):
    """引数cwdがexclude_pathsに一致すれば除外。"""
    monkeypatch.setattr(
        "kakolog.config._get_exclude_paths_cached", lambda: ("/excluded/proj",)
    )
    path = _write_transcript(tmp_path, cwd="/normal/proj")
    assert is_excluded_source(path, cwd="/excluded/proj/sub") is True
    assert is_excluded_source(path, cwd="/normal/proj") is False


def test_excluded_by_meta_cwd_when_arg_missing(tmp_path, monkeypatch):
    """cwd引数がなければトランスクリプトのmetaから解決して判定する。"""
    monkeypatch.setattr(
        "kakolog.config._get_exclude_paths_cached", lambda: ("/excluded/proj",)
    )
    path = _write_transcript(tmp_path, cwd="/excluded/proj")
    assert is_excluded_source(path) is True


def test_excluded_by_entrypoint(tmp_path, monkeypatch):
    """sdk-cli entrypointのセッションは除外。"""
    monkeypatch.setattr("kakolog.config._get_exclude_paths_cached", lambda: ())
    path = _write_transcript(tmp_path, cwd="/normal/proj", entrypoint="sdk-cli")
    assert is_excluded_source(path, cwd="/normal/proj") is True
