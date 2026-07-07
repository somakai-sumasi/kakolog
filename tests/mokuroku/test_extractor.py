"""extractor.py の単体テスト (subprocess呼び出しはモック)。"""

import json
import subprocess
from unittest.mock import patch

import pytest

from kakolog.mokuroku.extractor import (
    _RETRY_REINFORCEMENT,
    _SYSTEM_PROMPT,
    _extract_result_text,
    _parse_extraction_result,
    _resolve_claude_bin,
    _strip_codefence,
    build_prompt,
    extract_notes,
)


def test_build_prompt_includes_lists():
    prompt = build_prompt(
        "U: hi\nA: hello",
        existing_topics=[("kakolog/a", 3)],
        existing_tags=["x"],
    )
    assert "kakolog/a (3件)" in prompt
    assert "- x" in prompt
    assert "U: hi" in prompt


def test_build_prompt_empty_lists():
    prompt = build_prompt("conv", [], [])
    assert "(なし)" in prompt


def test_build_prompt_sorts_topics_by_count():
    prompt = build_prompt(
        "conv",
        existing_topics=[("a", 1), ("b", 50), ("c", 5)],
        existing_tags=[],
    )
    pos_a = prompt.index("a (1件)")
    pos_b = prompt.index("b (50件)")
    pos_c = prompt.index("c (5件)")
    assert pos_b < pos_c < pos_a


def test_build_prompt_uses_warn_threshold():
    prompt = build_prompt("conv", [], [], warn_threshold=15)
    assert "15件以上" in prompt
    assert "20件" in prompt  # 15 + 5


def test_strip_codefence_json():
    raw = '```json\n{"notes": []}\n```'
    assert _strip_codefence(raw) == '{"notes": []}'


def test_strip_codefence_plain():
    raw = '```\n{"notes": []}\n```'
    assert _strip_codefence(raw) == '{"notes": []}'


def test_strip_codefence_noop():
    raw = '{"notes": []}'
    assert _strip_codefence(raw) == '{"notes": []}'


def test_extract_result_text():
    raw = json.dumps({"result": "hello"})
    assert _extract_result_text(raw) == "hello"


def test_extract_result_text_logs_on_invalid_json(caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="kakolog.mokuroku.extractor")
    with pytest.raises(json.JSONDecodeError):
        _extract_result_text("not-json-at-all" * 30)
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "claude wrapper stdout" in msg
    assert "head=" in msg
    assert "tail=" in msg


def test_parse_extraction_result_logs_on_invalid_json(caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="kakolog.mokuroku.extractor")
    with pytest.raises(json.JSONDecodeError):
        _parse_extraction_result("not-json-body")
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "extraction body" in msg


def test_parse_extraction_result_ok():
    data = {
        "notes": [
            {
                "type": "feedback",
                "topic": "kakolog/testing",
                "tags": ["t"],
                "content": "本文",
                "source_excerpt": "引用",
            }
        ]
    }
    result = _parse_extraction_result(json.dumps(data, ensure_ascii=False))
    assert len(result.notes) == 1
    assert result.notes[0].topic == "kakolog/testing"


def _fake_proc(stdout: str, returncode: int = 0, stderr: str = ""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


def test_extract_notes_happy_path():
    result_payload = {
        "result": json.dumps(
            {
                "notes": [
                    {
                        "type": "feedback",
                        "topic": "kakolog/testing",
                        "tags": [],
                        "content": "本文",
                        "source_excerpt": "引用",
                    }
                ]
            }
        )
    }
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch(
            "kakolog.mokuroku.extractor.subprocess.run",
            return_value=_fake_proc(json.dumps(result_payload)),
        ),
    ):
        notes = extract_notes("dummy conversation")
    assert len(notes) == 1
    assert notes[0].topic == "kakolog/testing"


def test_extract_notes_retries_then_succeeds():
    result_payload = {
        "result": json.dumps(
            {
                "notes": [
                    {
                        "type": "feedback",
                        "topic": "t",
                        "tags": [],
                        "content": "x",
                        "source_excerpt": "y",
                    }
                ]
            }
        )
    }
    side_effect = [
        _fake_proc("not json"),
        _fake_proc(json.dumps(result_payload)),
    ]
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch("kakolog.mokuroku.extractor.subprocess.run", side_effect=side_effect),
        patch("kakolog.mokuroku.extractor.time.sleep"),
    ):
        notes = extract_notes("conv", retries=2)
    assert len(notes) == 1


def test_extract_notes_all_fail_returns_empty():
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch(
            "kakolog.mokuroku.extractor.subprocess.run",
            return_value=_fake_proc("bad", returncode=1, stderr="err"),
        ),
        patch("kakolog.mokuroku.extractor.time.sleep"),
    ):
        notes = extract_notes("conv", retries=2)
    assert notes == []


def test_resolve_claude_bin_prefers_env(tmp_path, monkeypatch):
    _resolve_claude_bin.cache_clear()
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("MOKUROKU_CLAUDE_BIN", str(fake))
    assert _resolve_claude_bin() == str(fake)
    _resolve_claude_bin.cache_clear()


def test_resolve_claude_bin_env_must_exist(tmp_path, monkeypatch):
    _resolve_claude_bin.cache_clear()
    monkeypatch.setenv("MOKUROKU_CLAUDE_BIN", str(tmp_path / "no-such-claude"))
    with pytest.raises(FileNotFoundError):
        _resolve_claude_bin()
    _resolve_claude_bin.cache_clear()


def test_resolve_claude_bin_falls_back_to_which(tmp_path, monkeypatch):
    _resolve_claude_bin.cache_clear()
    monkeypatch.delenv("MOKUROKU_CLAUDE_BIN", raising=False)
    with patch(
        "kakolog.mokuroku.extractor.shutil.which", return_value="/usr/local/bin/claude"
    ):
        assert _resolve_claude_bin() == "/usr/local/bin/claude"
    _resolve_claude_bin.cache_clear()


def test_resolve_claude_bin_falls_back_to_local_bin(tmp_path, monkeypatch):
    _resolve_claude_bin.cache_clear()
    monkeypatch.delenv("MOKUROKU_CLAUDE_BIN", raising=False)
    fake_home = tmp_path / "home"
    bin_dir = fake_home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    fake_claude = bin_dir / "claude"
    fake_claude.write_text("#!/bin/sh\n")
    fake_claude.chmod(0o755)
    with (
        patch("kakolog.mokuroku.extractor.shutil.which", return_value=None),
        patch("kakolog.mokuroku.extractor.Path.home", return_value=fake_home),
    ):
        assert _resolve_claude_bin() == str(fake_claude)
    _resolve_claude_bin.cache_clear()


def test_invoke_subprocess_passes_expected_cli_flags():
    """cmd に --system-prompt / --permission-mode plan / --no-session-persistence が含まれる。"""
    result_payload = {
        "result": json.dumps(
            {
                "notes": [
                    {
                        "type": "feedback",
                        "topic": "t",
                        "tags": [],
                        "content": "x",
                        "source_excerpt": "y",
                    }
                ]
            }
        )
    }
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch(
            "kakolog.mokuroku.extractor.subprocess.run",
            return_value=_fake_proc(json.dumps(result_payload)),
        ) as mock_run,
    ):
        extract_notes("conv")

    cmd = mock_run.call_args.args[0]
    assert "--system-prompt" in cmd
    assert _SYSTEM_PROMPT in cmd
    assert "--permission-mode" in cmd
    assert "plan" in cmd
    assert "--no-session-persistence" in cmd
    # プロンプトが argv に含まれていない (機密ログの ps 経由露出防止)
    assert "conv" not in cmd


def test_invoke_subprocess_passes_prompt_via_stdin():
    """プロンプトは subprocess.run の input= (stdin) 経由で渡され、argv には含まれない。"""
    result_payload = {"result": json.dumps({"notes": []})}
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch(
            "kakolog.mokuroku.extractor.subprocess.run",
            return_value=_fake_proc(json.dumps(result_payload)),
        ) as mock_run,
    ):
        extract_notes("SECRET_CONVERSATION_XYZ")

    kwargs = mock_run.call_args.kwargs
    assert "SECRET_CONVERSATION_XYZ" in kwargs.get("input", "")
    cmd = mock_run.call_args.args[0]
    assert not any("SECRET_CONVERSATION_XYZ" in tok for tok in cmd)


def test_invoke_subprocess_sets_mokuroku_child_env():
    """subprocess.run の env キーワード引数に MOKUROKU_CHILD=1 が含まれる。"""
    result_payload = {
        "result": json.dumps(
            {
                "notes": [
                    {
                        "type": "feedback",
                        "topic": "t",
                        "tags": [],
                        "content": "x",
                        "source_excerpt": "y",
                    }
                ]
            }
        )
    }
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch(
            "kakolog.mokuroku.extractor.subprocess.run",
            return_value=_fake_proc(json.dumps(result_payload)),
        ) as mock_run,
    ):
        extract_notes("conv")

    env = mock_run.call_args.kwargs.get("env")
    assert env is not None
    assert env.get("MOKUROKU_CHILD") == "1"


def test_extract_notes_retry_appends_reinforcement():
    """2回目以降のリトライで prompt 末尾にフォールバック文言が追加される。"""
    success_payload = {
        "result": json.dumps(
            {
                "notes": [
                    {
                        "type": "feedback",
                        "topic": "t",
                        "tags": [],
                        "content": "x",
                        "source_excerpt": "y",
                    }
                ]
            }
        )
    }
    side_effect = [
        _fake_proc("not json"),
        _fake_proc(json.dumps(success_payload)),
    ]
    with (
        patch(
            "kakolog.mokuroku.extractor._resolve_claude_bin",
            return_value="/fake/claude",
        ),
        patch(
            "kakolog.mokuroku.extractor.subprocess.run", side_effect=side_effect
        ) as mock_run,
        patch("kakolog.mokuroku.extractor.time.sleep"),
    ):
        extract_notes("conv", retries=2)

    assert mock_run.call_count == 2
    first_prompt = mock_run.call_args_list[0].kwargs["input"]
    second_prompt = mock_run.call_args_list[1].kwargs["input"]
    assert _RETRY_REINFORCEMENT not in first_prompt
    assert _RETRY_REINFORCEMENT in second_prompt


def test_resolve_claude_bin_raises_when_missing(tmp_path, monkeypatch):
    _resolve_claude_bin.cache_clear()
    monkeypatch.delenv("MOKUROKU_CLAUDE_BIN", raising=False)
    empty_home = tmp_path / "empty"
    empty_home.mkdir()
    with (
        patch("kakolog.mokuroku.extractor.shutil.which", return_value=None),
        patch("kakolog.mokuroku.extractor.Path.home", return_value=empty_home),
        pytest.raises(FileNotFoundError),
    ):
        _resolve_claude_bin()
    _resolve_claude_bin.cache_clear()
