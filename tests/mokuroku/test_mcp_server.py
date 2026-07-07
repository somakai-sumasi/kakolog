"""mcp_server.py の /hook/save と _background_extract の統合テスト。

pytest-asyncio を追加せず、`asyncio.run` で async 関数を駆動する。
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

from kakolog import mcp_server
from kakolog.mcp_server import _BACKGROUND_TASKS, _background_extract, hook_save
from kakolog.mokuroku.models import ExtractionReport


def _fake_request(payload: dict) -> MagicMock:
    """starlette.Request の json() のみ模した最小限のダブル。"""
    req = MagicMock()
    req.json = AsyncMock(return_value=payload)
    return req


def _decode(resp) -> dict:
    """JSONResponse.body から dict を取り出す。"""
    return json.loads(resp.body.decode("utf-8"))


def test_hook_save_returns_400_when_missing_fields():
    resp = asyncio.run(hook_save(_fake_request({})))
    assert resp.status_code == 400
    assert "error" in _decode(resp)


def test_hook_save_saves_and_schedules_background_extract():
    """/hook/save が save_session を呼び、_background_extract がタスクとして起動する。"""
    payload = {
        "session_id": "sess-x",
        "transcript_path": "/tmp/t.jsonl",
        "cwd": "/some/dir",
    }

    async def run() -> tuple:
        with (
            patch.object(mcp_server, "save_session", return_value=7) as mock_save,
            patch.object(mcp_server, "_background_extract", new=AsyncMock()) as mock_bg,
        ):
            r = await hook_save(_fake_request(payload))
            await asyncio.gather(*list(_BACKGROUND_TASKS))
            return r, mock_save, mock_bg

    resp, mock_save, mock_bg = asyncio.run(run())
    assert resp.status_code == 200
    assert _decode(resp) == {"saved": 7, "session_id": "sess-x"}
    mock_save.assert_called_once_with("sess-x", "/tmp/t.jsonl", "/some/dir")
    mock_bg.assert_awaited_once_with("sess-x", "/tmp/t.jsonl", "/some/dir")


def test_hook_save_keeps_strong_reference_until_task_done():
    """create_task の戻り値を保持していないと GC で完走前に破棄されうるので、
    タスクが完走するまで _BACKGROUND_TASKS に含まれることを確認する。"""

    async def run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocking_bg(_sid, _tp, _cwd=None):
            started.set()
            await release.wait()

        with (
            patch.object(mcp_server, "save_session", return_value=0),
            patch.object(mcp_server, "_background_extract", new=blocking_bg),
        ):
            await hook_save(
                _fake_request({"session_id": "s", "transcript_path": "/tmp/t.jsonl"})
            )
            await started.wait()
            assert len(_BACKGROUND_TASKS) == 1
            release.set()
            await asyncio.gather(*list(_BACKGROUND_TASKS))
        # done コールバックで discard 済み
        assert _BACKGROUND_TASKS == set()

    asyncio.run(run())


def test_background_extract_swallows_exceptions():
    """_background_extract は例外を伝播させず warning ログのみに留める。"""
    with patch.object(
        mcp_server, "_mokuroku_extract", side_effect=RuntimeError("boom")
    ):
        # 例外が伝播しないこと (fail-fast にせず SessionEnd を落とさない設計)
        asyncio.run(_background_extract("sess", "/tmp/t.jsonl"))


def test_background_extract_calls_mokuroku_extract():
    """成功パスで _mokuroku_extract が呼ばれる。"""
    with patch.object(
        mcp_server,
        "_mokuroku_extract",
        return_value=ExtractionReport(extracted=1, saved=1),
    ) as mock_ex:
        asyncio.run(_background_extract("sess-y", "/tmp/t.jsonl", "/some/dir"))
    mock_ex.assert_called_once_with("sess-y", "/tmp/t.jsonl", cwd="/some/dir")
