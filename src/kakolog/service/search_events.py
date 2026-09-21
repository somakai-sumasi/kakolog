"""events (raw層) の検索サービス (docs/pull-ingest-design.md 3章)。

memories の意味検索 (search) と異なり、FTS5 フレーズ一致による grep 用途。
embedding / RRF / MMR は使わない。
"""

from datetime import datetime

from .. import events_repository as ev_repo


def search_conversations(
    query: str,
    session_id: str | None = None,
    project_path: str | None = None,
    include_sidechain: bool = False,
    limit: int = 20,
) -> list[dict]:
    return ev_repo.search_events(
        query,
        types=["user_message", "assistant_message"],
        session_id=session_id,
        project_path=project_path,
        include_sidechain=include_sidechain,
        limit=limit,
    )


def search_tools(
    query: str | None = None,
    tool_name: str | None = None,
    file_path: str | None = None,
    session_id: str | None = None,
    project_path: str | None = None,
    limit: int = 20,
) -> list[dict]:
    # サブエージェントの tool_result こそ実作業ログなので sidechain も含める
    return ev_repo.search_events(
        query,
        types=["tool_use", "tool_result"],
        tool_name=tool_name,
        file_path=file_path,
        session_id=session_id,
        project_path=project_path,
        include_sidechain=True,
        limit=limit,
    )


def search_files(
    file_path: str | None = None,
    query: str | None = None,
    session_id: str | None = None,
    project_path: str | None = None,
    limit: int = 20,
) -> list[dict]:
    return ev_repo.search_events(
        query,
        types=["file_edit"],
        file_path=file_path,
        session_id=session_id,
        project_path=project_path,
        include_sidechain=True,
        limit=limit,
    )


def list_session_timeline(
    session_id: str,
    since: str | None = None,
    limit: int = 100,
) -> list[dict]:
    since_dt = datetime.fromisoformat(since.replace("Z", "+00:00")) if since else None
    return ev_repo.list_session_timeline(session_id, since=since_dt, limit=limit)
