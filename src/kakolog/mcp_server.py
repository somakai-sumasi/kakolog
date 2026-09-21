"""kakolog MCP Server - Claude Code長期記憶エンジン"""

import asyncio
import logging
import sys

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import add_exclude_path, get_exclude_paths, remove_exclude_path
from .models import SearchScope
from .mokuroku.models import ExtractedNote
from .mokuroku.serializers import search_result_to_dict
from .mokuroku.service.add import add_note as _mokuroku_add
from .mokuroku.service.extract import extract_and_save as _mokuroku_extract
from .mokuroku.service.remove import remove as _mokuroku_remove
from .mokuroku.service.search import search as _mokuroku_search
from .mokuroku.service.topics import list_tags as _mokuroku_list_tags
from .mokuroku.service.topics import list_topics as _mokuroku_list_topics
from .mokuroku.sync import lazy_sync as _mokuroku_lazy_sync
from .repository import get_stats
from .service import search_events as _search_events
from .service.delete import delete_session as _delete_session
from .service.delete import restore_session as _restore_session
from .service.save import save_session
from .service.search import search as _search

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 7377

mcp = FastMCP("kakolog", host=HOST, port=PORT)

# `asyncio.create_task` の戻り値を GC から守るための強参照置き場。
# 完了したタスクは done コールバックで自動的に discard する。
_BACKGROUND_TASKS: set[asyncio.Task] = set()


@mcp.tool()
def search(
    query: str,
    limit: int = 10,
    project_path: str | None = None,
    session_id: str | None = None,
    use_rerank: bool = False,
    use_mmr: bool = True,
) -> list[dict]:
    """過去のClaude Codeセッション会話を検索する。
    具体的な語を含む自然言語クエリが効果的（例: 「FTS5でどう全文検索を実装したか」）。"""
    scope = SearchScope.of(project_path=project_path, session_id=session_id)
    results = _search(
        query,
        limit=limit,
        scope=scope,
        use_rerank=use_rerank,
        use_mmr=use_mmr,
    )
    return [r.to_dict() for r in results]


@mcp.tool()
def save(
    session_id: str, transcript_path: str, project_path: str | None = None
) -> dict:
    """セッション会話をメモリに保存する。通常はSessionEndフックから呼ばれる。"""
    count = save_session(session_id, transcript_path, project_path)
    return {"saved": count, "session_id": session_id}


@mcp.tool()
def stats() -> dict:
    """メモリの統計情報を返す。"""
    s = get_stats()
    return {"memories": s.memories, "sessions": s.sessions}


@mcp.tool()
async def search_conversations(
    query: str,
    session_id: str | None = None,
    project_path: str | None = None,
    include_sidechain: bool = False,
    limit: int = 20,
) -> list[dict]:
    """過去セッションの発話 (user/assistant) を全文検索する。
    エラーメッセージ等の完全一致 grep に向く (フレーズ一致)。"""
    return await asyncio.to_thread(
        _search_events.search_conversations,
        query,
        session_id,
        project_path,
        include_sidechain,
        limit,
    )


@mcp.tool()
async def search_tools(
    query: str | None = None,
    tool_name: str | None = None,
    file_path: str | None = None,
    session_id: str | None = None,
    project_path: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """ツール実行 (tool_use/tool_result) を検索する。
    Bash出力やコマンドの完全一致検索、tool_name/file_pathでの絞り込みに使う。"""
    return await asyncio.to_thread(
        _search_events.search_tools,
        query,
        tool_name,
        file_path,
        session_id,
        project_path,
        limit,
    )


@mcp.tool()
async def search_files(
    file_path: str | None = None,
    query: str | None = None,
    session_id: str | None = None,
    project_path: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """ファイル編集履歴 (file_edit) を検索する。file_pathは部分一致。"""
    return await asyncio.to_thread(
        _search_events.search_files,
        file_path,
        query,
        session_id,
        project_path,
        limit,
    )


@mcp.tool()
async def list_session_timeline(
    session_id: str,
    since: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """セッション内の全イベントを時系列順に返す。sinceはISO8601。"""
    return await asyncio.to_thread(
        _search_events.list_session_timeline, session_id, since, limit
    )


@mcp.tool()
async def delete_session(session_id: str) -> dict:
    """セッションの記録 (events/memories/session_meta) を削除し、再取込を止める。
    mokurokuノートは残る (必要ならmokuroku_removeで個別削除)。"""
    return await asyncio.to_thread(_delete_session, session_id)


@mcp.tool()
async def restore_session(session_id: str) -> dict:
    """delete_sessionの取り消し。transcriptが残っていれば再取込で復元される。"""
    return await asyncio.to_thread(_restore_session, session_id)


@mcp.custom_route("/hook/save", methods=["POST"])
async def hook_save(request: Request) -> JSONResponse:
    """SessionEndフック専用エンドポイント。curl一発で呼べる軽量HTTP API。"""
    data = await request.json()
    if not data.get("session_id") or not data.get("transcript_path"):
        return JSONResponse(
            {"error": "session_id and transcript_path are required"},
            status_code=400,
        )
    session_id = data["session_id"]
    transcript_path = data["transcript_path"]
    count = save_session(session_id, transcript_path, data.get("cwd"))
    # mokuroku 抽出は重いのでバックグラウンドで起動。save 完了は待たずに即返す。
    # 戻り値を強参照で保持しないと GC でタスクが完走前に破棄されうる。
    task = asyncio.create_task(
        _background_extract(session_id, transcript_path, data.get("cwd"))
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return JSONResponse({"saved": count, "session_id": session_id})


async def _background_extract(
    session_id: str, transcript_path: str, cwd: str | None = None
) -> None:
    try:
        await asyncio.to_thread(_mokuroku_extract, session_id, transcript_path, cwd=cwd)
    except Exception as e:
        logger.warning("mokuroku background extract failed: %s", e)


def _mokuroku_search_sync(
    query: str | None,
    type_: str | None,
    topic_prefix: str | None,
    tags: list[str] | None,
    limit: int,
) -> list[dict]:
    _mokuroku_lazy_sync()
    results = _mokuroku_search(
        query=query,
        type_=type_,
        topic_prefix=topic_prefix,
        tags=tags,
        limit=limit,
    )
    return [search_result_to_dict(r) for r in results]


@mcp.tool()
async def mokuroku_search(
    query: str | None = None,
    type: str | None = None,
    topic_prefix: str | None = None,
    tags: list[str] | None = None,
    limit: int = 10,
) -> list[dict]:
    """mokuroku から事実ノートを検索する。
    query が無い場合は構造化フィルタのみで一覧を返す。"""
    return await asyncio.to_thread(
        _mokuroku_search_sync, query, type, topic_prefix, tags, limit
    )


def _mokuroku_add_sync(
    type_: str,
    topic: str,
    content: str,
    source_excerpt: str,
    tags: list[str] | None,
    source_session_id: str | None,
) -> dict:
    note = ExtractedNote(
        type=type_,
        topic=topic,
        tags=tags or [],
        content=content,
        source_excerpt=source_excerpt,
    )
    saved = _mokuroku_add(note, source_session_id=source_session_id)
    return {"id": saved.id, "topic": saved.topic, "type": saved.type}


@mcp.tool()
async def mokuroku_add(
    type: str,
    topic: str,
    content: str,
    source_excerpt: str,
    tags: list[str] | None = None,
    source_session_id: str | None = None,
) -> dict:
    """事実ノートを1件追記する。Claude Code が「覚えて」と言われた時に呼ぶ。
    source_excerpt は元発話の直接引用 (推測補完禁止)。"""
    return await asyncio.to_thread(
        _mokuroku_add_sync,
        type,
        topic,
        content,
        source_excerpt,
        tags,
        source_session_id,
    )


@mcp.tool()
async def mokuroku_remove(id: str) -> dict:
    """指定 id のノートをファイルと DB から削除する。"""
    ok = await asyncio.to_thread(_mokuroku_remove, id)
    return {"removed": ok, "id": id}


def _mokuroku_list_topics_sync(prefix: str | None) -> list[dict]:
    _mokuroku_lazy_sync()
    return _mokuroku_list_topics(prefix=prefix)


@mcp.tool()
async def mokuroku_list_topics(prefix: str | None = None) -> list[dict]:
    """記録されている topic と件数を返す。"""
    return await asyncio.to_thread(_mokuroku_list_topics_sync, prefix)


def _mokuroku_list_tags_sync() -> list[dict]:
    _mokuroku_lazy_sync()
    return _mokuroku_list_tags()


@mcp.tool()
async def mokuroku_list_tags() -> list[dict]:
    """記録されている tag と使用回数を返す。"""
    return await asyncio.to_thread(_mokuroku_list_tags_sync)


@mcp.tool()
def exclude_list() -> list[str]:
    """保存除外パスの一覧を返す。"""
    return get_exclude_paths()


@mcp.tool()
def exclude_add(path: str) -> list[str]:
    """指定パス（前方一致）を保存除外リストに追加する。
    非遡及: 以後の取込を止めるのみで、既存の記録は残る (削除はdelete_session)。"""
    return add_exclude_path(path)


@mcp.tool()
def exclude_remove(path: str) -> list[str]:
    """指定パスを保存除外リストから削除する。"""
    return remove_exclude_path(path)


def _warmup():
    """初回リクエスト遅延を避けるためモデルとDBを先行初期化。"""
    from .chunker import _get_tagger
    from .db import get_conn
    from .embedder import get_model
    from .mokuroku.db import get_conn as get_mokuroku_conn

    get_model()
    get_conn()
    get_mokuroku_conn()
    _get_tagger()


def main():
    from .config import is_pull_ingest_enabled
    from .ingest.watcher import IngestManager

    print("[kakolog] Warming up...", file=sys.stderr)
    _warmup()
    manager = None
    if is_pull_ingest_enabled():
        # fs watch は mcp.run() の前に起動する (watcher-first。初回キャッチアップは
        # rescan スレッドが watcher 起動後に実行する)
        manager = IngestManager()
        manager.start()
        print("[kakolog] pull ingest watcher started", file=sys.stderr)
    else:
        print(
            "[kakolog] pull ingest disabled"
            ' (enable with "pull_ingest": true in ~/.kakolog/config.json)',
            file=sys.stderr,
        )
    print(f"[kakolog] MCP server on {HOST}:{PORT}", file=sys.stderr)
    try:
        mcp.run(transport="streamable-http")
    finally:
        if manager is not None:
            manager.stop()


if __name__ == "__main__":
    main()
