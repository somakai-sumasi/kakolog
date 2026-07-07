"""CLIエントリポイント。手動で検索やステータス確認、mokuroku管理に使う。"""

import argparse
import json
import sys

from .mokuroku import config as _mokuroku_config
from .mokuroku.service.remove import remove as mokuroku_remove
from .mokuroku.service.reset import reset_store
from .mokuroku.service.search import search as mokuroku_search
from .mokuroku.service.topics import list_tags as mokuroku_list_tags
from .mokuroku.service.topics import list_topics as mokuroku_list_topics
from .repository import get_stats
from .service.search import search


def _cmd_search(args: argparse.Namespace) -> None:
    results = search(
        args.query,
        limit=args.limit,
        project_path=args.project,
        use_rerank=args.rerank,
        use_mmr=args.mmr,
    )
    if not results:
        print("No memories found.")
        return
    for r in results:
        print(f"[{r.id}] score={r.score:.4f} ({r.memory.last_accessed_at.isoformat()})")
        print(f"  U: {r.memory.user_turn[:100]}")
        print(f"  A: {r.memory.agent_turn[:200]}")
        print()


def _cmd_stats(_args: argparse.Namespace) -> None:
    s = get_stats()
    print(f"Total memories: {s.memories}")
    print(f"Total sessions: {s.sessions}")


def _cmd_mokuroku_list_topics(args: argparse.Namespace) -> None:
    for entry in mokuroku_list_topics(prefix=args.prefix):
        print(f"{entry['count']:>4}  {entry['topic']}")


def _cmd_mokuroku_list_tags(_args: argparse.Namespace) -> None:
    for entry in mokuroku_list_tags():
        print(f"{entry['count']:>4}  {entry['tag']}")


def _cmd_mokuroku_status(_args: argparse.Namespace) -> None:
    status_path = _mokuroku_config.STATUS_FILE_PATH
    if not status_path.exists():
        print("No extraction has run yet.")
        return
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"Failed to read status file: {e}")
        return
    print(f"timestamp:       {payload.get('timestamp')}")
    print(f"session_id:      {payload.get('session_id')}")
    print(f"transcript_path: {payload.get('transcript_path')}")
    print(f"extracted:       {payload.get('extracted')}")
    print(f"saved:           {payload.get('saved')}")
    print(f"rejected:        {payload.get('rejected')}")
    err = payload.get("error")
    if err:
        print(f"error:           {err}")


def _confirm(message: str, auto_yes: bool) -> bool:
    if auto_yes:
        return True
    ans = input(f"{message} [y/N]: ").strip().lower()
    return ans in {"y", "yes"}


def _cmd_mokuroku_remove(args: argparse.Namespace) -> None:
    if args.id:
        ok = mokuroku_remove(args.id)
        print(f"removed: {ok} ({args.id})")
        return
    # --topic-prefix bulk delete: service層のsearchで対象を取得
    targets = mokuroku_search(topic_prefix=args.topic_prefix, limit=10_000)
    if not targets:
        print(f"No notes matched prefix: {args.topic_prefix}")
        return
    if not _confirm(
        f"About to delete {len(targets)} notes under '{args.topic_prefix}'. Proceed?",
        args.yes,
    ):
        print("Aborted.")
        return
    removed = sum(1 for t in targets if mokuroku_remove(t.entry.id))
    print(f"removed: {removed}/{len(targets)}")


def _cmd_mokuroku_reset(args: argparse.Namespace) -> None:
    if not _confirm("About to delete the entire mokuroku store. Proceed?", args.yes):
        print("Aborted.")
        return
    result = reset_store()
    print(
        f"mokuroku reset complete. (root removed: {result.removed_root}, "
        f"db removed: {result.removed_db}, "
        f"status removed: {result.removed_status})"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kakolog", description="Claude Code long-term memory"
    )
    sub = parser.add_subparsers()

    p_search = sub.add_parser("search", help="Search memories")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-n", "--limit", type=int, default=10)
    p_search.add_argument("-p", "--project", default=None)
    p_search.add_argument(
        "--rerank",
        action="store_true",
        help="Enable cross-encoder reranking",
    )
    p_search.add_argument(
        "--no-mmr",
        dest="mmr",
        action="store_false",
        help="Disable MMR diversity reranking",
    )
    p_search.set_defaults(mmr=True, func=_cmd_search)

    p_stats = sub.add_parser("stats", help="Show memory stats")
    p_stats.set_defaults(func=_cmd_stats)

    _add_mokuroku_subparser(sub)

    return parser


def _add_mokuroku_subparser(sub) -> None:
    p_moku = sub.add_parser("mokuroku", help="mokuroku (fact catalog) operations")
    moku_sub = p_moku.add_subparsers()

    p_topics = moku_sub.add_parser("list-topics", help="List mokuroku topics")
    p_topics.add_argument("--prefix", default=None)
    p_topics.set_defaults(func=_cmd_mokuroku_list_topics)

    p_tags = moku_sub.add_parser("list-tags", help="List mokuroku tags")
    p_tags.set_defaults(func=_cmd_mokuroku_list_tags)

    p_status = moku_sub.add_parser(
        "status", help="Show last extraction summary (SessionEnd抽出の結果)"
    )
    p_status.set_defaults(func=_cmd_mokuroku_status)

    p_remove = moku_sub.add_parser(
        "remove",
        help="Remove a single note (--id) or all notes under a topic (--topic-prefix)",
    )
    group = p_remove.add_mutually_exclusive_group(required=True)
    group.add_argument("--id", default=None, help="Single note id (ULID) to delete")
    group.add_argument(
        "--topic-prefix",
        default=None,
        help="Bulk delete notes whose topic matches this prefix",
    )
    p_remove.add_argument(
        "-y", "--yes", action="store_true", help="Skip confirmation prompt"
    )
    p_remove.set_defaults(func=_cmd_mokuroku_remove)

    p_reset = moku_sub.add_parser(
        "reset", help="Delete the entire mokuroku store (files + DB)"
    )
    p_reset.add_argument(
        "-y", "--yes", action="store_true", help="Skip confirmation prompt"
    )
    p_reset.set_defaults(func=_cmd_mokuroku_reset)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    if hasattr(args, "func"):
        args.func(args)
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
