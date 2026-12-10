"""CLIエントリポイント。手動で検索やステータス確認に使う。"""

import argparse
import sys

from .models import SearchScope
from .repository import get_stats
from .service.search import search


def _cmd_search(args: argparse.Namespace) -> None:
    results = search(
        args.query,
        limit=args.limit,
        scope=SearchScope.of(project_path=args.project),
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

    return parser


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
