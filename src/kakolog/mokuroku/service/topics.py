"""topic / tag 一覧。"""

from __future__ import annotations

from ..repository import list_tags as _list_tags
from ..repository import list_topics as _list_topics


def list_topics(prefix: str | None = None) -> list[dict]:
    return [{"topic": t, "count": c} for t, c in _list_topics(prefix=prefix)]


def list_tags() -> list[dict]:
    return [{"tag": t, "count": c} for t, c in _list_tags()]
