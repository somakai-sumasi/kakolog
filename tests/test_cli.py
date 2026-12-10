from kakolog import cli
from kakolog.models import SearchScope


def _capture_search(monkeypatch) -> dict:
    captured: dict = {}

    def fake_search(query, **kwargs):
        captured["query"] = query
        captured.update(kwargs)
        return []

    monkeypatch.setattr(cli, "search", fake_search)
    return captured


def test_search_without_project_passes_no_scope(monkeypatch):
    captured = _capture_search(monkeypatch)
    assert cli.main(["search", "クエリ"]) == 0
    assert captured["query"] == "クエリ"
    assert captured["scope"] is None


def test_search_with_project_passes_scope(monkeypatch):
    captured = _capture_search(monkeypatch)
    assert cli.main(["search", "クエリ", "-p", "/path/to/proj"]) == 0
    assert captured["scope"] == SearchScope(project_path="/path/to/proj")
