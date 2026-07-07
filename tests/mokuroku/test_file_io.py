"""file_io.py の単体テスト (1 note = 1 file)。"""

from datetime import datetime, timezone

import pytest

from kakolog.mokuroku.file_io import (
    _cleanup_empty_dirs,
    file_path_to_topic,
    iter_markdown_files,
    note_to_file_path,
    parse_note,
    remove_note_file,
    remove_note_file_by_path,
    serialize_note,
    write_note,
)
from kakolog.mokuroku.models import Note


def _make_note(
    id_: str = "01ABCDEFGH0000000000000000",
    topic: str = "kakolog/testing",
    content: str = "ファクト本文",
) -> Note:
    return Note(
        id=id_,
        type="feedback",
        topic=topic,
        tags=("testing",),
        content=content,
        source_excerpt="ユーザー: テストは実DBで",
        source_session_id="abc123",
        created_at=datetime(2026, 6, 30, 12, 0, 0, tzinfo=timezone.utc),
        conflicts_with=(),
    )


def test_note_to_file_path(tmp_path):
    p = note_to_file_path("kakolog/schema/memories", "01ABC", root=tmp_path)
    assert p == tmp_path / "kakolog" / "schema" / "memories" / "01ABC.md"

    p = note_to_file_path("feedback", "01XYZ", root=tmp_path)
    assert p == tmp_path / "feedback" / "01XYZ.md"


def test_note_to_file_path_empty_topic_raises(tmp_path):
    with pytest.raises(ValueError):
        note_to_file_path("", "01ABC", root=tmp_path)


def test_note_to_file_path_empty_id_raises(tmp_path):
    with pytest.raises(ValueError):
        note_to_file_path("kakolog", "", root=tmp_path)


def test_file_path_to_topic(tmp_path):
    path = tmp_path / "kakolog" / "schema" / "memories" / "01ABC.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    assert file_path_to_topic(path, root=tmp_path) == "kakolog/schema/memories"


def test_file_path_to_topic_flat_raises(tmp_path):
    # topic dir が無く root 直下に置かれたファイルは異常
    path = tmp_path / "01ABC.md"
    path.touch()
    with pytest.raises(ValueError):
        file_path_to_topic(path, root=tmp_path)


def test_roundtrip_write_and_parse(tmp_path):
    note = _make_note()
    path, _ = write_note(note, root=tmp_path)
    assert path == tmp_path / "kakolog" / "testing" / f"{note.id}.md"

    parsed = parse_note(path, root=tmp_path)
    assert parsed.id == note.id
    assert parsed.type == note.type
    assert parsed.topic == note.topic
    assert parsed.tags == ("testing",)
    assert parsed.content == note.content
    assert parsed.source_excerpt == note.source_excerpt
    assert parsed.source_session_id == note.source_session_id
    assert parsed.conflicts_with == ()


def test_serialize_omits_topic():
    note = _make_note()
    text = serialize_note(note)
    # topic はパスに埋め込むので frontmatter には出さない
    assert "topic:" not in text
    assert f"id: {note.id}" in text


def test_write_note_replaces_same_id(tmp_path):
    note = _make_note(content="v1")
    path, _ = write_note(note, root=tmp_path)
    updated = _make_note(content="v2")
    path2, _ = write_note(updated, root=tmp_path)
    assert path == path2
    parsed = parse_note(path, root=tmp_path)
    assert parsed.content == "v2"


def test_remove_note_file_removes_and_cleans_empty_dirs(tmp_path):
    note = _make_note(topic="a/b/c")
    path, _ = write_note(note, root=tmp_path)
    assert path.exists()

    removed = remove_note_file(note.id, "a/b/c", root=tmp_path)
    assert removed is True
    assert not path.exists()
    # 空になった中間dirも掃除される
    assert not (tmp_path / "a" / "b" / "c").exists()
    assert not (tmp_path / "a" / "b").exists()
    assert not (tmp_path / "a").exists()
    assert tmp_path.exists()  # ROOT_DIR自体は残る


def test_remove_note_file_preserves_dir_with_siblings(tmp_path):
    n1 = _make_note(id_="01AAAA0000000000000000000A", topic="a/b")
    n2 = _make_note(id_="01BBBB0000000000000000000B", topic="a/b")
    write_note(n1, root=tmp_path)
    p2, _ = write_note(n2, root=tmp_path)

    remove_note_file(n1.id, "a/b", root=tmp_path)
    # n2 が残っているので dir は保持される
    assert p2.exists()
    assert (tmp_path / "a" / "b").exists()


def test_remove_note_file_nonexistent(tmp_path):
    assert remove_note_file("01NOPE0000000000000000000X", "x", root=tmp_path) is False


def test_remove_note_file_by_path(tmp_path):
    note = _make_note(topic="x/y")
    path, _ = write_note(note, root=tmp_path)
    assert remove_note_file_by_path(path, root=tmp_path) is True
    assert not path.exists()


def test_iter_markdown_files_finds_all(tmp_path):
    n1 = _make_note(id_="01AAAA0000000000000000000A", topic="a")
    n2 = _make_note(id_="01BBBB0000000000000000000B", topic="a/b")
    write_note(n1, root=tmp_path)
    write_note(n2, root=tmp_path)
    files = list(iter_markdown_files(tmp_path))
    assert len(files) == 2


def test_cleanup_empty_dirs_stops_at_root(tmp_path):
    inner = tmp_path / "a" / "b"
    inner.mkdir(parents=True)
    _cleanup_empty_dirs(inner, tmp_path)
    # root は残る
    assert tmp_path.exists()
    assert not inner.exists()


def test_parse_note_missing_frontmatter_raises(tmp_path):
    path = tmp_path / "topic" / "01ABC.md"
    path.parent.mkdir(parents=True)
    path.write_text("no frontmatter here\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_note(path, root=tmp_path)


def test_parse_note_broken_yaml_raises(tmp_path):
    path = tmp_path / "topic" / "01ABC.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\nnot yaml: : :\n  - broken\n---\n本文\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_note(path, root=tmp_path)
