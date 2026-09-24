from kakolog.cleaner import clean_text, is_trivial


class TestCleanText:
    def test_removes_system_reminder(self):
        text = "hello <system-reminder>noise</system-reminder> world"
        assert clean_text(text) == "hello  world"

    def test_removes_noise_lines(self):
        text = "line1\nFull transcript available at: /foo\nline2"
        result = clean_text(text)
        assert "Full transcript" not in result
        assert "line1" in result
        assert "line2" in result

    def test_collapses_blank_lines(self):
        text = "a\n\n\n\n\nb"
        assert clean_text(text) == "a\n\nb"

    def test_strips_whitespace(self):
        assert clean_text("  hello  ") == "hello"

    def test_removes_self_closing_tags(self):
        text = "before <system-reminder foo/> after"
        assert clean_text(text) == "before  after"


class TestIsTrivial:
    def test_trivial_inputs(self):
        assert is_trivial("y") is True
        assert is_trivial("はい") is True
        assert is_trivial("OK") is True
        assert is_trivial("  続けて  ") is True

    def test_non_trivial(self):
        assert is_trivial("Pythonの質問") is False
        assert is_trivial("") is False


class TestToChunks:
    def test_one_pair_one_chunk(self):
        from kakolog.chunker import to_chunks
        from kakolog.models import ConversationPair

        pairs = [
            ConversationPair(
                user_turn="短い質問だけど内容のあるもの",
                agent_turn="こちらは十分な長さのある回答本文です。merge されずに独立チャンクになります。",
            ),
            ConversationPair(
                user_turn="OK",  # 相槌はフィルタされる
                agent_turn="了解",
            ),
            ConversationPair(
                user_turn="次の質問です。FTS5のtrigramについて",
                agent_turn="trigram tokenizerは3文字単位で部分一致検索ができます。",
            ),
        ]
        chunks = to_chunks(pairs)
        # merge されず 1ペア=1チャンク (相槌ペアは除外)
        assert len(chunks) == 2
        assert chunks[0].content == (
            f"U: {pairs[0].user_turn}\nA: {pairs[0].agent_turn}"
        )
        assert chunks[1].user_turn == pairs[2].user_turn
