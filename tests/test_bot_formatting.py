"""Telegram HTML formatting and splitting at 4096 characters (src/fidel/bot/formatting.py)."""

import random
import re

import pytest

from fidel.bot.formatting import (
    esc,
    format_answer,
    format_unavailable,
    split_html,
    utf16_len,
    visible_text,
)

TAG = re.compile(r"<(/?)([a-z]+)[^>]*>")


def balanced(part: str) -> bool:
    stack = []
    for closing, name in TAG.findall(part):
        if closing:
            if not stack or stack.pop() != name:
                return False
        else:
            stack.append(name)
    return not stack


def no_broken_entity(part: str) -> bool:
    text = TAG.sub("", part)
    return re.search(r"&(?!(?:amp|lt|gt|quot|#x27|#\d+);)", text) is None and not re.search(
        r"<|>", text
    )


def words(text: str) -> list[str]:
    return visible_text(text).split()


def check(markup: str, limit: int) -> list[str]:
    parts = split_html(markup, limit)
    for part in parts:
        assert utf16_len(part) <= limit, part
        assert balanced(part), part
        assert no_broken_entity(part), part
    # Nothing lost or reordered (cuts fall on whitespace or between whole tokens).
    assert "".join(words("".join(parts))) == "".join(words(markup))
    return parts


def test_short_message_is_one_part():
    assert split_html("<b>ሰላም</b> ዓለም") == ["<b>ሰላም</b> ዓለም"]


def test_prefers_line_breaks():
    lines = [f"መስመር {i} " + "ቃል " * 20 for i in range(40)]
    parts = check("\n".join(lines), 500)
    assert all(p.split("\n")[-1].startswith("መስመር") or p.endswith("ቃል") for p in parts)
    assert all(part.splitlines()[0].startswith("መስመር") for part in parts)


def test_tag_open_across_a_cut_is_closed_and_reopened():
    markup = "<b>" + "ደማቅ ጽሑፍ " * 300 + "</b> መጨረሻ"
    parts = check(markup, 400)
    assert len(parts) > 5
    assert all(p.startswith("<b>") for p in parts[:-1])
    assert all(p.endswith("</b>") for p in parts[:-1])


def test_links_and_entities_are_never_cut():
    link = '<a href="https://am.wikipedia.org/wiki/x?a=1&amp;b=2">ርዕስ &amp; ሌላ</a>'
    markup = " ".join([link] * 200)
    for part in check(markup, 300):
        assert part.count("<a ") == part.count("</a>")


def test_one_very_long_word_is_cut_by_characters():
    parts = check("ሀ" * 10_000, 4096)
    assert [utf16_len(p) for p in parts] == [4096, 4096, 1808]


def test_emoji_count_as_two_utf16_units():
    parts = split_html("👍" * 3000, 4096)
    assert [utf16_len(p) for p in parts] == [4096, 1904]


def test_a_tag_longer_than_the_limit_is_an_error():
    with pytest.raises(ValueError):
        split_html('<a href="' + "x" * 100 + '">t</a>', 50)


def test_random_messages_keep_every_rule():
    rng = random.Random(20261220)
    pieces = ["ቃል", "ረጅምቃልነው" * 3, "&amp;", "&lt;", "<b>", "</b>", "<i>", "</i>", "\n", " ", "👍"]
    for _ in range(200):
        tokens, stack = [], []
        for _ in range(rng.randint(50, 600)):
            piece = rng.choice(pieces)
            if piece in ("<b>", "<i>"):
                if piece in stack:
                    continue
                stack.append(piece)
            elif piece in ("</b>", "</i>"):
                if not stack or stack[-1] != piece.replace("/", ""):
                    continue
                stack.pop()
            tokens.append(piece)
            if piece not in ("\n",) and not piece.startswith("<"):
                tokens.append(" ")
        tokens += [t.replace("<", "</") for t in reversed(stack)]
        check("".join(tokens), rng.choice([60, 200, 4096]))


def test_format_answer_escapes_and_numbers_sources():
    text = format_answer(
        {
            "answer": 'A "quoted" <i>x</i> [2]',
            "citations": [{"n": 2, "title": "T & U", "url": "javascript:alert(1)"}],
        }
    )
    assert text.startswith("A &quot;quoted&quot; &lt;i&gt;x&lt;/i&gt; [2]")
    assert "[2] T &amp; U" in text and "javascript" not in text  # no link for a non-http URL


def test_format_answer_without_citations_has_no_sources_heading():
    assert format_answer({"answer": "መልሱ በምንጮቹ ውስጥ የለም።", "citations": []}) == esc(
        "መልሱ በምንጮቹ ውስጥ የለም።"
    )


def test_unavailable_snippet_drops_title_and_is_short():
    body = {
        "message": "notice",
        "passages": [{"n": 1, "title": "ርዕስ", "url": "https://x/1", "text": "ርዕስ " + "ቃል " * 200}],
    }
    lines = format_unavailable(body).split("\n")
    assert lines[0] == "notice" and lines[3].startswith("[1] <a")
    assert lines[4].startswith("ቃል") and lines[4].endswith("…")
    assert len(lines[4]) <= 205
