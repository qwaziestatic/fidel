"""Telegram HTML for the bot's replies, and splitting long replies at 4096 characters.

Everything that comes from the API (answers, passages, titles, URLs, messages) is escaped with
html.escape before it goes into a reply, so text like "a < b & c" can never break the markup or
inject a tag. Source links are numbered like the answer's [n] citations.

split_html cuts a long reply into messages of at most 4096 characters (counted in UTF-16 code
units, as Telegram counts them, and before entity parsing, which can only shorten the text).
It cuts between tags and entities, never inside one, prefers a line break, then a space, and
closes the tags still open at a cut and reopens them at the start of the next message.
"""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import urlsplit

from fidel.bot import messages

TELEGRAM_LIMIT = 4096
SNIPPET_CHARS = 200

# A tag, an entity, a line break, a run of other whitespace, a word, or a stray < or &.
_TOKEN = re.compile(
    r"<[^<>]*>|&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);|\n|[^\S\n]+|[^<&\s]+|[<&]",
)
_TAG_NAME = re.compile(r"^</?\s*([a-zA-Z][a-zA-Z0-9-]*)")


def esc(text: Any) -> str:
    """Escape text for Telegram HTML (also quotes, so it is safe in an attribute)."""
    return html.escape(str(text), quote=True)


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _link(title: str, url: str) -> str:
    """A link to the source article; just the title when the URL is not http(s)."""
    if urlsplit(url).scheme in ("http", "https"):
        return f'<a href="{esc(url)}">{esc(title)}</a>'
    return esc(title)


def _snippet(passage: dict[str, Any]) -> str:
    """The passage text without its leading title, cut at a word near SNIPPET_CHARS."""
    text, title = " ".join(str(passage.get("text", "")).split()), str(passage.get("title", ""))
    if title and text.startswith(title):
        text = text[len(title) :].lstrip()
    if len(text) > SNIPPET_CHARS:
        cut = text.rfind(" ", 0, SNIPPET_CHARS)
        text = text[: cut if cut > SNIPPET_CHARS // 2 else SNIPPET_CHARS].rstrip() + " …"
    return text


def format_answer(body: dict[str, Any]) -> str:
    """An /ask reply with status ok: the answer, then the cited sources as [n] links."""
    lines = [esc(body.get("answer") or "")]
    citations = sorted(body.get("citations") or [], key=lambda c: c.get("n", 0))
    if citations:
        lines += ["", f"<b>{esc(messages.SOURCES)}</b>"]
        lines += [f"[{int(c['n'])}] {_link(c['title'], c['url'])}" for c in citations]
    return "\n".join(lines)


def format_unavailable(body: dict[str, Any]) -> str:
    """An /ask reply with status unavailable: the Amharic notice, then every passage searched."""
    lines = [esc(body.get("message") or messages.UNAVAILABLE)]
    passages = body.get("passages") or []
    if passages:
        lines += ["", f"<b>{esc(messages.SEARCHED)}</b>"]
        for p in passages:
            lines.append(f"[{int(p['n'])}] {_link(p['title'], p['url'])}")
            snippet = _snippet(p)
            if snippet:
                lines.append(esc(snippet))
    return "\n".join(lines)


# ---------------------------------------------------------------------- splitting


def _apply(stack: list[tuple[str, str]], token: str) -> list[tuple[str, str]]:
    """The open-tag stack after `token`: (name, opening tag) pairs, outermost first."""
    if not token.startswith("<") or len(token) < 3:
        return stack
    match = _TAG_NAME.match(token)
    if match is None:
        return stack
    name = match.group(1).lower()
    if token.startswith("</"):
        for i in range(len(stack) - 1, -1, -1):
            if stack[i][0] == name:
                return stack[:i] + stack[i + 1 :]
        return stack
    return [*stack, (name, token)]


def _closing(stack: list[tuple[str, str]]) -> str:
    return "".join(f"</{name}>" for name, _ in reversed(stack))


def _opening(stack: list[tuple[str, str]]) -> str:
    return "".join(tag for _, tag in stack)


def _split_word(word: str, room: int) -> tuple[str, str]:
    """The longest head of `word` that fits in `room` UTF-16 units (at least one character)."""
    used, end = 0, 0
    for i, ch in enumerate(word):
        size = utf16_len(ch)
        if used + size > room and i > 0:
            break
        used, end = used + size, i + 1
    return word[:end], word[end:]


def visible_text(markup: str) -> str:
    """What the reader sees: tags removed, entities decoded."""
    return html.unescape(re.sub(r"<[^<>]*>", "", markup))


def split_html(markup: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Cut Telegram HTML into messages of at most `limit` UTF-16 units (see module docstring)."""
    tokens = _TOKEN.findall(markup)
    if "".join(tokens) != markup:  # cannot happen: every character matches some branch
        raise ValueError("could not tokenize the message")
    parts: list[str] = []
    stack: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        # Start a message: skip whitespace at the cut, reopen the tags still open.
        while i < len(tokens) and tokens[i].isspace():
            i += 1
        if i == len(tokens):
            break
        prefix = _opening(stack)
        items, size = [prefix], utf16_len(prefix)
        # Best places to cut so far: (token index after the cut, stack there, items, size).
        after_newline = after_space = None
        j, overflow = i, False
        while j < len(tokens):
            token = tokens[j]
            new_stack = _apply(stack, token)
            need = size + utf16_len(token) + utf16_len(_closing(new_stack))
            if need > limit:
                room = limit - size - utf16_len(_closing(new_stack))
                is_word = not token.startswith("<") and not token.isspace()
                nowhere_to_cut = after_space is None and after_newline is None
                if is_word and len(token) > 1 and room > 0 and nowhere_to_cut:
                    # One long word with nowhere better to cut: split the word itself.
                    head, tail = _split_word(token, room)
                    if tail:
                        tokens[j : j + 1] = [head, tail]
                        continue
                overflow = True
                break
            items.append(token)
            size += utf16_len(token)
            stack = new_stack
            j += 1
            if token == "\n":
                after_newline = (j, list(stack), len(items), size)
            elif token.isspace():
                after_space = (j, list(stack), len(items), size)
        if not overflow:
            parts.append("".join(items) + _closing(stack))
            break
        cut = None
        if after_newline is not None and after_newline[3] >= limit // 2:
            cut = after_newline
        elif after_space is not None:
            cut = after_space
        elif after_newline is not None:
            cut = after_newline
        if cut is None:
            if j == i:
                raise ValueError("a single tag is longer than the message limit")
            cut = (j, list(stack), len(items), size)
        j, stack, n_items, _ = cut
        parts.append("".join(items[:n_items]) + _closing(stack))
        i = j
    return [p.strip() for p in parts if visible_text(p).strip()]
