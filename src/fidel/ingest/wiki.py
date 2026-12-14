"""Turn Amharic Wikipedia wikitext into clean article text.

Dropped: redirects (the dump marks them), disambiguation pages (template መንታ and the usual
English names), templates (infoboxes, navboxes, citations), tables, <ref> and other invisible
tags, file/image and category links, interlanguage links, comments, and whole reference /
"see also" / external-link sections. Kept: prose, lists and section headings, as paragraphs.

Names of templates and sections come from a survey of the 2026-12-01 dump (most frequent
templates and headings in the main namespace).
"""

from __future__ import annotations

import contextlib
import html
import re
import unicodedata
from urllib.parse import quote

import mwparserfromhell
from mwparserfromhell.nodes import Comment, ExternalLink, Heading, Template

BASE_URL = "https://am.wikipedia.org/wiki/"

DISAMBIGUATION_TEMPLATES = {"መንታ", "disambig", "disambiguation", "dab", "geodis", "hndis"}

# Headings (compared after strip_code, NFC and whitespace collapse) whose whole section is
# dropped: references, sources, bibliographies, "see also" and link lists.
DROP_SECTIONS = {
    # references / sources
    "ማጣቀሻ",
    "ማጣቀሻዎች",
    "ማጣቀሻወች",
    "ማመዛገቢያ",
    "ዋቢ",
    "ዋቢዎች",
    "ዋቢ ምንጭ",
    "ዋቢ ምንጮች",
    "ዋቢ መጽሐፍት",
    "ምንጭ",
    "ምንጮች",
    "references",
    "notes",
    "sources",
    "bibliography",
    "further reading",
    # see also / links
    "ይዩ",
    "ደግሞ ይዩ",
    "በተጨማሪ ይዩ",
    "በተጨማሪም ይዩ",
    "በተጨማሪም ተመልከት",
    "ተመልከት",
    "አገናኞች",
    "የውጭ አገናኞች",
    "የውጭ መያያዣ",
    "የውጭ መያያዣዎች",
    "see also",
    "external links",
}

FILE_NAMESPACES = {"ስዕል", "ፋይል", "file", "image", "media"}
CATEGORY_NAMESPACES = {"መደብ", "category"}
# Tags whose contents are never article prose.
DROP_TAGS = {
    "ref",
    "references",
    "table",
    "gallery",
    "math",
    "chem",
    "score",
    "timeline",
    "graph",
    "mapframe",
    "maplink",
    "syntaxhighlight",
    "source",
    "pre",
    "templatedata",
    "imagemap",
}
INTERWIKI = re.compile(r"^:?[a-z]{2,3}(-[a-z]+)*\s*:")
MAGIC_WORD = re.compile(r"__[A-Z]+__")
HEADING_MARK = "\x01"
MAIN_PAGE = "ዋናው ገጽ"  # the wiki's front page sits in the main namespace; it is not an article

# Leftovers of wikitext that is broken in the source (an infobox without its closing braces,
# a link without "]]", an unbalanced <div>), which the parser keeps as plain text.
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]*)?/?>")
# Known tags whose ">" is missing: drop to the end of the line (e.g. "<ref" swallowing its text).
_UNCLOSED_TAG = re.compile(
    r"</?(?:br|ref|references|tr|td|th|table|span|div|small|big|center|sup|sub|font|p|i|b|u|s)"
    r"(?![a-zA-Z])[^>]*$",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://\S+")
_MARKUP_LINE = re.compile(r"^\s*(?:\{\{|\}\}|\{\||\|\}|\||!)")  # template/table syntax lines
_HEADING_LINE = re.compile(r"^=+\s*(.*?)\s*=*$")


def article_url(title: str) -> str:
    return BASE_URL + quote(title.replace(" ", "_"), safe="")


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _name(node: Template) -> str:
    name = _plain(str(node.name)).lower()
    return name.removeprefix("template:").removeprefix("መለጠፊያ:").strip()


def _namespace(title: str) -> str:
    if ":" not in title:
        return ""
    return _plain(title.lstrip(":").split(":", 1)[0]).lower()


def tidy_line(line: str) -> str:
    """Strip markup that survived parsing from one line of text; "" if nothing is left."""
    if _MARKUP_LINE.match(line):
        return ""
    line = _UNCLOSED_TAG.sub(" ", _HTML_TAG.sub(" ", line))
    line = html.unescape(line).replace("\u00a0", " ")
    line = _URL.sub(" ", line)
    line = re.sub(r"\{\{.*", " ", line)  # a template opened and never closed
    line = re.sub(r"'{2,}", "", line)  # bold / italic marks
    line = line.replace("[[", "").replace("]]", "").replace("}}", " ")
    heading = _HEADING_LINE.match(line.strip())
    if heading and line.strip().startswith("=="):
        line = heading.group(1)
    line = re.sub(r"={2,}", " ", line)  # headings written mid-line in the source
    line = _plain(line.lstrip("*#:; "))
    return "" if not line.strip("=-_ ") else line


def heading_text(node: Heading) -> str:
    return _plain(node.title.strip_code())


def is_disambiguation(wikitext: str) -> bool:
    code = mwparserfromhell.parse(wikitext)
    return any(_name(t) in DISAMBIGUATION_TEMPLATES for t in code.filter_templates())


_CATEGORY_LINK = re.compile(r"\[\[\s*(?:መደብ|[Cc]ategory)\s*:\s*([^\]|\n]+)")


def categories(wikitext: str) -> list[str]:
    """Category names linked in the page source ([[መደብ:...]] or [[Category:...]]), in order,
    without duplicates. Categories added by templates are not visible here; names that are
    unexpanded magic words such as {{PAGENAME}} are skipped."""
    seen: dict[str, None] = {}
    for raw in _CATEGORY_LINK.findall(wikitext):
        name = _plain(raw).replace("_", " ")
        if name and "{{" not in name:
            seen.setdefault(name, None)
    return list(seen)


def _drop(code, node) -> None:
    with contextlib.suppress(ValueError):  # already gone with an enclosing node
        code.remove(node)


def clean_wikitext(wikitext: str) -> str:
    """Plain article text: paragraphs separated by a blank line."""
    code = mwparserfromhell.parse(wikitext)

    # 1. Whole sections we don't want (heading through the next heading of the same level).
    dropping_level = None
    for node in list(code.nodes):
        if isinstance(node, Heading):
            if dropping_level is not None and node.level <= dropping_level:
                dropping_level = None
            if dropping_level is None and heading_text(node).lower() in DROP_SECTIONS:
                dropping_level = node.level
        if dropping_level is not None:
            code.remove(node)

    # 2. Nodes that are never prose, at any depth.
    for node in code.filter(recursive=True, forcetype=(Template, Comment)):
        _drop(code, node)
    for node in code.filter_tags(recursive=True):
        if str(node.tag).strip().lower() in DROP_TAGS:
            _drop(code, node)
    for node in code.filter_wikilinks(recursive=True):
        title = str(node.title)
        ns = _namespace(title)
        if ns in FILE_NAMESPACES or ns in CATEGORY_NAMESPACES or INTERWIKI.match(title):
            _drop(code, node)
    for node in code.filter(recursive=True, forcetype=ExternalLink):
        if node.title is None:  # a bare URL: no text to keep
            _drop(code, node)

    # 3. Plain text; each heading becomes its own paragraph, marked with its level so empty
    #    sections can go.
    for node in code.filter_headings(recursive=False):
        code.replace(node, f"\n\n{HEADING_MARK}{node.level}{HEADING_MARK}{heading_text(node)}\n\n")
    text = MAGIC_WORD.sub("", code.strip_code(normalize=True, collapse=False))

    blocks: list[tuple[int, str]] = []  # (heading level, or 0 for content; text)
    for block in re.split(r"\n\s*\n", text):
        level = 0
        marked = re.match(f"\\s*{HEADING_MARK}(\\d){HEADING_MARK}", block)
        if marked:
            level, block = int(marked.group(1)), block[marked.end() :]
        lines = [tidy_line(line) for line in block.replace(HEADING_MARK, "").split("\n")]
        lines = [line for line in lines if line]
        if lines:
            blocks.append((level, "\n".join(lines)))
    return "\n\n".join(text for i, (_, text) in enumerate(blocks) if has_content(blocks, i))


def has_content(blocks: list[tuple[int, str]], i: int) -> bool:
    """Content blocks always count. A heading counts if content appears before the next
    heading of the same or a higher level (a subheading with content keeps its parent)."""
    level = blocks[i][0]
    if level == 0:
        return True
    for next_level, _ in blocks[i + 1 :]:
        if next_level == 0:
            return True
        if next_level <= level:
            return False
    return False
