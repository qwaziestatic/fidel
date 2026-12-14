"""Split articles into passages of roughly 150-300 words on sentence boundaries, each within
the embedding model's token limit.

Chunk text is the article text with only NFC and whitespace cleanup (EMBED_NORMALIZATION):
no homophone folding, no punctuation changes. That is how the dense model saw passages in
the benchmark, and it was trained on unfolded text. BM25 applies its own tokenizer
(tokenize_bm25, folding on) to the same text at indexing time.

Each chunk starts with the article title on its own line, has a stable id
"<page id>-<chunk index>" and keeps its article's URL.

Token cap: given a token counter (the embedding model's own tokenizer, special tokens
included), no chunk, title included, has more than max_tokens (default 500) tokens, so the
model (510 tokens) never truncates one. The word target still applies on top: a passage ends
at whichever limit comes first. A sentence longer than the cap is cut at word boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

from fidel.text.normalize import ETHIOPIC_CHARS, NormalizeConfig, normalize, split_sentences

MIN_WORDS = 150
MAX_WORDS = 300
MAX_TOKENS = 500  # the Amharic models read 510 tokens

TokenCounter = Callable[[str], int]

# Only NFC and whitespace: what the dense model embeds (and what is stored and shown).
EMBED_NORMALIZATION = NormalizeConfig(
    nfc=True,
    strip_zero_width=False,
    double_wordspace_to_full_stop=False,
    ascii_double_colon_to_full_stop=False,
    wordspace_to_space=False,
    fold_homophones=False,
    fold_fourth_order=False,
    collapse_whitespace=True,
    strip_punctuation=False,
    lowercase=False,
)

# Full stops that split_sentences only sees after normalize(): ፡፡ and "::" after Ethiopic.
# Cutting after them here keeps the chunk text itself unchanged.
_EXTRA_STOPS = re.compile(f"(?<=፡፡)|(?<=[{ETHIOPIC_CHARS}]::)")
# Words are separated by whitespace or by the Ethiopic wordspace ፡ (traditional texts, e.g.
# Bible chapters, use ፡ and no spaces at all).
_WORD = re.compile(r"[^\s፡]+[\s፡]*")


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page_id: int
    index: int
    title: str
    url: str
    text: str  # title, newline, passage
    n_words: int  # words in text, title included (whitespace or ፡ separates words)

    def to_dict(self) -> dict:
        return asdict(self)


def clean(text: str) -> str:
    return normalize(text, EMBED_NORMALIZATION)


def sentences(paragraph: str) -> list[str]:
    """Sentences of one paragraph, using the Step 1 splitter (text unchanged apart from NFC
    and whitespace)."""
    out = []
    for piece in _EXTRA_STOPS.split(clean(paragraph)):
        out.extend(split_sentences(piece))
    return out


def _always(_: str) -> bool:
    return True


def _pieces(sentence: str, max_words: int, fits: Callable[[str], bool]) -> list[str]:
    """Cut a sentence into pieces of at most max_words words that each fit on their own,
    at word boundaries, keeping the separators."""
    words = _WORD.findall(sentence)
    pieces = []
    for start in range(0, len(words), max_words):
        window = words[start : start + max_words]
        if fits("".join(window).strip()):
            pieces.append("".join(window).strip())
            continue
        current = ""
        for word in window:
            candidate = current + word
            if current and not fits(candidate.strip()):
                pieces.append(current.strip())
                candidate = word
            current = candidate
        if current.strip():
            pieces.append(current.strip())
    return pieces


def _render(paragraphs: list[list[str]]) -> str:
    return "\n".join(" ".join(p) for p in paragraphs if p)


def split_passages(
    text: str,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    fits: Callable[[str], bool] | None = None,
) -> list[str]:
    """Group sentences into passages of min_words..max_words words where the text allows.

    A passage ends at a paragraph end once it has min_words, or before a sentence that would
    take it past max_words or make fits(passage) false. A sentence longer than that is cut at
    word boundaries. A short last passage is merged into the one before if the result stays
    within max_words and fits. Paragraphs inside a passage are separated by a newline.
    """
    fits = fits or _always
    passages: list[str] = []
    current: list[list[str]] = []  # paragraphs -> sentences (or sentence pieces)
    count = 0

    def flush() -> None:
        nonlocal current, count
        if any(current):
            passages.append(_render(current))
        current, count = [], 0

    for paragraph in re.split(r"\n\s*\n", text):
        current.append([])
        for sentence in sentences(paragraph):
            for piece in _pieces(sentence, max_words, fits):
                n = count_words(piece)
                if count:
                    candidate = [*current[:-1], [*current[-1], piece]]
                    if count + n > max_words or not fits(_render(candidate)):
                        flush()
                        current.append([])
                current[-1].append(piece)
                count += n
        if count >= min_words:
            flush()
    flush()

    if len(passages) >= 2:
        last, before = passages[-1], passages[-2]
        merged = before + "\n" + last
        if (
            count_words(last) < min_words
            and count_words(before) + count_words(last) <= max_words
            and fits(merged)
        ):
            passages[-2:] = [merged]
    return passages


def chunk_article(
    page_id: int,
    title: str,
    url: str,
    text: str,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    count_tokens: TokenCounter | None = None,
    max_tokens: int = MAX_TOKENS,
) -> list[Chunk]:
    """Chunks of one article. With count_tokens, every chunk (title included) has at most
    max_tokens tokens."""
    title = clean(title)

    def fits(passage: str) -> bool:
        return count_tokens(f"{title}\n{passage}") <= max_tokens

    chunks = []
    passages = split_passages(text, min_words, max_words, fits if count_tokens else None)
    for index, passage in enumerate(passages):
        full = f"{title}\n{passage}"
        chunks.append(
            Chunk(f"{page_id}-{index}", page_id, index, title, url, full, count_words(full))
        )
    return chunks
