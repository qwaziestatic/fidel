"""Amharic text normalization, used everywhere: indexing, queries and evaluation.

Every transformation has its own flag in :class:`NormalizeConfig`, so each one can be switched
off and its effect measured. The default config is :data:`DEFAULT`.

Text-level steps, applied by :func:`normalize` in this order:

1. ``nfc``: Unicode NFC.
2. ``strip_zero_width``: drop zero-width characters (ZWSP, ZWNJ, ZWJ, BOM, soft hyphen) that
   web text often hides inside words.
3. ``double_wordspace_to_full_stop``: ``፡፡`` (two Ethiopic wordspaces) is widely typed instead
   of ``።``; turn it into ``።`` before step 5 would turn it into spaces and lose the sentence end.
4. ``ascii_double_colon_to_full_stop``: ASCII ``::`` directly after an Ethiopic character
   (``ነው::``) is another common stand-in for ``።``. Elsewhere (``std::vector``, ``ነው ::``) it
   is left alone.
5. ``wordspace_to_space``: ``፡`` (U+1361, Ethiopic wordspace) becomes a space.
6. ``fold_homophones`` (on): map the redundant letter series onto one canonical series, across
   all seven vowel orders: ሐ and ኀ → ሀ, ሠ → ሰ, ዐ → አ, ፀ → ጸ; plus ሗ → ኋ, ኇ → ሇ, ሧ → ሷ.
   See :data:`HOMOPHONE_MAP`.
7. ``fold_fourth_order`` (off): ሃ → ሀ and ኣ → አ. See :data:`FOURTH_ORDER_MAP`.
8. ``collapse_whitespace``: runs of whitespace become one space; ends are stripped.

Token-level steps, applied only by :func:`tokenize_bm25`:

9. ``strip_punctuation``: Ethiopic punctuation (``፠ ። ፣ ፤ ፥ ፦ ፧ ፨``) and every Unicode
   punctuation character (category P*) become spaces.
10. ``lowercase``: lowercase Latin text (Ethiopic has no case, so it is unaffected).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --------------------------------------------------------------------------- letter folding

#: (source series, canonical series): the first code point of each series. The seven vowel
#: orders (ä u i a e ə o) are the code points at offsets 0..6 from it.
HOMOPHONE_SERIES: tuple[tuple[int, int], ...] = (
    (0x1210, 0x1200),  # ሐ HHA -> ሀ HA
    (0x1280, 0x1200),  # ኀ XA -> ሀ HA
    (0x1220, 0x1230),  # ሠ SZA -> ሰ SA
    (0x12D0, 0x12A0),  # ዐ PHARYNGEAL A -> አ GLOTTAL A
    (0x1340, 0x1338),  # ፀ TZA -> ጸ TSA
)
VOWEL_ORDERS = 7

#: Eighth-slot letters, folded one by one (checked by a native speaker).
HOMOPHONE_EXTRA: tuple[tuple[str, str], ...] = (
    ("ኇ", "ሇ"),  # ኇ XOA -> ሇ HOA
    ("ሧ", "ሷ"),  # ሧ SZWA -> ሷ SWA
    ("ሗ", "ኋ"),  # ሗ HHWA -> ኋ XWAA: same "hwa" sound; ኋ is the standard spelling (በኋላ)
)

#: Letters of the folded series left as they are on purpose: ፇ TZOA and the labialized
#: ኈ ኊ ኋ ኌ ኍ (XWA ... XWE), which have no twin in the canonical series.
HOMOPHONE_UNMAPPED: tuple[str, ...] = ("ፇ", "ኈ", "ኊ", "ኋ", "ኌ", "ኍ")


def _build_homophone_map() -> dict[str, str]:
    mapping = {}
    for src, dst in HOMOPHONE_SERIES:
        for order in range(VOWEL_ORDERS):
            mapping[chr(src + order)] = chr(dst + order)
    mapping.update(HOMOPHONE_EXTRA)
    return mapping


#: Character -> canonical character, for every folded letter.
HOMOPHONE_MAP: dict[str, str] = _build_homophone_map()

#: Optional fourth-order folding: ሃ (HAA) -> ሀ (HA) and ኣ (GLOTTAL AA) -> አ (GLOTTAL A).
FOURTH_ORDER_MAP: dict[str, str] = {"ሃ": "ሀ", "ኣ": "አ"}

# --------------------------------------------------------------------------- punctuation

WORDSPACE = "፡"  # ፡
FULL_STOP = "።"  # ።
#: Ethiopic punctuation: ፠ section mark, ። full stop, ፣ comma, ፤ semicolon, ፥ colon,
#: ፦ preface colon, ፧ question mark, ፨ paragraph separator.
ETHIOPIC_PUNCTUATION = "፠።፣፤፥፦፧፨"
#: Marks that end a sentence. "." is left out on purpose: Amharic abbreviations such as ዓ.ም.
#: use it inside sentences.
SENTENCE_END = "።፧?!"

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿­"))
_WHITESPACE_RE = re.compile(r"\s+")
_DOUBLE_WORDSPACE_RE = re.compile(f"{WORDSPACE}\\s*{WORDSPACE}")
#: Every Ethiopic block: Ethiopic, Supplement, Extended, Extended-A, Extended-B.
ETHIOPIC_CHARS = "ሀ-᎟ⶀ-⷟꬀-꬯\U0001e7e0-\U0001e7ff"
# A whole run of two or more colons becomes one ።, so the result is idempotent ("ሀ::::" must not
# become "ሀ።::", which a second pass would change again).
_ASCII_DOUBLE_COLON_RE = re.compile(f"(?<=[{ETHIOPIC_CHARS}])::+")
# A sentence: text up to and including one or more end marks, plus any closing quotes or
# brackets right after them. The last sentence may have no end mark.
_SENTENCE_RE = re.compile(f"[^{SENTENCE_END}]+(?:[{SENTENCE_END}]+[\"'»”’)\\]]*|$)")


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class NormalizeConfig:
    """One flag per transformation. See the module docstring for the order they run in."""

    nfc: bool = True
    strip_zero_width: bool = True
    double_wordspace_to_full_stop: bool = True
    ascii_double_colon_to_full_stop: bool = True
    wordspace_to_space: bool = True
    fold_homophones: bool = True
    fold_fourth_order: bool = False
    collapse_whitespace: bool = True
    # Used only by tokenize_bm25:
    strip_punctuation: bool = True
    lowercase: bool = True


DEFAULT = NormalizeConfig()

_TABLES: dict[tuple[bool, bool], dict[int, str]] = {}


def _fold_table(homophones: bool, fourth_order: bool) -> dict[int, str]:
    """One str.translate table for the chosen folds, composed so a single pass is enough."""
    key = (homophones, fourth_order)
    if key not in _TABLES:
        mapping = dict(HOMOPHONE_MAP) if homophones else {}
        if fourth_order:
            mapping = {src: FOURTH_ORDER_MAP.get(dst, dst) for src, dst in mapping.items()}
            mapping.update(FOURTH_ORDER_MAP)
        _TABLES[key] = {ord(src): dst for src, dst in mapping.items()}
    return _TABLES[key]


# --------------------------------------------------------------------------- public API


def normalize(text: str, config: NormalizeConfig = DEFAULT) -> str:
    """Normalize Amharic (or mixed) text. Idempotent: normalize(normalize(t)) == normalize(t).

    Punctuation and case are kept; only :func:`tokenize_bm25` removes them.
    """
    if config.nfc:
        text = unicodedata.normalize("NFC", text)
    if config.strip_zero_width:
        text = text.translate(_ZERO_WIDTH)
    if config.double_wordspace_to_full_stop:
        text = _DOUBLE_WORDSPACE_RE.sub(FULL_STOP, text)
    if config.ascii_double_colon_to_full_stop:
        text = _ASCII_DOUBLE_COLON_RE.sub(FULL_STOP, text)
    if config.wordspace_to_space:
        text = text.replace(WORDSPACE, " ")
    if config.fold_homophones or config.fold_fourth_order:
        text = text.translate(_fold_table(config.fold_homophones, config.fold_fourth_order))
    if config.collapse_whitespace:
        text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on ። ፧ ? and !, keeping each mark with its sentence.

    Runs of marks (``?!``) and closing quotes or brackets right after a mark stay with the
    sentence. Whitespace around each sentence is stripped and empty pieces are dropped.
    Run :func:`normalize` first so that ``፡፡`` counts as a full stop.
    """
    return [s for s in (m.group().strip() for m in _SENTENCE_RE.finditer(text)) if s]


def _is_punctuation(char: str) -> bool:
    return char in ETHIOPIC_PUNCTUATION or unicodedata.category(char).startswith("P")


def tokenize_bm25(text: str, config: NormalizeConfig = DEFAULT) -> list[str]:
    """Tokenize for BM25: normalize, strip punctuation, lowercase Latin text, split on whitespace.

    Ethiopic numerals (፩ ፪ ፫ ... U+1369-U+137C) are left as they are: they are not
    converted to Arabic digits, so "፲፱፻" and "1900" are different tokens.
    """
    text = normalize(text, config)
    if config.strip_punctuation:
        text = "".join(" " if _is_punctuation(c) else c for c in text)
    if config.lowercase:
        text = text.lower()
    return text.split()
