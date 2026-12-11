"""Amharic text processing."""

from fidel.text.normalize import (
    DEFAULT,
    NormalizeConfig,
    normalize,
    split_sentences,
    tokenize_bm25,
)

__all__ = ["DEFAULT", "NormalizeConfig", "normalize", "split_sentences", "tokenize_bm25"]
