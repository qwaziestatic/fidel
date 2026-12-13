"""BM25 index over Fidel's tokenizer (bm25s, Lucene variant)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import bm25s
import numpy as np

from fidel.text.normalize import DEFAULT, NormalizeConfig, tokenize_bm25

#: Marks an empty slot in search results: fewer than k passages share a token with the query.
NO_HIT = -1


class BM25Index:
    """BM25 over a list of passages. Passage i of ``build(texts)`` has index i."""

    def __init__(self, retriever: bm25s.BM25, config: NormalizeConfig):
        self.retriever = retriever
        self.config = config

    @classmethod
    def build(
        cls,
        texts: list[str],
        config: NormalizeConfig = DEFAULT,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        retriever = bm25s.BM25(k1=k1, b=b, method="lucene")
        retriever.index([tokenize_bm25(text, config) for text in texts], show_progress=False)
        return cls(retriever, config)

    @property
    def size(self) -> int:
        return int(self.retriever.scores["num_docs"])

    @property
    def vocabulary_size(self) -> int:
        return len(self.retriever.vocab_dict)

    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k passage indices and scores per query, best first.

        Passages with score 0 (no shared token) are not real matches: their index is
        :data:`NO_HIT`, so they never count as found or get fused into a hybrid ranking.
        """
        tokens = [tokenize_bm25(query, self.config) for query in queries]
        indices, scores = self.retriever.retrieve(
            tokens, k=min(k, self.size), show_progress=False, n_threads=0
        )
        indices = np.where(scores > 0, indices, NO_HIT)
        return indices, scores

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(directory))
        (directory / "normalize_config.json").write_text(
            json.dumps(dataclasses.asdict(self.config), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        config = NormalizeConfig(
            **json.loads((directory / "normalize_config.json").read_text(encoding="utf-8"))
        )
        return cls(bm25s.BM25.load(str(directory)), config)
