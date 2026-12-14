"""Search the Wikipedia corpus: search(query, k, mode) with mode bm25, dense or hybrid.

- bm25: the BM25 index in data/index/wiki-bm25/ (tokenize_bm25, homophone folding on).
- dense: cosine nearest neighbours in Postgres (pgvector HNSW), restricted to embeddings from
  the configured model and dimension. The query gets the same NFC + whitespace cleanup as
  the chunks, no prefix.
- hybrid: both, each taking its top CANDIDATES, fused. Default fusion is "weighted" (min-max
  normalized scores, 0.5 / 0.5): on the benchmark it beat dense alone significantly
  (MRR@10 +0.030), while RRF did not (+0.005, p = 0.25). "rrf" (k = 60) stays selectable.

Every result carries its article URL: the text is CC BY-SA 4.0 and must be attributed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from fidel.retrieval.hybrid import DEFAULT_RRF_K, rrf, weighted_scores

MODES = ("bm25", "dense", "hybrid")
FUSIONS = ("weighted", "rrf")
DEFAULT_FUSION = "weighted"
DEFAULT_WEIGHTS = (0.5, 0.5)  # (bm25, dense); not tuned
CANDIDATES = 100  # per retriever before fusion, as in the benchmark

Ranked = list[tuple[str, float]]  # (chunk_id, score), best first


@dataclass
class SearchResult:
    chunk_id: str
    title: str
    url: str
    text: str
    score: float
    scores: dict[str, float] = field(default_factory=dict)  # each retriever's own score


@dataclass
class Searcher:
    """Wires the retrievers together. Pass bm25 / dense / fetch to test without a database."""

    bm25: Callable[[str, int], Ranked] | None = None
    dense: Callable[[str, int], Ranked] | None = None
    fetch: Callable[[Sequence[str]], dict[str, dict]] | None = None
    candidates: int = CANDIDATES
    fusion: str = DEFAULT_FUSION
    weights: tuple[float, float] = DEFAULT_WEIGHTS
    rrf_k: int = DEFAULT_RRF_K

    def search(
        self, query: str, k: int = 10, mode: str = "hybrid", fusion: str | None = None
    ) -> list[SearchResult]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        fusion = fusion or self.fusion
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, not {fusion!r}")
        if k < 1 or not query.strip():
            return []

        lists: dict[str, Ranked] = {}
        n = k if mode != "hybrid" else max(k, self.candidates)
        if mode in ("bm25", "hybrid"):
            lists["bm25"] = self._backend("bm25")(query, n)
        if mode in ("dense", "hybrid"):
            lists["dense"] = self._backend("dense")(query, n)

        if mode == "hybrid":
            ranked = [lists["bm25"], lists["dense"]]
            if fusion == "weighted":
                fused = weighted_scores(ranked, weights=self.weights, limit=k)
            else:
                ids = [[cid for cid, _ in r] for r in ranked]
                fused = rrf(ids, k=self.rrf_k, weights=self.weights, limit=k)
        else:
            fused = lists[mode][:k]

        own = {name: dict(r) for name, r in lists.items()}
        rows = self._backend("fetch")([cid for cid, _ in fused])
        results = []
        for cid, score in fused:
            row = rows.get(cid)
            if row is None:  # e.g. BM25 index older than the database
                continue
            results.append(
                SearchResult(
                    chunk_id=cid,
                    title=row["title"],
                    url=row["url"],
                    text=row["text"],
                    score=float(score),
                    scores={name: s[cid] for name, s in own.items() if cid in s},
                )
            )
        return results

    def _backend(self, name: str):
        backend = getattr(self, name)
        if backend is None:
            raise RuntimeError(f"no {name} backend configured")
        return backend


# --------------------------------------------------------------------------- real backends


class Bm25Backend:
    def __init__(self, directory=None):
        import json

        from fidel.ingest.corpus import BM25_DIR
        from fidel.retrieval.bm25 import BM25Index

        directory = directory or BM25_DIR
        if not (directory / "chunk_ids.json").exists():
            raise FileNotFoundError(f"no BM25 index in {directory}: run scripts/index_wiki.py")
        self.index = BM25Index.load(directory)
        self.ids = json.loads((directory / "chunk_ids.json").read_text(encoding="utf-8"))

    def __call__(self, query: str, n: int) -> Ranked:
        from fidel.retrieval.bm25 import NO_HIT

        indices, scores = self.index.search([query], n)
        return [
            (self.ids[i], float(s))
            for i, s in zip(indices[0], scores[0], strict=True)
            if i != NO_HIT
        ]


class DenseBackend:
    """Query embedding + pgvector search, for the newest embedding_models row matching the
    configured model and dimension that has embeddings."""

    def __init__(self, conn, model: str, dim: int, device: str = "cpu"):
        from fidel.retrieval.dense import load_model

        row = conn.execute(
            """
            SELECT m.id, m.revision, m.max_seq_length FROM embedding_models m
            WHERE m.model = %s AND m.dim = %s
              AND EXISTS (SELECT 1 FROM chunks c WHERE c.embedding_model_id = m.id)
            ORDER BY m.id DESC LIMIT 1
            """,
            (model, dim),
        ).fetchone()
        if row is None:
            raise LookupError(f"no chunks embedded with {model} at dim {dim}")
        self.conn, self.dim = conn, dim
        self.model_id, revision, max_seq_length = row
        self.model = load_model(model, revision, max_seq_length, device)

    def __call__(self, query: str, n: int) -> Ranked:
        from fidel.ingest.chunk import clean
        from fidel.retrieval.dense import encode, truncate

        vector = truncate(encode(self.model, [clean(query)]), self.dim)[0]
        with self.conn.transaction():
            self.conn.execute(f"SET LOCAL hnsw.ef_search = {max(40, int(n))}")
            rows = self.conn.execute(
                """
                SELECT chunk_id, 1 - (embedding <=> %s) AS score FROM chunks
                WHERE embedding_model_id = %s
                ORDER BY embedding <=> %s LIMIT %s
                """,
                (vector, self.model_id, vector, n),
            ).fetchall()
        return [(cid, float(score)) for cid, score in rows]


def fetch_chunks(conn) -> Callable[[Sequence[str]], dict[str, dict]]:
    def fetch(chunk_ids: Sequence[str]) -> dict[str, dict]:
        rows = conn.execute(
            """
            SELECT c.chunk_id, d.title, d.url, c.text FROM chunks c
            JOIN documents d USING (page_id) WHERE c.chunk_id = ANY(%s)
            """,
            (list(chunk_ids),),
        ).fetchall()
        return {cid: {"title": t, "url": u, "text": x} for cid, t, u, x in rows}

    return fetch


_default: Searcher | None = None


def default_searcher() -> Searcher:
    """A Searcher over the configured database, BM25 index and model (created once)."""
    global _default
    if _default is None:
        from fidel import settings
        from fidel.db import connect

        conn = connect(autocommit=True)
        _default = Searcher(
            bm25=Bm25Backend(),
            dense=DenseBackend(conn, settings.embed_model(), settings.embed_dim()),
            fetch=fetch_chunks(conn),
        )
    return _default


def search(
    query: str, k: int = 10, mode: str = "hybrid", fusion: str | None = None
) -> list[SearchResult]:
    """Top-k chunks for a query, with scores and source URLs. mode: bm25, dense or hybrid;
    fusion (hybrid only): weighted (default) or rrf."""
    return default_searcher().search(query, k=k, mode=mode, fusion=fusion)
