"""Fuse ranked lists from several retrievers (BM25 + dense) into one ranking.

Two methods:

- :func:`rrf`: Reciprocal Rank Fusion. Each list adds ``weight / (k + rank)`` to a passage
  (rank starts at 1). Uses ranks only, so the retrievers' score scales don't matter.
  ``k = 60`` is the value from the original RRF paper (Cormack et al., 2009); it is a default,
  not tuned on our data.
- :func:`weighted_scores`: min-max normalize each list's scores to [0, 1], then take the
  weighted sum. A passage missing from a list gets 0 from that list.

Ties are broken by the order in which passages first appear (first list first), so results
are deterministic.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

Hit = tuple[Hashable, float]

DEFAULT_RRF_K = 60


def _weights(n: int, weights: Sequence[float] | None) -> Sequence[float]:
    if weights is None:
        return [1.0] * n
    if len(weights) != n:
        raise ValueError(f"{len(weights)} weights for {n} lists")
    return weights


def _ranked(scores: dict[Hashable, float], limit: int | None) -> list[Hit]:
    order = {doc: i for i, doc in enumerate(scores)}  # first appearance
    hits = sorted(scores.items(), key=lambda item: (-item[1], order[item[0]]))
    return hits[:limit] if limit is not None else hits


def rrf(
    rankings: Sequence[Sequence[Hashable]],
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[Hit]:
    """Reciprocal Rank Fusion of ranked id lists (best first). Returns (id, score), best first."""
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[Hashable, float] = {}
    for ranking, weight in zip(rankings, _weights(len(rankings), weights), strict=True):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)
    return _ranked(scores, limit)


def weighted_scores(
    results: Sequence[Sequence[Hit]],
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[Hit]:
    """Weighted sum of min-max normalized scores. ``results`` holds (id, score) lists."""
    scores: dict[Hashable, float] = {}
    for hits, weight in zip(results, _weights(len(results), weights), strict=True):
        if not hits:
            continue
        values = [score for _, score in hits]
        low, high = min(values), max(values)
        for doc, score in hits:
            normalized = (score - low) / (high - low) if high > low else 1.0
            scores[doc] = scores.get(doc, 0.0) + weight * normalized
    return _ranked(scores, limit)
