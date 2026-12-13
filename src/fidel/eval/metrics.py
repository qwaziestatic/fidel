"""Ranking metrics: MRR@k, nDCG@k and Recall@k with binary relevance.

The definitions match sentence-transformers' ``InformationRetrievalEvaluator``, which produced
the published Amharic numbers we compare against:

- MRR@k: 1 / rank of the first relevant passage in the top k, or 0 if none.
- nDCG@k: DCG = sum over the top k of rel_i / log2(i + 1) (rank i starting at 1); divided by
  the DCG of an ideal ranking with min(|relevant|, k) relevant passages on top.
- Recall@k: share of the query's relevant passages found in the top k.

Each metric is averaged over all queries in ``qrels``. A query with no ranking scores 0.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence

Ranking = Sequence[Hashable]
Relevant = Iterable[Hashable]

#: The metrics reported everywhere in this repo, in table order.
DEFAULT_METRICS = ("mrr@10", "ndcg@10", "recall@10", "recall@50", "recall@100")


def mrr_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    relevant = set(relevant)
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranking[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def recall_at_k(ranking: Ranking, relevant: Relevant, k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


_FUNCTIONS = {"mrr": mrr_at_k, "ndcg": ndcg_at_k, "recall": recall_at_k}


def evaluate(
    run: Mapping[Hashable, Ranking],
    qrels: Mapping[Hashable, Relevant],
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> dict[str, float]:
    """Average each metric over every query in ``qrels``.

    ``run`` maps query id -> ranked passage ids (best first); ``qrels`` maps query id -> the ids
    of its relevant passages. ``metrics`` are names like ``"mrr@10"`` or ``"recall@100"``.
    """
    if not qrels:
        raise ValueError("qrels is empty")
    parsed = []
    for name in metrics:
        kind, _, k = name.partition("@")
        if kind not in _FUNCTIONS or not k.isdigit():
            raise ValueError(f"unknown metric {name!r}")
        parsed.append((name, _FUNCTIONS[kind], int(k)))

    totals = dict.fromkeys(metrics, 0.0)
    for qid, relevant in qrels.items():
        ranking = run.get(qid, ())
        relevant = set(relevant)
        for name, function, k in parsed:
            totals[name] += function(ranking, relevant, k)
    return {name: total / len(qrels) for name, total in totals.items()}


def per_query(
    run: Mapping[Hashable, Ranking],
    qrels: Mapping[Hashable, Relevant],
    metric: str = "mrr@10",
) -> list[float]:
    """One metric for every query in ``qrels``, in ``qrels`` order (for significance tests)."""
    kind, _, k = metric.partition("@")
    if kind not in _FUNCTIONS or not k.isdigit():
        raise ValueError(f"unknown metric {metric!r}")
    function = _FUNCTIONS[kind]
    return [function(run.get(qid, ()), relevant, int(k)) for qid, relevant in qrels.items()]
