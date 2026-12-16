"""Agreement between hand grades and the LLM judge: percent agreement and Cohen's kappa."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any


def percent_agreement(pairs: Sequence[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    return sum(a == b for a, b in pairs) / len(pairs)


def cohen_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Unweighted Cohen's kappa for two raters: (p_o - p_e) / (1 - p_e).

    None when there are no pairs, or when chance agreement is 1 (both raters always gave
    the same single label), where kappa is undefined.
    """
    n = len(pairs)
    if n == 0:
        return None
    first = Counter(a for a, _ in pairs)
    second = Counter(b for _, b in pairs)
    p_o = sum(a == b for a, b in pairs) / n
    p_e = sum(first[label] * second[label] for label in first) / (n * n)
    if p_e == 1:
        return None
    return (p_o - p_e) / (1 - p_e)


def confusion(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> list[list[int]]:
    """rows: first rater's label, columns: second rater's label, in `labels` order."""
    counts = Counter(pairs)
    return [[counts[(a, b)] for b in labels] for a in labels]


def agreement(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> dict[str, Any]:
    return {
        "n": len(pairs),
        "percent_agreement": percent_agreement(pairs),
        "cohen_kappa": cohen_kappa(pairs),
        "confusion": confusion(pairs, labels),
        "labels": list(labels),
    }
