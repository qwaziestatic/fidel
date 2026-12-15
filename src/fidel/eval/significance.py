"""Is one configuration really better than another? Paired tests on per-query scores.

Both systems answer the same queries, so each query gives a pair of scores. We report:

- the mean difference (system minus baseline);
- a two-sided paired t-test p-value, as the paper did (significant at p < 0.05);
- a 95% bootstrap confidence interval for the mean difference: resample the queries with
  replacement many times (fixed seed, so the interval is reproducible) and take the 2.5th and
  97.5th percentiles of the resampled mean differences.

No correction for multiple comparisons is applied, matching the paper; with many rows, a
p-value just under 0.05 deserves less trust than one far below it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

ALPHA = 0.05
N_BOOTSTRAP = 10_000
SEED = 0


def paired_comparison(
    baseline: Sequence[float],
    system: Sequence[float],
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict:
    """Compare per-query scores of ``system`` against ``baseline`` (same queries, same order)."""
    from scipy.stats import ttest_rel

    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(system, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("need two equal-length lists of at least 2 per-query scores")
    diff = b - a

    # With no variation in the differences the t-test is undefined: identical systems give
    # p = 1, a constant non-zero shift is as certain as it gets (p = 0).
    constant = bool(np.all(diff == diff[0]))
    p = (1.0 if diff[0] == 0 else 0.0) if constant else float(ttest_rel(b, a).pvalue)

    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap)
    chunk = 500
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, len(diff), size=(size, len(diff)))
        means[start : start + size] = diff[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])

    return {
        "diff": float(diff.mean()),
        "ci95": [float(low), float(high)],
        "p": p,
        "significant": p < ALPHA,
        "n_queries": len(diff),
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion successes / n (None when n is 0).

    Unlike the plain p ± 1.96·se interval it stays inside [0, 1] and is not of zero width
    when the count is 0 or n, which matters for small samples such as a 30-question audit.
    """
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)
