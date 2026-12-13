"""Compare every benchmark row with the dense base model, query by query.

For each row of results/bench.json with a saved run (data/bench/runs/), computes per-query
MRR@10, then a paired t-test and a 95% bootstrap interval for the difference against the
baseline (see fidel.eval.significance). Results go into each row's "significance" field and
the Significance section of results/bench.md; significant rows get a † on MRR@10.

    uv run python scripts/bench_significance.py
"""

from __future__ import annotations

import sys

from fidel.eval.bench import RUNS_DIR, load_benchmark, load_run_dict, safe_name
from fidel.eval.metrics import per_query
from fidel.eval.results import SIG_METRIC, load_rows, update_rows
from fidel.eval.significance import paired_comparison

BASELINE = "dense:roberta-amharic-text-embedding-base"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    bench = load_benchmark()
    qrels = bench.qrels  # test-split order
    baseline = per_query(load_run_dict(BASELINE), qrels, SIG_METRIC)

    updates = {}
    for row in load_rows():
        name = row["name"]
        if name == BASELINE:
            continue
        if not (RUNS_DIR / f"{safe_name(name)}.npz").exists():
            print(f"skip {name}: no saved run (re-run its bench script)")
            continue
        scores = per_query(load_run_dict(name), qrels, SIG_METRIC)
        mean = sum(scores) / len(scores)
        if abs(mean - row["metrics"][SIG_METRIC]) > 1e-9:
            raise SystemExit(f"{name}: saved run gives {mean:.6f}, table says a different value")
        result = {"baseline": BASELINE, "metric": SIG_METRIC} | paired_comparison(baseline, scores)
        updates[name] = {"significance": result}
        low, high = result["ci95"]
        mark = "significant" if result["significant"] else "not significant"
        print(
            f"{name:58s} Δ {result['diff']:+.4f}  CI [{low:+.4f}, {high:+.4f}]  "
            f"p {result['p']:.2g}  {mark}"
        )
    update_rows(updates)
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
