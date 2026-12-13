"""Hybrid retrieval on the Amharic benchmark: fuse a saved BM25 run with a saved dense run.

Reads the top-100 runs that bench_bm25.py and bench_dense.py saved under data/bench/runs/,
fuses them per query and scores the fused top 100. Nothing is tuned on the test split:
RRF uses k = 60 (the value from the original RRF paper) and the weighted variant uses equal
weights, unless you pass other values on purpose.

    uv run python scripts/bench_hybrid.py                          # RRF, k = 60
    uv run python scripts/bench_hybrid.py --method weighted        # min-max scores, 0.5 / 0.5
"""

from __future__ import annotations

import argparse
import sys

from fidel.eval.bench import TOP_K, load_benchmark, load_run, save_hits
from fidel.eval.metrics import evaluate
from fidel.eval.results import record
from fidel.retrieval.hybrid import DEFAULT_RRF_K, rrf, weighted_scores

DEFAULT_DENSE = "dense:roberta-amharic-text-embedding-base"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sparse", default="bm25", help="name of the saved BM25 run")
    parser.add_argument("--dense", default=DEFAULT_DENSE, help="name of the saved dense run")
    parser.add_argument("--method", choices=["rrf", "weighted"], default="rrf")
    parser.add_argument("--k", type=int, default=DEFAULT_RRF_K, help="RRF constant")
    parser.add_argument(
        "--dense-weight", type=float, default=0.5, help="weight of the dense list (BM25: 1 - w)"
    )
    parser.add_argument("--name", help="row name in results")
    parser.add_argument("--note", help="note shown under the results table")
    args = parser.parse_args()

    bench = load_benchmark()
    sparse_qids, sparse = load_run(args.sparse)
    dense_qids, dense = load_run(args.dense)
    if not sparse_qids == dense_qids == bench.query_ids:
        raise SystemExit("the two runs don't cover the same test queries in the same order")

    weights = [1 - args.dense_weight, args.dense_weight]
    run, all_hits = {}, []
    for qid, sparse_hits, dense_hits in zip(bench.query_ids, sparse, dense, strict=True):
        if args.method == "rrf":
            lists = [[doc for doc, _ in sparse_hits], [doc for doc, _ in dense_hits]]
            fused = rrf(lists, k=args.k, weights=weights, limit=TOP_K)
        else:
            fused = weighted_scores([sparse_hits, dense_hits], weights=weights, limit=TOP_K)
        run[qid] = [doc for doc, _ in fused]
        all_hits.append(fused)

    metrics = evaluate(run, bench.qrels)
    dense_short = args.dense.removeprefix("dense:")
    name = args.name or f"hybrid:{args.method}({args.sparse}+{dense_short})"
    print(name)
    print("  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    save_hits(name, bench.query_ids, all_hits)
    settings = {"method": args.method, "sparse_run": args.sparse, "dense_run": args.dense}
    if args.method == "rrf":
        settings["k"] = args.k
    settings |= {
        "weights(sparse,dense)": f"{weights[0]:g},{weights[1]:g}",
        "depth": f"top {TOP_K} each",
        "tuned": "no",
    }
    record(
        {
            "name": name,
            "model": f"{args.sparse} + {args.dense}",
            "settings": settings,
            "metrics": metrics,
            "n_queries": len(bench.query_ids),
            "n_corpus": len(bench.corpus_ids),
            **({"note": args.note} if args.note else {}),
        }
    )
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
