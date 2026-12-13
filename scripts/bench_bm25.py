"""BM25 on the Amharic benchmark (bm25s), using Fidel's tokenizer from fidel.text.normalize.

Same split and corpus as bench_dense.py: every test query searches all 44,708 passages.
Saves the index to data/bench/index/<name>/ (for bench_cost.py) and the top-100 run to
data/bench/runs/ (for bench_hybrid.py).

    uv run python scripts/bench_bm25.py                    # default normalization
    uv run python scripts/bench_bm25.py --no-normalize     # tokenizer only, no normalization
    uv run python scripts/bench_bm25.py --no-fold          # normalization without homophones
    uv run python scripts/bench_bm25.py --fourth-order     # also fold ሃ->ሀ, ኣ->አ
"""

from __future__ import annotations

import argparse
import sys
import time

import bm25s

from fidel.eval.bench import INDEX_DIR, TOP_K, load_benchmark, run_from_indices, safe_name, save_run
from fidel.eval.metrics import evaluate
from fidel.eval.results import record
from fidel.retrieval.bm25 import BM25Index
from fidel.text.normalize import NormalizeConfig

#: Text-level normalization switched off; the tokenizer still strips punctuation, lowercases
#: Latin text and splits on whitespace.
NO_NORMALIZATION = NormalizeConfig(
    nfc=False,
    strip_zero_width=False,
    double_wordspace_to_full_stop=False,
    ascii_double_colon_to_full_stop=False,
    wordspace_to_space=False,
    fold_homophones=False,
    fold_fourth_order=False,
)

VARIANTS = {
    "bm25": NormalizeConfig(),
    "bm25:no-fold": NormalizeConfig(fold_homophones=False),
    "bm25:fourth-order": NormalizeConfig(fold_fourth_order=True),
    "bm25:no-normalize": NO_NORMALIZATION,
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--no-normalize", action="store_true", help="switch normalization off")
    variant.add_argument("--no-fold", action="store_true", help="no homophone folding")
    variant.add_argument("--fourth-order", action="store_true", help="also fold ሃ->ሀ, ኣ->አ")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--limit", type=int, help="first N test queries, small corpus; no results")
    parser.add_argument("--note", help="note shown under the results table")
    args = parser.parse_args()

    name = (
        "bm25:no-normalize"
        if args.no_normalize
        else "bm25:no-fold"
        if args.no_fold
        else "bm25:fourth-order"
        if args.fourth_order
        else "bm25"
    )
    config = VARIANTS[name]

    bench = load_benchmark(limit=args.limit)
    print(f"{name}: {bench.describe()}")

    started = time.perf_counter()
    index = BM25Index.build(bench.corpus, config, k1=args.k1, b=args.b)
    index_seconds = time.perf_counter() - started
    print(f"indexed in {index_seconds:.0f}s, vocabulary {index.vocabulary_size:,} tokens")

    started = time.perf_counter()
    indices, scores = index.search(bench.queries, TOP_K)
    search_seconds = time.perf_counter() - started
    metrics = evaluate(run_from_indices(bench, indices), bench.qrels)
    print("  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    if bench.limited:
        print("(limited run: not written to results/)")
        return
    index.save(INDEX_DIR / safe_name(name))
    save_run(name, bench, indices, scores)
    record(
        {
            "name": name,
            "model": "bm25",
            "settings": {
                "library": f"bm25s {bm25s.__version__}",
                "k1": args.k1,
                "b": args.b,
                "fold_homophones": config.fold_homophones,
                "fold_fourth_order": config.fold_fourth_order,
                "normalize_text": config != NO_NORMALIZATION,
            },
            "metrics": metrics,
            "n_queries": len(bench.query_ids),
            "n_corpus": len(bench.corpus_ids),
            "timing": {
                "index_seconds": round(index_seconds, 1),
                "search_seconds": round(search_seconds, 1),
                "vocabulary": index.vocabulary_size,
            },
            **({"compare_to": "bm25"} if name == "bm25" else {}),
            **({"note": args.note} if args.note else {}),
        }
    )
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
