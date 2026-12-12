"""BM25 on the Amharic benchmark (bm25s), using Fidel's tokenizer from fidel.text.normalize.

Same split and corpus as bench_dense.py: every test query searches all 44,708 passages.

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

from fidel.eval.bench import load_benchmark
from fidel.eval.metrics import evaluate
from fidel.eval.results import record
from fidel.text.normalize import NormalizeConfig, tokenize_bm25

TOP_K = 100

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

    if args.no_normalize:
        config, name = NO_NORMALIZATION, "bm25:no-normalize"
    elif args.no_fold:
        config, name = NormalizeConfig(fold_homophones=False), "bm25:no-fold"
    elif args.fourth_order:
        config, name = NormalizeConfig(fold_fourth_order=True), "bm25:fourth-order"
    else:
        config, name = NormalizeConfig(), "bm25"

    bench = load_benchmark(limit=args.limit)
    print(bench.describe())

    started = time.perf_counter()
    corpus_tokens = [tokenize_bm25(text, config) for text in bench.corpus]
    retriever = bm25s.BM25(k1=args.k1, b=args.b, method="lucene")
    retriever.index(corpus_tokens, show_progress=False)
    index_seconds = time.perf_counter() - started
    print(f"indexed in {index_seconds:.0f}s, vocabulary {len(retriever.vocab_dict):,} tokens")

    started = time.perf_counter()
    query_tokens = [tokenize_bm25(text, config) for text in bench.queries]
    top, _ = retriever.retrieve(query_tokens, k=min(TOP_K, len(bench.corpus)), show_progress=False)
    search_seconds = time.perf_counter() - started
    run = {
        qid: [bench.corpus_ids[i] for i in row]
        for qid, row in zip(bench.query_ids, top, strict=True)
    }
    scores = evaluate(run, bench.qrels)
    print("  ".join(f"{k} {v:.4f}" for k, v in scores.items()))

    if bench.limited:
        print("(limited run: not written to results/)")
        return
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
            "metrics": scores,
            "n_queries": len(bench.query_ids),
            "n_corpus": len(bench.corpus_ids),
            "timing": {
                "index_seconds": round(index_seconds, 1),
                "search_seconds": round(search_seconds, 1),
                "vocabulary": len(retriever.vocab_dict),
            },
            **({"note": args.note} if args.note else {}),
        }
    )
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
