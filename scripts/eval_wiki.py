"""Evaluate search on Fidel's own Amharic Wikipedia questions (data/evalset/reviewed.jsonl).

Modes: bm25 (homophone folding on), bm25:no-fold (a second BM25 index with folding off,
built once in data/index/wiki-bm25-nofold/), dense, hybrid:weighted (the default search) and
hybrid:rrf. Reports MRR@10 and Hit@10 at chunk and article level, a paired comparison of
each mode with hybrid weighted, breakdowns by origin, topic and word overlap, and the review
audit when one has been started (counts with 95% Wilson intervals).

Only accepted questions of the test split are scored by default; dev (about 30%) is kept for
tuning (BM25 length normalization, hybrid weights): `--split dev`. Writes
results/wiki_eval.json and results/wiki_eval.md (with --split dev or all:
results/wiki_eval_<split>.*).

Needs the database (`uv run poe db-up`) and the BM25 index from scripts/index_wiki.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path

from fidel import settings
from fidel.eval.results import git_commit
from fidel.evalset import evaluate
from fidel.evalset.store import SPLIT_SEED, EvalStore, audit_plan, audit_summary
from fidel.ingest.corpus import BM25_DIR, WIKI_DIR
from fidel.retrieval.search import (
    CANDIDATES,
    DEFAULT_RRF_K,
    DEFAULT_WEIGHTS,
    Bm25Backend,
    DenseBackend,
    Searcher,
)

NOFOLD_DIR = BM25_DIR.parent / "wiki-bm25-nofold"
RESULTS = settings.ROOT / "results"


def nofold_index(conn) -> Bm25Backend:
    """BM25 with homophone folding off, over the same chunks as the main index."""
    from fidel.db.store import all_chunks
    from fidel.retrieval.bm25 import BM25Index
    from fidel.text.normalize import NormalizeConfig

    main_ids = json.loads((BM25_DIR / "chunk_ids.json").read_text(encoding="utf-8"))
    ids_file = NOFOLD_DIR / "chunk_ids.json"
    if ids_file.exists() and json.loads(ids_file.read_text(encoding="utf-8")) == main_ids:
        return Bm25Backend(NOFOLD_DIR)
    print(f"Building the no-fold BM25 index in {NOFOLD_DIR} ...")
    rows = all_chunks(conn)
    if [cid for cid, _ in rows] != main_ids:
        raise SystemExit("the database and data/index/wiki-bm25 differ: re-run index_wiki.py")
    index = BM25Index.build(
        [text for _, text in rows], config=NormalizeConfig(fold_homophones=False)
    )
    index.save(NOFOLD_DIR)
    ids_file.write_text(json.dumps(main_ids) + "\n", encoding="utf-8", newline="\n")
    return Bm25Backend(NOFOLD_DIR)


def memo(backend):
    """Cache (query, n) -> ranking, so hybrid modes reuse the bm25 and dense runs."""
    return lru_cache(maxsize=None)(lambda query, n: backend(query, n))


def no_text(chunk_ids):
    return {cid: {"title": "", "url": "", "text": ""} for cid in chunk_ids}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("test", "dev", "all"), default="test")
    parser.add_argument("--evalset-dir", type=Path, default=None)
    args = parser.parse_args()

    store = EvalStore(args.evalset_dir) if args.evalset_dir else EvalStore()
    accepted = [r for r in store.reviewed() if r["status"] == "accepted"]
    counts = dict(sorted(Counter(r["split"] for r in accepted).items()))
    records = [r for r in accepted if args.split == "all" or r["split"] == args.split]
    print(f"{len(records)} accepted question(s) in split {args.split!r} (all: {counts})")

    from fidel.db import connect

    conn = connect(autocommit=True)
    model, dim = settings.embed_model(), settings.embed_dim()
    revision = conn.execute(
        "SELECT revision FROM embedding_models WHERE model = %s AND dim = %s "
        "ORDER BY id DESC LIMIT 1",
        (model, dim),
    ).fetchone()
    n_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    dump = json.loads((WIKI_DIR / "dump.json").read_text(encoding="utf-8"))
    reviewed_bytes = store.reviewed_path.read_bytes() if store.reviewed_path.exists() else b""

    per_question: dict[str, list[dict]] = {}
    seconds = 0.0
    if records:
        bm25 = memo(Bm25Backend())
        dense = memo(DenseBackend(conn, model, dim))
        searchers = {
            "bm25": (Searcher(bm25=bm25, fetch=no_text), "bm25", None),
            "bm25:no-fold": (Searcher(bm25=nofold_index(conn), fetch=no_text), "bm25", None),
            "dense": (Searcher(dense=dense, fetch=no_text), "dense", None),
            "hybrid:weighted": (
                Searcher(bm25=bm25, dense=dense, fetch=no_text),
                "hybrid",
                "weighted",
            ),
            "hybrid:rrf": (Searcher(bm25=bm25, dense=dense, fetch=no_text), "hybrid", "rrf"),
        }
        start = time.perf_counter()
        for mode in evaluate.MODES:
            searcher, kind, fusion = searchers[mode]
            per_question[mode] = []
            for r in records:
                hits = searcher.search(r["question"], k=evaluate.K, mode=kind, fusion=fusion)
                ranking = [h.chunk_id for h in hits]
                per_question[mode].append(evaluate.score(ranking, r["relevant_chunk_ids"]))
        seconds = time.perf_counter() - start

    result = {
        "meta": {
            "split": args.split,
            "n_questions": len(records),
            "counts_by_split": counts,
            "counts_by_origin": dict(sorted(Counter(r["origin"] for r in records).items())),
            "accepted_by_origin": dict(sorted(Counter(r["origin"] for r in accepted).items())),
            "split_seed": SPLIT_SEED,
            "reviewed_sha256": hashlib.sha256(reviewed_bytes).hexdigest(),
            "dump": dump["file"],
            "n_chunks": n_chunks,
            "dense_model": model,
            "dense_revision": revision[0] if revision else "unknown",
            "candidates": CANDIDATES,
            "weights": list(DEFAULT_WEIGHTS),
            "rrf_k": DEFAULT_RRF_K,
            "k": evaluate.K,
            "commit": git_commit(),
            "date": date.today().isoformat(),
            "seconds": round(seconds, 1),
        },
        "audit": audit_summary(store.reviewed(), audit_plan(store)),
        "summary": evaluate.summarize(per_question) if records else {},
        "comparisons": evaluate.compare(per_question) if records else {},
        "breakdowns": evaluate.breakdowns(records, per_question) if records else {},
        "questions": [
            {
                "id": r["id"],
                "group": evaluate.group_of(r),
                "topic": r.get("topic"),
                "overlap": r["overlap"],
                "too_easy": r.get("too_easy", False),
                **{m: per_question[m][i] for m in per_question},
            }
            for i, r in enumerate(records)
        ],
    }

    stem = "wiki_eval" if args.split == "test" else f"wiki_eval_{args.split}"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{stem}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    markdown = evaluate.render_markdown(result)
    (RESULTS / f"{stem}.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)
    print(f"Wrote results/{stem}.json and results/{stem}.md")


if __name__ == "__main__":
    main()
