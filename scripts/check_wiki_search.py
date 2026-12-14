"""Step 4 check on the full Wikipedia index: one query in every mode, and hybrid latency.

1. search(QUERY, k=5) in hybrid, bm25 and dense mode: top 5 with titles, scores and URLs.
   Nothing is tuned on this query; the results are recorded as they come.
2. Hybrid search latency over the first 50 test queries of the benchmark split (used only
   as realistic Amharic query text; their answers are not in Wikipedia). The model, the BM25
   index and the database connection are loaded first and one warm-up query is run, so the
   timings are per query: encode, BM25, pgvector, fusion and fetching the chunk text.

Writes results/wiki_search.json and results/wiki_search.md.

    uv run python scripts/check_wiki_search.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time

from fidel.eval.results import RESULTS_DIR, git_commit
from fidel.ingest.chunk import count_words
from fidel.settings import ROOT

QUERY = "የኢትዮጵያ ዋና ከተማ"  # "the capital of Ethiopia"
# The passage that answers it: the lead chunk of the Addis Ababa article.
EXPECTED_CHUNK = "1547-0"
DEPTH = 100  # how far down each ranking to look for EXPECTED_CHUNK
K = 5
N_LATENCY = 50
LATENCY_K = 10
OUT_JSON = RESULTS_DIR / "wiki_search.json"
OUT_MD = RESULTS_DIR / "wiki_search.md"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def snippet(text: str, n: int = 90) -> str:
    body = text.split("\n", 1)[-1].replace("\n", " ")
    return body[:n] + ("…" if len(body) > n else "")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from fidel.db import connect
    from fidel.db.store import counts
    from fidel.eval.bench import load_benchmark
    from fidel.retrieval.search import default_searcher

    start = time.perf_counter()
    searcher = default_searcher()
    load_seconds = time.perf_counter() - start
    with connect() as conn:
        db = counts(conn, searcher.dense.model_id)

    checks = {}
    for mode in ("hybrid", "bm25", "dense"):
        hits = searcher.search(QUERY, k=K, mode=mode)
        checks[mode] = [
            {
                "rank": i,
                "chunk_id": r.chunk_id,
                "title": r.title,
                "url": r.url,
                "score": round(r.score, 4),
                "scores": {name: round(s, 4) for name, s in r.scores.items()},
                "snippet": snippet(r.text),
            }
            for i, r in enumerate(hits, 1)
        ]
        print(f"== {mode}")
        for h in checks[mode]:
            print(f"  {h['rank']}. {h['score']:.4f} {h['title']} ({h['chunk_id']}) {h['url']}")

    failure = diagnose(searcher, checks)

    queries = load_benchmark().queries[:N_LATENCY]
    searcher.search(queries[0], k=LATENCY_K)  # warm-up
    times = []
    for query in queries:
        t = time.perf_counter()
        searcher.search(query, k=LATENCY_K, mode="hybrid")
        times.append((time.perf_counter() - t) * 1000)
    latency = {
        "queries": len(times),
        "k": LATENCY_K,
        "mode": "hybrid (weighted, 0.5 / 0.5, top 100 per retriever)",
        "p50_ms": round(statistics.median(times), 1),
        "p95_ms": round(percentile(times, 0.95), 1),
        "mean_ms": round(statistics.fmean(times), 1),
        "max_ms": round(max(times), 1),
        "load_seconds": round(load_seconds, 1),
        "device": "cpu",
    }
    print(
        f"hybrid latency over {len(times)} queries: p50 {latency['p50_ms']} ms, "
        f"p95 {latency['p95_ms']} ms"
    )

    result = {
        "query": QUERY,
        "k": K,
        "database": db,
        "results": checks,
        "latency": latency,
        "known_failure": failure,
        "commit": git_commit(ROOT),
    }
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    OUT_MD.write_text(render(result), encoding="utf-8", newline="\n")
    print(f"wrote {OUT_JSON} and {OUT_MD}")


def diagnose(searcher, checks: dict) -> dict | None:
    """Where the expected passage ranks in each mode, if it is not the top hybrid result, and
    how long it is next to the passages ranked above it. Diagnosis only: nothing is tuned."""
    if checks["hybrid"] and checks["hybrid"][0]["chunk_id"] == EXPECTED_CHUNK:
        return None
    rankings = {
        "dense": [cid for cid, _ in searcher.dense(QUERY, DEPTH)],
        "hybrid": [r.chunk_id for r in searcher.search(QUERY, k=DEPTH, mode="hybrid")],
        "bm25": [cid for cid, _ in searcher.bm25(QUERY, DEPTH)],
    }
    ranks = {
        mode: (ids.index(EXPECTED_CHUNK) + 1 if EXPECTED_CHUNK in ids else None)
        for mode, ids in rankings.items()
    }
    top = [h["chunk_id"] for h in checks["hybrid"][:2]]
    rows = searcher.fetch([EXPECTED_CHUNK, *top])
    words = {cid: count_words(rows[cid]["text"]) for cid in rows}  # as chunks.n_words
    titles = {cid: rows[cid]["title"] for cid in rows}
    return {
        "expected_chunk": EXPECTED_CHUNK,
        "expected_title": titles.get(EXPECTED_CHUNK),
        "ranks": ranks,
        "depth": DEPTH,
        "words": {cid: words.get(cid) for cid in [EXPECTED_CHUNK, *top]},
        "titles": {cid: titles.get(cid) for cid in [EXPECTED_CHUNK, *top]},
        "hybrid_top": top,
    }


def render_failure(f: dict, query: str) -> list[str]:
    def rank(mode: str) -> str:
        r = f["ranks"][mode]
        return f"#{r}" if r else f"not in the top {f['depth']}"

    exp = f["expected_chunk"]
    others = " and ".join(f"{f['words'][c]} ({f['titles'][c]}, {c})" for c in f["hybrid_top"])
    return [
        "## Known failure",
        "",
        f"The passage that answers the query, the lead chunk of {f['expected_title']} ({exp}), "
        f"is not the top hybrid result. It ranks dense {rank('dense')}, hybrid {rank('hybrid')}, "
        f"BM25 {rank('bm25')}.",
        "",
        f"It is {f['words'][exp]} words long, against {others} for the two chunks ranked first "
        "in hybrid. Those are short chunks about regional capitals that also call their city "
        '"ዋና ከተማ"; BM25 length normalization favours short chunks that contain the query words, '
        "and the dense model rates them as close matches too.",
        "",
        f'This is a retrieval-quality finding, not an ingestion bug. "{query}" is kept as a '
        "candidate question for the Step 5 test set. Nothing was tuned on this query.",
    ]


def render(result: dict) -> str:
    db, lat = result["database"], result["latency"]
    lines = [
        "# Wikipedia search check",
        "",
        "Generated by `scripts/check_wiki_search.py` on the full index "
        f"({db['documents']:,} documents, {db['chunks']:,} chunks, {db['embedded']:,} embedded). "
        f"Commit {result['commit']}.",
        "Text: Amharic Wikipedia, CC BY-SA 4.0; each result links its source article.",
        "",
        f'## `search("{result["query"]}", k={result["k"]})`',
        "",
        "Nothing was tuned on this query.",
    ]
    for mode, hits in result["results"].items():
        lines += [
            "",
            f"### {mode}",
            "",
            "| # | Score | Per retriever | Title | Chunk | Passage starts |",
            "|---|---|---|---|---|---|",
        ]
        for h in hits:
            per = ", ".join(f"{k} {v:.3f}" for k, v in h["scores"].items())
            text = h["snippet"].replace("|", "\\|")
            lines.append(
                f"| {h['rank']} | {h['score']:.4f} | {per} | [{h['title']}]({h['url']}) | "
                f"{h['chunk_id']} | {text} |"
            )
    lines += [
        "",
        *(
            render_failure(result["known_failure"], result["query"])
            if result.get("known_failure")
            else []
        ),
        "",
        "## Hybrid search latency",
        "",
        f"{lat['queries']} queries (the first {lat['queries']} test queries of the benchmark "
        f"split, as query text), k = {lat['k']}, {lat['mode']}, on this laptop's CPU, after "
        "loading the model, BM25 index and database connection and one warm-up query.",
        "",
        "| p50 ms | p95 ms | mean ms | max ms | load s |",
        "|---|---|---|---|---|",
        f"| {lat['p50_ms']} | {lat['p95_ms']} | {lat['mean_ms']} | {lat['max_ms']} | "
        f"{lat['load_seconds']} |",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
