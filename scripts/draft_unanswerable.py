"""Check the questions whose answers are not in Amharic Wikipedia and save 15 (Step 7).

1. The candidates are written in fidel.evalset.unanswerable.CANDIDATES: after-dump events,
   nonexistent entities and near-misses (the article exists, the asked fact is not in it).
2. Each candidate goes through hybrid search; JUDGE_MODEL reads the top 10 chunks (for a
   near-miss, also every chunk of its article) and says whether any of them answers it.
   Only candidates that no chunk answers are kept: the first 5 of each kind, in list order.
3. Every candidate and its check go to data/evalset/unanswerable_candidates.jsonl; the kept
   ones to data/evalset/unanswerable.jsonl (origin "unanswerable").

Every LLM reply is cached, so a re-run rebuilds the same files without API calls. Needs the
database (`uv run poe db-up`), the BM25 index and LLM_* / JUDGE_MODEL in .env.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fidel.evalset import unanswerable as U
from fidel.evalset.store import EVALSET_DIR, write_jsonl

CANDIDATES = "unanswerable_candidates.jsonl"
KEPT = "unanswerable.jsonl"


def article(conn, page_id: int) -> dict:
    """The near-miss article: title, url and its chunks [(chunk_id, text)]."""
    row = conn.execute("SELECT title, url FROM documents WHERE page_id = %s", (page_id,)).fetchone()
    if row is None:
        raise SystemExit(f"near-miss article {page_id} is not in the database")
    chunks = conn.execute(
        "SELECT chunk_id, text FROM chunks WHERE page_id = %s ORDER BY chunk_index", (page_id,)
    ).fetchall()
    return {"title": row[0], "url": row[1], "chunks": [(cid, text) for cid, text in chunks]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evalset-dir", type=Path, default=EVALSET_DIR)
    args = parser.parse_args()

    problems = U.validate(U.CANDIDATES)
    if problems:
        raise SystemExit("Candidate list problems:\n  " + "\n  ".join(problems))

    from fidel.db import connect
    from fidel.llm import LLMError, QuotaExhausted, make_client
    from fidel.retrieval.search import default_searcher

    checker = make_client("judge")
    print(
        f"Checking {len(U.CANDIDATES)} candidates with {checker.model}: up to "
        f"{len(U.CANDIDATES)} requests; {checker.remaining_today()} left today"
    )
    conn = connect(register_vector=False, autocommit=True)
    searcher = default_searcher()
    rows: list[dict] = []
    try:
        for i, cand in enumerate(U.CANDIDATES, start=1):
            c = {
                **cand,
                "author": U.AUTHOR,
                "candidates_version": U.CANDIDATES_VERSION,
                "dump_date": U.DUMP_DATE,
            }
            results = searcher.search(c["question"], k=U.CHECK_K, mode="hybrid")
            passages = [{"title": r.title, "text": r.text} for r in results]
            top = [r.chunk_id for r in results]
            extra: list[str] = []
            if c["kind"] == "near_miss":
                art = article(conn, c["page_id"])
                c["article"] = {
                    "page_id": c.pop("page_id"),
                    "title": art["title"],
                    "url": art["url"],
                    "in_top10": any(cid in top for cid, _ in art["chunks"]),
                }
                for cid, text in art["chunks"]:
                    if cid not in top:
                        extra.append(cid)
                        passages.append({"title": art["title"], "text": text})
            verdict = U.check(checker, c["question"], passages)
            c["check"] = {
                "mode": "hybrid",
                "k": U.CHECK_K,
                "chunk_ids": top,
                "article_chunk_ids": extra,
                "model": checker.model,
                "prompt_version": U.CHECK_PROMPT_VERSION,
                **verdict,
            }
            rows.append(c)
            mark = "ANSWERED" if verdict["answered"] else "ok      "
            print(f"  [{i:2}/{len(U.CANDIDATES)}] {c['kind']:<11} {mark} {c['question']}")
            if verdict["answered"]:
                print(f"           {verdict['reason']}")
    except QuotaExhausted as exc:
        raise SystemExit(f"Stopping: {exc}. Re-run then; replies so far are cached.") from None
    except LLMError as exc:
        raise SystemExit(f"LLM request failed ({exc.code}): {exc}") from None

    kept = U.keep_first(rows)
    kept_ids = {id(c) for c in kept}
    counters = dict.fromkeys(U.KINDS, 0)
    records = []
    for c in rows:
        c["kept"] = id(c) in kept_ids
    for c in kept:
        counters[c["kind"]] += 1
        record = {
            "id": f"unans-{c['kind']}-{counters[c['kind']]}",
            "origin": "unanswerable",
            "kind": c["kind"],
            "status": "checked",
            "human_reviewed": False,
            "split": "test",
            "question": c["question"],
            "answer": None,
            "relevant_chunk_ids": [],
        }
        record.update({k: v for k, v in c.items() if k not in ("kind", "question", "kept")})
        records.append(record)

    args.evalset_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.evalset_dir / CANDIDATES, rows)
    write_jsonl(args.evalset_dir / KEPT, records)
    n_ok = sum(not c["check"]["answered"] for c in rows)
    print(
        f"\nCandidates: {len(rows)} ({n_ok} not answered by any chunk); kept {len(records)}: "
        f"{counters}. Requests sent: {checker.calls}"
    )
    print(f"Wrote {args.evalset_dir / KEPT} and {args.evalset_dir / CANDIDATES}")
    short = [k for k, n in counters.items() if n < U.KEEP_PER_KIND]
    if short:
        raise SystemExit(f"Fewer than {U.KEEP_PER_KIND} unanswered candidates for: {short}")


if __name__ == "__main__":
    main()
