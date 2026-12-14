"""Sample Wikipedia chunks and draft one Amharic question per chunk with the LLM (Step 5).

1. Topics: each article's categories are read from the dump (cached in
   data/wiki/categories.json) and mapped to a topic (fidel.evalset.topics).
2. Sample: SAMPLE_SIZE chunks of at least MIN_WORDS words, one per article, spread across
   topics with a fixed seed; saved with its parameters to data/evalset/sample.json. A second
   run reuses the saved sample (pass --resample to replace it).
3. Drafts: one question and a short answer per sampled chunk, appended to
   data/evalset/drafts.jsonl. Chunks already drafted are skipped, and every LLM reply is
   cached in data/llm_cache/, so a re-run never calls the API again for a drafted chunk.
4. The Step 4 check question is added to data/evalset/reviewed.jsonl as accepted.

Needs the database (`uv run poe db-up`) and LLM_PROVIDER / LLM_MODEL / LLM_API_KEY in .env.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from fidel import settings
from fidel.evalset import drafting
from fidel.evalset.sample import (
    MIN_WORDS,
    SAMPLE_SEED,
    SAMPLE_SIZE,
    ChunkLookup,
    eligible_chunks,
    stratified_sample,
)
from fidel.evalset.store import EvalStore, append_jsonl, ensure_step4_items, now
from fidel.evalset.topics import CATEGORIES, load_or_build_categories, topic_map
from fidel.ingest.corpus import CHUNKS_META, WIKI_DIR

FATAL_CODES = {400, 401, 403, 404}  # bad request, key or model: retrying will not help


def build_sample(conn, args, store: EvalStore) -> dict:
    path = store.directory / "sample.json"
    if path.exists() and not args.resample:
        sample = json.loads(path.read_text(encoding="utf-8"))
        wanted = {"seed": args.seed, "n": args.n, "min_words": args.min_words}
        saved = {k: sample[k] for k in wanted}
        if saved != wanted:
            raise SystemExit(
                f"data/evalset/sample.json was made with {saved}, not {wanted}; "
                "pass --resample to replace it (drafts of the old sample stay in drafts.jsonl)"
            )
        print(f"Reusing sample.json: {len(sample['chunks'])} chunks (seed {sample['seed']})")
        return sample

    dump = json.loads((WIKI_DIR / "dump.json").read_text(encoding="utf-8"))
    page_ids = {pid for (pid,) in conn.execute("SELECT page_id FROM documents").fetchall()}
    print(f"Reading categories of {len(page_ids):,} articles (cached in {CATEGORIES.name}) ...")
    load_or_build_categories(CATEGORIES, WIKI_DIR / dump["file"], page_ids)
    topics = topic_map()

    chunks = eligible_chunks(conn, args.min_words)
    picks = stratified_sample(chunks, topics, n=args.n, seed=args.seed)
    eligible_pages = {pid for _, pid in chunks}
    meta = json.loads(CHUNKS_META.read_text(encoding="utf-8")) if CHUNKS_META.exists() else {}
    sample = {
        "seed": args.seed,
        "n": args.n,
        "min_words": args.min_words,
        "method": (
            "One chunk per article; topics (fidel.evalset.topics, from article categories) "
            "take turns in a fixed order, each giving its next article from a seeded shuffle; "
            "the chunk is a seeded random choice among the article's eligible chunks."
        ),
        "dump": dump["file"],
        "chunks_sha256": meta.get("chunks_sha256"),
        "eligible_chunks": len(chunks),
        "eligible_articles_by_topic": dict(
            sorted(Counter(topics.get(p, "other") for p in eligible_pages).items())
        ),
        "sampled_by_topic": dict(sorted(Counter(p["topic"] for p in picks).items())),
        "created": now(),
        "chunks": picks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(sample, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Sampled {len(picks)} chunks from {len(chunks):,} eligible -> {path}")
    return sample


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--min-words", type=int, default=MIN_WORDS)
    parser.add_argument("--resample", action="store_true", help="replace data/evalset/sample.json")
    parser.add_argument("--limit", type=int, help="draft only the first N sampled chunks")
    parser.add_argument(
        "--min-interval",
        type=float,
        default=4.5,
        help="seconds between API calls (free-tier rate limits); cache hits do not wait",
    )
    parser.add_argument("--evalset-dir", type=Path, default=None)
    args = parser.parse_args()

    from fidel.db import connect
    from fidel.llm import LLMError, default_client

    store = EvalStore(args.evalset_dir) if args.evalset_dir else EvalStore()
    conn = connect(register_vector=False, autocommit=True)
    sample = build_sample(conn, args, store)
    lookup = ChunkLookup(conn, topic_map())

    added = ensure_step4_items(store, lookup.text, lookup.info)
    if added:
        print(f"Added the Step 4 check question(s) to reviewed.jsonl: {', '.join(added)}")

    client = default_client()
    print(f"LLM: {settings.llm_provider()} / {client.model} (prompt v{drafting.PROMPT_VERSION})")
    done = {d["chunk_id"] for d in store.drafts()}
    picks = sample["chunks"][: args.limit] if args.limit else sample["chunks"]
    todo = [p for p in picks if p["chunk_id"] not in done]
    print(f"{len(picks) - len(todo)} of {len(picks)} already drafted; drafting {len(todo)}")

    failed = []
    last_call = 0.0
    for i, pick in enumerate(todo, start=1):
        row = lookup.row(pick["chunk_id"])
        calls_before = client.calls
        if not drafting.is_cached(client, row["title"], row["text"]):
            wait = args.min_interval - (time.monotonic() - last_call)
            if wait > 0:
                time.sleep(wait)
        try:
            out = drafting.draft(client, row["title"], row["text"])
        except LLMError as exc:
            if exc.code in FATAL_CODES:
                raise SystemExit(f"LLM request refused ({exc.code}): {exc}. Stopping.") from None
            print(f"  [{i}/{len(todo)}] {pick['chunk_id']}: failed ({exc}); skipped")
            failed.append(pick["chunk_id"])
            continue
        finally:
            if client.calls > calls_before:
                last_call = time.monotonic()
        append_jsonl(
            store.drafts_path,
            {
                "id": f"draft-{pick['chunk_id']}",
                "chunk_id": pick["chunk_id"],
                "page_id": pick["page_id"],
                "title": row["title"],
                "url": row["url"],
                "topic": pick["topic"],
                "question": out["question"],
                "answer": out["answer"],
                "status": "draft",
                "model": client.model,
                "prompt_version": drafting.PROMPT_VERSION,
                "drafted_at": now(),
            },
        )
        print(f"  [{i}/{len(todo)}] {pick['chunk_id']} ({pick['topic']}): {out['question']}")

    print(
        f"\nAPI calls: {client.calls}, cache hits: {client.cache_hits}, "
        f"drafts in file: {len(store.drafts())}, failed: {len(failed)}"
    )
    if failed:
        print("Re-run the script to retry the failed chunks.")


if __name__ == "__main__":
    main()
