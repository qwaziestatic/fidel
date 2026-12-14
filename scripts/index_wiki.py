"""Chunk the Wikipedia articles, store and embed them in Postgres, and build the BM25 index.

Reads data/wiki/articles.jsonl (from fetch_wiki.py). Chunks are upserted into Postgres; a
chunk is embedded only if it has no embedding from the same model and settings yet, so an
interrupted run picks up where it stopped. The BM25 index over all stored chunks is saved
to data/index/wiki-bm25/.

CPU encoding runs at about 1.2 passages/s on the development laptop, so for the full corpus
the embeddings come from a GPU:

    uv run python scripts/index_wiki.py --export-chunks             # data/wiki/chunks.jsonl
    (encode it with notebooks/encode_wiki.ipynb on Colab or Kaggle)
    uv run python scripts/index_wiki.py --import-embeddings DIR     # embeddings.npy + meta.json

Small runs can encode on CPU:

    uv run python scripts/index_wiki.py --limit 500

Corpus stats go to results/wiki_corpus.json and .md on full runs (not with --limit).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from fidel import settings
from fidel.ingest.chunk import MAX_TOKENS, MAX_WORDS, MIN_WORDS, Chunk, TokenCounter
from fidel.ingest.corpus import (
    BM25_DIR,
    CHUNKS_EXPORT,
    CHUNKS_META,
    DUMP_JSON,
    NORMALIZATION,
    chunk_articles,
    export_sha256,
    load_articles,
    read_imported,
    token_counter,
    write_export,
)
from fidel.ingest.stats import update_stats

DB_BATCH = 64  # chunks per commit while embedding


MODEL_LIMIT = 510  # what the Amharic models read; MAX_TOKENS leaves a margin below it


def _at(values: list[int], q: float) -> int:
    return values[int(q * (len(values) - 1))]


def chunk_stats(
    articles: list[dict], chunks: list[Chunk], count_tokens: TokenCounter, tokenizer: str
) -> dict:
    words = sorted(c.n_words for c in chunks)
    tokens = sorted(count_tokens(c.text) for c in chunks)
    return {
        "articles": len(articles),
        "chunks": len(chunks),
        "avg_words_per_chunk": round(statistics.fmean(words), 1),
        "median_words_per_chunk": int(statistics.median(words)),
        "p90_words_per_chunk": _at(words, 0.9),
        "max_words_per_chunk": words[-1],
        "chunks_per_article": round(len(chunks) / len(articles), 2),
        "target_words": f"{MIN_WORDS}-{MAX_WORDS} (title included in the count)",
        "words_counted_by": "whitespace or Ethiopic wordspace ፡",
        "text_normalization": NORMALIZATION,
        "tokenizer": tokenizer,
        "max_tokens_per_chunk_cap": MAX_TOKENS,
        "tokens_counted": "model tokenizer, special tokens included, title included",
        "median_tokens_per_chunk": int(statistics.median(tokens)),
        "p90_tokens_per_chunk": _at(tokens, 0.9),
        "p99_tokens_per_chunk": _at(tokens, 0.99),
        "max_tokens_per_chunk": tokens[-1],
        f"chunks_over_{MODEL_LIMIT}_tokens": sum(t > MODEL_LIMIT for t in tokens),
    }


def print_stats(stats: dict) -> None:
    for key, value in stats.items():
        print(f"  {key}: {value}")


def embed_on_cpu(conn, todo, model, args, embedding_model_id) -> float:
    from tqdm import tqdm

    from fidel.db.store import set_embeddings
    from fidel.retrieval.dense import encode, truncate

    start = time.perf_counter()
    with tqdm(total=len(todo), unit="chunk", desc="embedding") as bar:
        for i in range(0, len(todo), DB_BATCH):
            batch = todo[i : i + DB_BATCH]
            vectors = encode(model, [text for _, text in batch], batch_size=args.batch_size)
            set_embeddings(
                conn, [cid for cid, _ in batch], truncate(vectors, args.dim), embedding_model_id
            )
            conn.commit()
            bar.update(len(batch))
    return time.perf_counter() - start


def import_vectors(conn, todo, chunks, vectors, args, embedding_model_id) -> float:
    from tqdm import tqdm

    from fidel.db.store import set_embeddings
    from fidel.retrieval.dense import truncate

    row = {c.chunk_id: i for i, c in enumerate(chunks)}
    start = time.perf_counter()
    with tqdm(total=len(todo), unit="chunk", desc="importing") as bar:
        for i in range(0, len(todo), 1000):
            ids = [cid for cid, _ in todo[i : i + 1000]]
            batch = truncate(vectors[[row[cid] for cid in ids]], args.dim)
            set_embeddings(conn, ids, batch, embedding_model_id)
            conn.commit()
            bar.update(len(ids))
    return time.perf_counter() - start


def build_bm25(conn) -> tuple[int, float]:
    from fidel.db.store import all_chunks
    from fidel.retrieval.bm25 import BM25Index

    start = time.perf_counter()
    rows = all_chunks(conn)
    index = BM25Index.build([text for _, text in rows])
    index.save(BM25_DIR)
    (BM25_DIR / "chunk_ids.json").write_text(
        json.dumps([cid for cid, _ in rows]) + "\n", encoding="utf-8", newline="\n"
    )
    return len(rows), time.perf_counter() - start


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="first N articles only (no results written)")
    parser.add_argument("--model", default=settings.embed_model())
    parser.add_argument("--dim", type=int, default=settings.embed_dim(), help="vector size stored")
    parser.add_argument("--max-seq-length", type=int, help="override the model's max length")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--export-chunks", action="store_true", help=f"write {CHUNKS_EXPORT} + SHA-256, then stop"
    )
    mode.add_argument(
        "--import-embeddings",
        type=Path,
        metavar="DIR",
        help="use embeddings.npy + meta.json from notebooks/encode_wiki.ipynb instead of encoding",
    )
    args = parser.parse_args()
    full = args.limit is None
    start = time.perf_counter()

    # The tokenizer revision decides where chunks end, so it is pinned: for an import, to the
    # revision the embeddings were made with; otherwise to the model's current revision.
    if args.import_embeddings:
        meta_path = args.import_embeddings / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"missing {meta_path}")
        revision = json.loads(meta_path.read_text(encoding="utf-8"))["model_revision"]
    else:
        from fidel.retrieval.dense import resolve_revision

        revision = resolve_revision(args.model)
    count_tokens = token_counter(args.model, revision)
    tokenizer = f"{args.model}@{revision}"

    articles = load_articles(limit=args.limit)
    chunks = chunk_articles(articles, count_tokens)
    stats = chunk_stats(articles, chunks, count_tokens, tokenizer)
    chunk_seconds = time.perf_counter() - start
    print(f"{len(articles):,} articles -> {len(chunks):,} chunks ({chunk_seconds:.1f} s)")
    print_stats(stats)

    if args.export_chunks:
        sha = write_export(chunks)
        CHUNKS_META.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "model_revision": revision,
                    "max_tokens": MAX_TOKENS,
                    "words": [MIN_WORDS, MAX_WORDS],
                    "normalization": NORMALIZATION,
                    "n_chunks": len(chunks),
                    "chunks_sha256": sha,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote {CHUNKS_EXPORT} ({CHUNKS_EXPORT.stat().st_size:,} bytes) and {CHUNKS_META}")
        print(f"  SHA-256 {sha}\n  model revision for the notebook: {revision}")
        if full:
            update_stats("chunks", stats | {"chunks_jsonl_sha256": sha})
            print("wrote results/wiki_corpus.json and .md")
        return

    from fidel.db import connect, vector_dim
    from fidel.db.store import (
        chunks_to_embed,
        counts,
        delete_stale,
        merge_model_settings,
        model_id,
        upsert_chunks,
        upsert_documents,
    )

    dump = json.loads(DUMP_JSON.read_text(encoding="utf-8"))
    with connect() as conn:
        column_dim = vector_dim(conn)
        if column_dim != args.dim:
            raise SystemExit(
                f"chunks.embedding is vector({column_dim}) but --dim is {args.dim}: set EMBED_DIM "
                "before `poe migrate`, or pass the matching --dim"
            )
        t = time.perf_counter()
        upsert_documents(conn, articles, dump["date"])
        upsert_chunks(conn, chunks)
        stale_docs, stale_chunks = delete_stale(conn, chunks, all_documents=full)
        conn.commit()
        store_seconds = time.perf_counter() - t
        print(
            f"stored {len(chunks):,} chunks ({store_seconds:.1f} s); removed {stale_docs} "
            f"old documents and {stale_chunks} old chunks"
        )

        if args.import_embeddings:
            meta, vectors = read_imported(args.import_embeddings, chunks, args.model)
            max_seq_length = meta["max_seq_length"]
            source = {
                "source": "imported",
                "device": meta.get("device"),
                "chunks_sha256": meta["chunks_sha256"],
            }
        else:
            from fidel.retrieval.dense import load_model

            model = load_model(args.model, revision, args.max_seq_length, args.device)
            max_seq_length = model.max_seq_length
            source = {"source": "local", "device": args.device}
        mid = model_id(conn, args.model, revision, args.dim, max_seq_length, NORMALIZATION, source)
        if args.import_embeddings:
            # The row may come from an earlier run (e.g. a --limit run on CPU): record the import.
            settings_now = merge_model_settings(conn, mid, source)
            print(f"embedding_models row {mid}: settings {settings_now}")
        conn.commit()
        todo = chunks_to_embed(conn, [c.chunk_id for c in chunks], mid)
        print(
            f"model {args.model} @ {revision[:7]}, dim {args.dim}, max length {max_seq_length}: "
            f"{len(chunks) - len(todo):,} chunks already embedded, {len(todo):,} to go"
        )
        if args.import_embeddings:
            embed_seconds = import_vectors(conn, todo, chunks, vectors, args, mid)
        else:
            embed_seconds = embed_on_cpu(conn, todo, model, args, mid) if todo else 0.0

        n_bm25, bm25_seconds = build_bm25(conn)
        print(f"BM25 index over {n_bm25:,} stored chunks -> {BM25_DIR} ({bm25_seconds:.1f} s)")
        db = counts(conn, mid)

    total = time.perf_counter() - start
    index = {
        "model": args.model,
        "model_revision": revision,
        "dim": args.dim,
        "max_seq_length": max_seq_length,
        "embeddings": source["source"],
        "chunks_embedded_this_run": len(todo),
        "embed_or_import_seconds": round(embed_seconds, 1),
        "bm25_chunks": n_bm25,
        "bm25_seconds": round(bm25_seconds, 1),
        "store_seconds": round(store_seconds, 1),
        "indexing_seconds_total": round(total, 1),
        "db_documents": db["documents"],
        "db_chunks": db["chunks"],
        "db_chunks_embedded": db["embedded"],
    }
    if len(todo) and source["source"] == "local":
        index["cpu_chunks_per_second"] = round(len(todo) / embed_seconds, 2)
    print("index:")
    print_stats(index)
    if full:
        update_stats("chunks", stats | {"chunks_jsonl_sha256": export_sha256(chunks)})
        update_stats("index", index)
        print("wrote results/wiki_corpus.json and .md")


if __name__ == "__main__":
    main()
