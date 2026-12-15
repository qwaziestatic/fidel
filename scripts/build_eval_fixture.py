"""Build the evaluation-gate fixture in tests/fixtures/eval/ (run locally, on purpose).

- bench: N_BENCH benchmark test queries picked with a fixed seed, each with its relevant
  passage, plus N_BENCH_DISTRACTORS other benchmark test passages, also seeded. Embeddings
  come from the full-benchmark run in data/bench/emb/ (scripts/bench_dense.py, Colab T4).
- wiki: N_WIKI accepted questions of the Wikipedia test split picked with a fixed seed, with
  their relevant chunks, plus N_WIKI_DISTRACTORS random chunks. Embeddings come from
  Postgres (the imported Colab T4 encodings).

Embeddings are stored as float16 at the dimension the Searcher uses. Passage texts are
stored as they are (gzipped JSONL); the gate applies the production text processing itself.
tokens.json holds today's BM25 tokens of every query and of some passages, for the gate's
tokenization check.

Needs data/bench/ (scripts/bench_load.py, bench_dense.py), the database and
data/evalset/reviewed.jsonl. After a rebuild, run `scripts/eval_gate.py --update-baseline`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from datetime import date

import numpy as np

from fidel import settings
from fidel.eval.bench import DATASET, DATASET_REVISION, EMB_DIR, load_rows, read_test_ids
from fidel.eval.gate import FIXTURE_DIR, expected_tokens, load_fixture, sha256
from fidel.evalset.store import EvalStore

SEED = 20261215
N_BENCH, N_BENCH_DISTRACTORS = 300, 1000
N_WIKI, N_WIKI_DISTRACTORS = 30, 1000
TOKENS = "tokens.json"


def write_meta(meta: dict) -> None:
    (FIXTURE_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def write_jsonl(path, records, gz: bool = False) -> None:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    if gz:  # mtime=0 so the same content always gives the same bytes (and hash)
        data = gzip.compress(data, compresslevel=9, mtime=0)
    path.write_bytes(data)


def bench_part(model: str, revision: str, dim: int) -> tuple[list, list, np.ndarray, dict]:
    emb_dir = EMB_DIR / model.replace("/", "__")  # as scripts/bench_dense.py names it
    emb_meta = json.loads((emb_dir / "meta.json").read_text(encoding="utf-8"))
    if (emb_meta["model_revision"], emb_meta["dataset_revision"]) != (revision, DATASET_REVISION):
        raise SystemExit(f"{emb_dir} was made with another model or dataset revision")
    rows = load_rows()
    queries_col, passages_col, links = rows["query"], rows["passage"], rows["link"]
    test_ids = read_test_ids()
    rng = random.Random(SEED)
    query_ids = rng.sample(test_ids, N_BENCH)
    chosen = set(query_ids)
    distractors = rng.sample([i for i in test_ids if i not in chosen], N_BENCH_DISTRACTORS)
    corpus = sorted(chosen | set(distractors))
    vectors = np.load(emb_dir / "passages.npy", mmap_mode="r")
    from fidel.retrieval.dense import truncate

    embeddings = truncate(np.asarray(vectors[corpus], dtype=np.float32), dim)
    queries = [{"id": str(q), "text": queries_col[q], "relevant": [str(q)]} for q in query_ids]
    passages = [{"id": str(i), "text": passages_col[i], "link": links[i]} for i in corpus]
    info = {
        "source": f"{DATASET} @ {DATASET_REVISION} (CC BY 4.0)",
        "query_pick": "random.Random(seed).sample(benchmark test query ids, n)",
        "distractor_pick": "then random.Random(same rng).sample(other test passages, n)",
        "embedding_source": (
            f"{emb_dir.relative_to(settings.ROOT).as_posix()} ({emb_meta['device']})"
        ),
    }
    return queries, passages, embeddings, info


def wiki_part(conn, model: str, revision: str, dim: int) -> tuple[list, list, np.ndarray, dict]:
    accepted = sorted(
        (r for r in EvalStore().reviewed() if r["status"] == "accepted" and r["split"] == "test"),
        key=lambda r: r["id"],
    )
    rng = random.Random(SEED)
    picked = rng.sample(accepted, N_WIKI)
    relevant = sorted({c for r in picked for c in r["relevant_chunk_ids"]})
    all_ids = [
        c
        for (c,) in conn.execute(
            "SELECT chunk_id FROM chunks ORDER BY page_id, chunk_index"
        ).fetchall()
    ]
    wanted = set(relevant)
    distractors = rng.sample([c for c in all_ids if c not in wanted], N_WIKI_DISTRACTORS)
    corpus = sorted(wanted | set(distractors), key=lambda c: tuple(map(int, c.rsplit("-", 1))))
    rows = conn.execute(
        """
        SELECT c.chunk_id, c.text, d.url, c.embedding, m.model, m.revision FROM chunks c
        JOIN documents d USING (page_id) JOIN embedding_models m ON m.id = c.embedding_model_id
        WHERE c.chunk_id = ANY(%s)
        """,
        (corpus,),
    ).fetchall()
    by_id = {r[0]: r for r in rows}
    if {(r[4], r[5]) for r in rows} != {(model, revision)}:
        raise SystemExit("some fixture chunks were embedded with another model or revision")
    from fidel.retrieval.dense import truncate

    embeddings = truncate(
        np.stack([by_id[c][3].to_numpy() for c in corpus]).astype(np.float32), dim
    )
    queries = [
        {
            "id": r["id"],
            "text": r["question"],
            "relevant": r["relevant_chunk_ids"],
            "origin": r["origin"],
        }
        for r in picked
    ]
    passages = [{"id": c, "text": by_id[c][1], "url": by_id[c][2]} for c in corpus]
    info = {
        "source": "Amharic Wikipedia, dump amwiki-20261201 (CC BY-SA 4.0); questions from "
        "data/evalset/reviewed.jsonl (accepted, test split)",
        "query_pick": "random.Random(seed).sample(accepted test questions sorted by id, n)",
        "distractor_pick": "then random.Random(same rng).sample(other chunks, n)",
        "embedding_source": "Postgres chunks.embedding (imported Colab T4 encodings)",
    }
    return queries, passages, embeddings, info


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()

    from fidel.db import connect

    model, dim = settings.embed_model(), settings.embed_dim()
    conn = connect(autocommit=True)
    ((revision, max_seq_length),) = conn.execute(
        "SELECT revision, max_seq_length FROM embedding_models WHERE model = %s AND dim = %s "
        "ORDER BY id DESC LIMIT 1",
        (model, dim),
    ).fetchall()

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "built": date.today().isoformat(),
        "seed": SEED,
        "model": model,
        "model_revision": revision,
        "max_seq_length": max_seq_length,
        "dim": dim,
        "embedding_dtype": "float16",
        "sets": [],
        "files": {},
    }
    parts = {
        "bench": (bench_part(model, revision, dim), "recall@10"),
        "wiki": (wiki_part(conn, model, revision, dim), "hit@10"),
    }
    for name, ((queries, passages, embeddings, info), second) in parts.items():
        files = {
            "queries": f"{name}_queries.jsonl",
            "passages": f"{name}_passages.jsonl.gz",
            "embeddings": f"{name}_passages.f16.npy",
        }
        write_jsonl(FIXTURE_DIR / files["queries"], queries)
        write_jsonl(FIXTURE_DIR / files["passages"], passages, gz=True)
        np.save(FIXTURE_DIR / files["embeddings"], embeddings.astype(np.float16))
        meta["sets"].append(
            {
                "name": name,
                "second_metric": second,
                **files,
                "n_queries": len(queries),
                "n_passages": len(passages),
                **info,
            }
        )
        print(f"{name}: {len(queries)} queries, {len(passages)} passages")
    for spec in meta["sets"]:
        for key in ("queries", "passages", "embeddings"):
            meta["files"][spec[key]] = sha256(FIXTURE_DIR / spec[key])
    write_meta(meta)

    # The BM25 tokens of all queries and some passages, as today's code makes them.
    _, sets = load_fixture(FIXTURE_DIR)
    tokens = expected_tokens(sets)
    (FIXTURE_DIR / TOKENS).write_text(
        json.dumps(tokens, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    meta["tokens"] = TOKENS
    meta["files"][TOKENS] = sha256(FIXTURE_DIR / TOKENS)
    write_meta(meta)
    print(f"Wrote {FIXTURE_DIR}. Now run: uv run python scripts/eval_gate.py --update-baseline")


if __name__ == "__main__":
    main()
