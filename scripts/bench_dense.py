"""Dense retrieval on the Amharic benchmark: encode, take the top 100 by cosine, score.

Every test query searches all 44,708 passages. Passage embeddings are cached under
data/bench/emb/<model>/ in shards, so a long CPU run can be stopped and resumed. A single
passages.npy made on a GPU (notebooks/encode_bench.ipynb) is picked up from the same folder.

    uv run python scripts/bench_dense.py                       # full run, writes results/
    uv run python scripts/bench_dense.py --dim 256             # Matryoshka: first 256 values
    uv run python scripts/bench_dense.py --limit 100           # quick check, prints only
    uv run python scripts/bench_dense.py --encode-only         # fill the cache, no scoring
    uv run python scripts/bench_dense.py --precomputed-only    # never load the model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from fidel.eval.bench import (
    DATASET_REVISION,
    EMB_DIR,
    TEST_IDS_PATH,
    TOP_K,
    Benchmark,
    load_benchmark,
    run_from_indices,
    save_run,
)
from fidel.eval.metrics import evaluate
from fidel.eval.results import record
from fidel.retrieval.dense import encode, search, truncate

DEFAULT_MODEL = "rasyosef/roberta-amharic-text-embedding-base"
META_KEYS = (
    "model",
    "model_revision",
    "dataset_revision",
    "max_seq_length",
    "n_passages",
    "passage_prefix",
)


def model_revision(model: str) -> str:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model).sha or "unknown"
    except Exception:
        return "unknown"


PROMPTED_FILE = "queries-prompted.npy"


def read_meta(directory: Path) -> dict | None:
    path = directory / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def precomputed_queries(directory: Path, stored: dict | None, prefix: str) -> Path | None:
    """The query embeddings file made with exactly this prompt, for exactly our test split."""
    if not stored or "query_files" not in stored:
        return None
    expected = hashlib.sha256(TEST_IDS_PATH.read_bytes()).hexdigest()
    if stored.get("test_ids_sha256") != expected:
        raise SystemExit(
            f"{directory / 'meta.json'}: query embeddings were made for a different test split "
            f"(sha256 {stored.get('test_ids_sha256')}, ours {expected})"
        )
    for name, prompt in stored["query_files"].items():
        if prompt == prefix and (directory / name).exists():
            return directory / name
    return None


def cache_dir(model: str) -> Path:
    return EMB_DIR / model.replace("/", "__")


def check_meta(directory: Path, meta: dict) -> None:
    """Refuse to mix embeddings made with a different model, revision or settings."""
    path = directory / "meta.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored.setdefault("passage_prefix", "")
        diff = {k: (stored.get(k), meta[k]) for k in META_KEYS if stored.get(k) != meta[k]}
        if diff:
            raise SystemExit(f"{path} was made with different settings {diff} (stored, now).")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def passage_embeddings(model, bench: Benchmark, args, meta: dict) -> tuple[np.ndarray, dict]:
    """Full corpus: from cache (single file or shards), encoding missing shards."""
    directory = cache_dir(args.model)
    check_meta(directory, meta)
    single = directory / "passages.npy"
    if single.exists():
        print(f"using precomputed {single}")
        return np.load(single), {"source": "precomputed passages.npy"}

    n, size = len(bench.corpus), args.shard_size
    shards = range(0, n, size)
    todo = [s for s in shards if not (directory / f"passages-{s // size:05d}.npy").exists()]
    print(f"{len(shards) - len(todo)}/{len(shards)} shards cached; encoding {len(todo)}")
    encoded, started = 0, time.perf_counter()
    for start in todo:
        chunk = bench.corpus[start : start + size]
        shard = directory / f"passages-{start // size:05d}.npy"
        np.save(shard, encode(model, chunk, args.batch_size, args.passage_prefix))
        encoded += len(chunk)
        rate = encoded / (time.perf_counter() - started)
        minutes_left = (sum(min(size, n - s) for s in todo) - encoded) / rate / 60
        print(f"  {start + len(chunk):>6,}/{n:,}  {rate:5.1f}/s  ~{minutes_left:.0f} min left")
    timing = {}
    if encoded:
        seconds = time.perf_counter() - started
        timing = {"encoded_passages": encoded, "seconds": round(seconds, 1)}
        timing["passages_per_second"] = round(encoded / seconds, 1)
    shards_data = [np.load(directory / f"passages-{s // size:05d}.npy") for s in shards]
    return np.concatenate(shards_data), timing


def default_name(args) -> str:
    name = f"dense:{args.model.split('/')[-1]}"
    if args.dim:
        name += f"@{args.dim}"
    if args.query_prefix or args.passage_prefix:
        name += "+prompts"
    return name


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dim", type=int, help="truncate embeddings to the first N values")
    parser.add_argument("--max-seq-length", type=int, help="override the model's max length")
    parser.add_argument("--query-prefix", default="", help="text put before every query")
    parser.add_argument(
        "--query-set",
        choices=["plain", "prompted"],
        default="plain",
        help="precomputed queries to use: plain = queries.npy, prompted = queries-prompted.npy "
        "(its prompt is read from meta.json)",
    )
    parser.add_argument("--passage-prefix", default="", help="text put before every passage")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="first N test queries, small corpus; no results")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--encode-only", action="store_true", help="fill the cache and stop")
    parser.add_argument(
        "--precomputed-only",
        action="store_true",
        help="use only precomputed passages.npy + query embeddings; fail rather than load the "
        "model (no download, no CPU encoding)",
    )
    parser.add_argument("--name", help="row name in results (default: dense:<model>[@dim])")
    parser.add_argument("--note", help="note shown under the results table")
    args = parser.parse_args()
    if args.precomputed_only and (args.limit or args.encode_only):
        raise SystemExit("--precomputed-only cannot be combined with --limit or --encode-only")

    bench = load_benchmark(limit=args.limit)
    print(bench.describe())
    directory = cache_dir(args.model)
    stored = read_meta(directory)
    if args.query_set == "prompted":
        prompt = (stored or {}).get("query_files", {}).get(PROMPTED_FILE)
        if prompt is None:
            raise SystemExit(f"--query-set prompted needs {PROMPTED_FILE} listed in meta.json")
        if args.query_prefix and args.query_prefix != prompt:
            raise SystemExit("--query-prefix differs from the prompt in meta.json")
        args.query_prefix = prompt
    query_file = precomputed_queries(directory, stored, args.query_prefix)
    use_model = (
        bench.limited
        or args.encode_only
        or query_file is None
        or not (directory / "passages.npy").exists()
    )

    if use_model and args.precomputed_only:
        missing = "passages.npy" if not (directory / "passages.npy").exists() else "query file"
        raise SystemExit(
            f"--precomputed-only: no usable {missing} in {directory} for these settings "
            "(encode it with notebooks/encode_bench.ipynb); not loading the model"
        )

    model = None
    if use_model:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model, device=args.device)
        if args.max_seq_length:
            model.max_seq_length = args.max_seq_length
        max_seq_length = model.max_seq_length
    else:
        max_seq_length = args.max_seq_length or stored["max_seq_length"]
    meta = {
        "model": args.model,
        "model_revision": model_revision(args.model),
        "dataset_revision": DATASET_REVISION,
        "max_seq_length": max_seq_length,
        "n_passages": len(bench.corpus),
        "passage_prefix": args.passage_prefix,
        "normalized": True,
    }
    print(f"model {args.model} @ {meta['model_revision'][:7]}, max length {max_seq_length}")

    started = time.perf_counter()
    if bench.limited:
        passages = encode(model, bench.corpus, args.batch_size, args.passage_prefix)
        seconds = time.perf_counter() - started
        rate = len(bench.corpus) / seconds
        timing = {"passages_per_second": round(rate, 1)}
        print(f"encoded {len(bench.corpus):,} passages in {seconds:.0f}s ({rate:.1f}/s)")
        print(f"estimate for all 44,708 passages: {44_708 / rate / 60:.0f} min")
    else:
        passages, timing = passage_embeddings(model, bench, args, meta)
    if args.encode_only:
        return

    passages = truncate(passages, args.dim)
    if query_file is not None and not bench.limited:
        queries = np.load(query_file)
        if queries.shape[0] != len(bench.query_ids):
            raise SystemExit(
                f"{query_file} has {queries.shape[0]} rows, expected {len(bench.query_ids)}"
            )
        print(f"using precomputed {query_file}")
        timing["query_embeddings"] = f"precomputed {query_file.name}"
        queries = truncate(queries, args.dim)
    else:
        started = time.perf_counter()
        encoded = encode(model, bench.queries, args.batch_size, args.query_prefix)
        queries = truncate(encoded, args.dim)
        timing["query_encode_seconds"] = round(time.perf_counter() - started, 1)
    indices, scores = search(queries, passages, TOP_K)
    metrics = evaluate(run_from_indices(bench, indices), bench.qrels)
    print("\n" + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    if bench.limited:
        print("(limited run: not written to results/)")
        return
    name = args.name or default_name(args)
    save_run(name, bench, indices, scores)
    # The paper used no prompts; its max length is set with --max-seq-length (e.g. 1024 for
    # Arctic) and shown in the settings, so it doesn't decide comparability here.
    paper_settings = not (args.query_prefix or args.passage_prefix)
    record(
        {
            "name": name,
            "model": args.model,
            "settings": {
                "dim": passages.shape[1],
                "max_seq_length": max_seq_length,
                "query_prefix": args.query_prefix or "none",
                "passage_prefix": args.passage_prefix or "none",
            },
            "metrics": metrics,
            "n_queries": len(bench.query_ids),
            "n_corpus": len(bench.corpus_ids),
            "model_revision": meta["model_revision"],
            "timing": timing,
            **(
                {"compare_to": args.model + (f"@{args.dim}" if args.dim else "")}
                if paper_settings
                else {}
            ),
            **({"note": args.note} if args.note else {}),
        }
    )
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
