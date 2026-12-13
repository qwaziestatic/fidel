"""Dense retrieval on the Amharic benchmark: encode, take the top 100 by cosine, score.

Every test query searches all 44,708 passages. Passage embeddings are cached under
data/bench/emb/<model>/ in shards, so a long CPU run can be stopped and resumed. A single
passages.npy made on a GPU (notebooks/encode_bench.ipynb) is picked up from the same folder.

    uv run python scripts/bench_dense.py                       # full run, writes results/
    uv run python scripts/bench_dense.py --limit 100           # quick check, prints only
    uv run python scripts/bench_dense.py --encode-only         # fill the cache, no scoring
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from fidel.eval.bench import BENCH_DIR, DATASET_REVISION, Benchmark, load_benchmark
from fidel.eval.metrics import evaluate
from fidel.eval.results import record

DEFAULT_MODEL = "rasyosef/roberta-amharic-text-embedding-base"
TOP_K = 100


def model_revision(model: str) -> str:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model).sha or "unknown"
    except Exception:
        return "unknown"


def cache_dir(model: str) -> Path:
    return BENCH_DIR / "emb" / model.replace("/", "__")


def check_meta(directory: Path, meta: dict) -> None:
    """Refuse to mix embeddings made with a different model, revision or settings."""
    path = directory / "meta.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        keys = ("model", "model_revision", "dataset_revision", "max_seq_length", "n_passages")
        diff = {k: (stored.get(k), meta[k]) for k in keys if stored.get(k) != meta[k]}
        if diff:
            raise SystemExit(f"{path} was made with different settings {diff}; delete the folder.")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def encode(model, texts: list[str], batch_size: int) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)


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
        np.save(shard, encode(model, chunk, args.batch_size))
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


def search(queries: np.ndarray, passages: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k passages per query by cosine (embeddings are unit length)."""
    import torch

    passages_t = torch.from_numpy(passages)
    out = []
    for start in range(0, len(queries), 256):
        scores = torch.from_numpy(queries[start : start + 256]) @ passages_t.T
        out.append(torch.topk(scores, k=min(k, scores.shape[1]), dim=1).indices.numpy())
    return np.concatenate(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="first N test queries, small corpus; no results")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--encode-only", action="store_true", help="fill the cache and stop")
    parser.add_argument("--name", help="row name in results (default: dense:<model>)")
    parser.add_argument("--note", help="note shown under the results table")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    bench = load_benchmark(limit=args.limit)
    print(bench.describe())
    model = SentenceTransformer(args.model, device=args.device)
    meta = {
        "model": args.model,
        "model_revision": model_revision(args.model),
        "dataset_revision": DATASET_REVISION,
        "max_seq_length": model.max_seq_length,
        "n_passages": len(bench.corpus),
        "normalized": True,
    }
    print(f"model {args.model} @ {meta['model_revision'][:7]}, max length {model.max_seq_length}")

    started = time.perf_counter()
    if bench.limited:
        passages = encode(model, bench.corpus, args.batch_size)
        seconds = time.perf_counter() - started
        rate = len(bench.corpus) / seconds
        timing = {"passages_per_second": round(rate, 1)}
        print(f"encoded {len(bench.corpus):,} passages in {seconds:.0f}s ({rate:.1f}/s)")
        print(f"estimate for all 44,708 passages: {44_708 / rate / 60:.0f} min")
    else:
        passages, timing = passage_embeddings(model, bench, args, meta)
    if args.encode_only:
        return

    queries = encode(model, bench.queries, args.batch_size)
    top = search(queries, passages, TOP_K)
    run = {
        qid: [bench.corpus_ids[i] for i in row]
        for qid, row in zip(bench.query_ids, top, strict=True)
    }
    scores = evaluate(run, bench.qrels)
    print("\n" + "  ".join(f"{k} {v:.4f}" for k, v in scores.items()))

    if bench.limited:
        print("(limited run: not written to results/)")
        return
    record(
        {
            "name": args.name or f"dense:{args.model.split('/')[-1]}",
            "model": args.model,
            "settings": {
                "dim": passages.shape[1],
                "max_seq_length": model.max_seq_length,
                "normalize_text": False,
            },
            "metrics": scores,
            "n_queries": len(bench.query_ids),
            "n_corpus": len(bench.corpus_ids),
            "model_revision": meta["model_revision"],
            "timing": timing,
            **({"note": args.note} if args.note else {}),
        }
    )
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
