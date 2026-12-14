"""Measure what each benchmark configuration costs on this machine's CPU.

For each named row of results/bench.json, in a fresh process that loads only what serving
needs (the BM25 index and/or the model + passage embeddings), answer the first 200 test queries
one at a time against the full 44,708-passage index, after 10 warm-up queries:

- p50 / p95 latency per query, end to end (tokenize or encode, search, fuse);
- peak RAM of that process.

For dense models, a second fresh process encodes 200 benchmark passages and reports
passages/second (BM25: passages indexed per second during its full build). Results are added
to the row's "cost" field and shown in results/bench.md.

    uv run python scripts/bench_cost.py bm25 dense:roberta-amharic-text-embedding-base
    uv run python scripts/bench_cost.py --all      # every row that can be measured here
    uv run python scripts/bench_cost.py --model-ram MODEL ...   # model alone, no vectors
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

N_LATENCY = 200
N_WARMUP = 10
N_ENCODE = 200

# Models whose latency and RAM are not measured on this laptop: their embeddings come from a
# GPU, and downloading them (~2.2 GB each) just for timing was ruled out. --all skips their
# rows, and hybrids built on them; naming a row explicitly still measures it.
NOT_MEASURED_HERE = (
    "intfloat/multilingual-e5-large-instruct",
    "Snowflake/snowflake-arctic-embed-l-v2.0",
)


# ---------------------------------------------------------------- child process (measuring)


def peak_ram_mb() -> float:
    """Peak resident memory of this process so far."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _load_dense(spec: dict):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    from fidel.retrieval.dense import truncate

    model = SentenceTransformer(spec["model"], device="cpu")
    model.max_seq_length = spec["max_seq_length"]
    directory = Path(spec["emb_dir"])
    single = directory / "passages.npy"
    if single.exists():
        passages = np.load(single)
    else:
        passages = np.concatenate([np.load(p) for p in sorted(directory.glob("passages-*.npy"))])
    return model, truncate(passages, spec["dim"])


def child_latency(spec: dict) -> dict:
    import numpy as np

    queries = json.loads(Path(spec["queries_file"]).read_text(encoding="utf-8"))
    bm25 = None
    use_dense = bool(spec.get("dense"))
    if spec.get("bm25_dir"):
        from fidel.retrieval.bm25 import BM25Index

        bm25 = BM25Index.load(Path(spec["bm25_dir"]))
    if use_dense:
        from fidel.retrieval.dense import encode, search, truncate

        model, passages = _load_dense(spec["dense"])
        dim, prefix = spec["dense"]["dim"], spec["dense"]["query_prefix"]

    def answer(query: str):
        lists = []
        if bm25 is not None:
            idx, scores = bm25.search([query], 100)
            lists.append([(int(i), float(s)) for i, s in zip(idx[0], scores[0], strict=True)])
        if use_dense:
            q = truncate(encode(model, [query], 1, prefix), dim)
            idx, scores = search(q, passages, 100)
            lists.append([(int(i), float(s)) for i, s in zip(idx[0], scores[0], strict=True)])
        if len(lists) == 2:
            from fidel.retrieval.hybrid import rrf, weighted_scores

            if spec["method"] == "rrf":
                ranked = [[d for d, _ in hits] for hits in lists]
                return rrf(ranked, k=spec["k"], weights=spec["weights"], limit=100)
            return weighted_scores(lists, weights=spec["weights"], limit=100)
        return lists[0]

    for query in queries[:N_WARMUP]:
        answer(query)
    times = []
    for query in queries[:N_LATENCY]:
        started = time.perf_counter()
        answer(query)
        times.append((time.perf_counter() - started) * 1000)
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "peak_ram_mb": round(peak_ram_mb(), 1),
        "latency_queries": len(times),
    }


def child_encode(spec: dict) -> dict:
    from sentence_transformers import SentenceTransformer

    from fidel.retrieval.dense import encode

    passages = json.loads(Path(spec["passages_file"]).read_text(encoding="utf-8"))
    model = SentenceTransformer(spec["model"], device="cpu")
    model.max_seq_length = spec["max_seq_length"]
    encode(model, passages[:4], 4, spec["passage_prefix"])  # warm-up
    started = time.perf_counter()
    encode(model, passages, 32, spec["passage_prefix"])
    seconds = time.perf_counter() - started
    return {
        "encode_passages_per_second": round(len(passages) / seconds, 2),
        "encode_sample": len(passages),
        "encode_peak_ram_mb": round(peak_ram_mb(), 1),
    }


def child_model_ram(spec: dict) -> dict:
    """Peak RAM with only the libraries loaded, or libraries + one model answering queries."""
    import sentence_transformers  # noqa: F401  (same imports as serving)
    import torch  # noqa: F401

    result = {"after_imports_mb": round(peak_ram_mb(), 1)}
    if spec.get("model"):
        from sentence_transformers import SentenceTransformer

        from fidel.retrieval.dense import encode

        queries = json.loads(Path(spec["queries_file"]).read_text(encoding="utf-8"))
        model = SentenceTransformer(spec["model"], device="cpu")
        for query in queries[:20]:
            encode(model, [query], 1)
        result["params_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    result["peak_ram_mb"] = round(peak_ram_mb(), 1)
    return result


def model_ram(models: list[str], queries_file: Path) -> None:
    """Write results/model_ram.json and .md: what the model alone costs in RAM, no vectors."""
    from fidel.eval.bench import N_ROWS
    from fidel.eval.results import RESULTS_DIR, git_commit

    rows = [
        {"model": "(libraries only: torch + sentence-transformers)"}
        | run_child("modelram", {"queries_file": str(queries_file)})
    ]
    for model in models:
        print(f"  {model} ...", flush=True)
        rows.append(
            {"model": model}
            | run_child("modelram", {"model": model, "queries_file": str(queries_file)})
        )
    vectors = {dim: round(N_ROWS * dim * 4 / 2**20, 1) for dim in (768, 512, 256)}
    data = {"rows": rows, "vector_mb_float32": vectors, "commit": git_commit()}
    (RESULTS_DIR / "model_ram.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        "# RAM: model vs vectors",
        "",
        "Generated by `scripts/bench_cost.py --model-ram` (fresh process per row, CPU, this",
        "laptop). Peak RAM of a process that imports torch + sentence-transformers, loads the",
        "model and encodes 20 test queries one at a time; no passage vectors loaded.",
        f"Commit {data['commit']}.",
        "",
        "| Model | Params (M) | Peak RAM MB |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r.get('params_millions', '–')} | {r['peak_ram_mb']:,.0f} |"
        )
    lines += [
        "",
        f"For comparison, the passage vectors for all {N_ROWS:,} passages (float32): "
        + ", ".join(f"{dim} dims = {mb:,.0f} MB" for dim, mb in vectors.items())
        + ".",
    ]
    (RESULTS_DIR / "model_ram.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    for r in rows:
        print(f"  {r}")
    print("wrote results/model_ram.json and results/model_ram.md")


# ---------------------------------------------------------------- parent process (planning)


def run_child(kind: str, spec: dict) -> dict:
    out = subprocess.run(
        [sys.executable, __file__, "--child", kind, json.dumps(spec)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONIOENCODING": "utf-8"},
    )
    if out.returncode != 0:
        raise SystemExit(f"{kind} measurement failed:\n{out.stderr[-3000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def measured_by_all(name: str, rows: dict[str, dict]) -> bool:
    """Whether --all measures this row: not if it uses a model in NOT_MEASURED_HERE."""
    row = rows[name]
    models = {row["model"]}
    dense_run = row.get("settings", {}).get("dense_run")
    if dense_run:
        models.add(rows[dense_run]["model"] if dense_run in rows else dense_run)
    return not models & set(NOT_MEASURED_HERE)


def dense_spec(row: dict) -> dict:
    from fidel.eval.bench import EMB_DIR

    settings = row["settings"]
    prefix = settings.get("query_prefix", "none")
    return {
        "model": row["model"],
        "dim": settings["dim"],
        "max_seq_length": settings["max_seq_length"],
        "query_prefix": "" if prefix == "none" else prefix,
        "passage_prefix": ""
        if settings.get("passage_prefix", "none") == "none"
        else settings["passage_prefix"],
        "emb_dir": str(EMB_DIR / row["model"].replace("/", "__")),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="row names in results/bench.json")
    parser.add_argument("--all", action="store_true", help="every row measurable on this machine")
    parser.add_argument(
        "--model-ram", nargs="+", metavar="MODEL", help="RAM of each model alone (no vectors)"
    )
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        kind, spec = args.child[0], json.loads(args.child[1])
        children = {"latency": child_latency, "encode": child_encode, "modelram": child_model_ram}
        result = children[kind](spec)
        print(json.dumps(result))
        return

    from fidel.eval.bench import BENCH_DIR, INDEX_DIR, load_benchmark, safe_name
    from fidel.eval.results import load_rows, record_cost

    rows = {r["name"]: r for r in load_rows()}
    if args.all:
        names = [n for n in rows if measured_by_all(n, rows)]
        for n in rows:
            if n not in names:
                print(f"skip {n}: model not measured on this machine (NOT_MEASURED_HERE)")
    else:
        names = args.names
    if not names and not args.model_ram:
        parser.error("give row names, --all or --model-ram")

    bench = load_benchmark()
    queries_file = BENCH_DIR / "cost_queries.json"
    passages_file = BENCH_DIR / "cost_passages.json"
    queries_file.write_text(json.dumps(bench.queries[:N_LATENCY], ensure_ascii=False), "utf-8")
    passages_file.write_text(json.dumps(bench.corpus[:N_ENCODE], ensure_ascii=False), "utf-8")
    if args.model_ram:
        model_ram(args.model_ram, queries_file)
        if not names:
            return
    import torch

    machine = {
        "cpu": platform.processor() or platform.machine(),
        "torch_threads": torch.get_num_threads(),
    }

    encode_speed: dict[str, dict] = {}  # model -> result, measured once per model + settings

    def encode_cost(spec: dict) -> dict:
        key = json.dumps([spec["model"], spec["max_seq_length"], spec["passage_prefix"]])
        if key not in encode_speed:
            print(f"  encoding {N_ENCODE} passages with {spec['model']} ...", flush=True)
            encode_speed[key] = run_child("encode", {**spec, "passages_file": str(passages_file)})
        return encode_speed[key]

    for name in names:
        row = rows.get(name)
        if row is None:
            print(f"skip {name}: no such row")
            continue
        spec: dict = {"queries_file": str(queries_file)}
        cost: dict = {}
        if row["model"] == "bm25":
            spec["bm25_dir"] = str(INDEX_DIR / safe_name(name))
            cost["encode_passages_per_second"] = round(
                row["n_corpus"] / row["timing"]["index_seconds"], 1
            )
        elif name.startswith("hybrid:"):
            settings = row["settings"]
            dense_row = rows[settings["dense_run"]]
            sparse_row = rows[settings["sparse_run"]]
            spec["bm25_dir"] = str(INDEX_DIR / safe_name(settings["sparse_run"]))
            spec["dense"] = dense_spec(dense_row)
            spec["method"] = settings["method"]
            spec["k"] = settings.get("k", 60)
            spec["weights"] = [float(w) for w in settings["weights(sparse,dense)"].split(",")]
            dense_speed = encode_cost(spec["dense"])["encode_passages_per_second"]
            bm25_seconds_per_passage = sparse_row["timing"]["index_seconds"] / row["n_corpus"]
            cost["encode_passages_per_second"] = round(
                1 / (1 / dense_speed + bm25_seconds_per_passage), 2
            )
        else:
            spec["dense"] = dense_spec(row)
            emb_dir = Path(spec["dense"]["emb_dir"])
            if not (emb_dir / "passages.npy").exists() and not list(emb_dir.glob("passages-*")):
                print(f"skip {name}: no passage embeddings in {emb_dir}")
                continue
            cost.update(encode_cost(spec["dense"]))

        if "bm25_dir" in spec and not Path(spec["bm25_dir"]).exists():
            print(f"skip {name}: no saved index in {spec['bm25_dir']} (re-run bench_bm25.py)")
            continue
        print(f"{name}: measuring latency and RAM ...", flush=True)
        cost.update(run_child("latency", spec))
        cost["machine"] = machine
        record_cost(name, cost)
        shown = {k: v for k, v in cost.items() if k != "machine"}
        print(f"  {shown}")
    print("wrote results/bench.json and results/bench.md")


if __name__ == "__main__":
    main()
