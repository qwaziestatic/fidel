"""Write benchmark results to results/bench.json and render results/bench.md from it.

Numbers in results/ are only ever written by scripts. bench.json is the source of truth;
bench.md is regenerated from it on every write.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from fidel.eval.metrics import DEFAULT_METRICS

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "results"
BENCH_JSON = RESULTS_DIR / "bench.json"
BENCH_MD = RESULTS_DIR / "bench.md"

#: Published numbers on this same test split, for comparison only. Keys are the
#: ``compare_to`` value a script puts on its row. Missing metrics are not published.
PUBLISHED = {
    # Paper repo README; the model card reports MRR@10 0.7747 (README also lists 0.755).
    "rasyosef/roberta-amharic-text-embedding-base": {
        "mrr@10": 0.775,
        "ndcg@10": 0.808,
        "recall@10": 0.913,
        "recall@50": 0.964,
        "recall@100": 0.979,
    },
    # Model card of the base model, 256-dim (Matryoshka) evaluation.
    "rasyosef/roberta-amharic-text-embedding-base@256": {
        "mrr@10": 0.7686,
        "ndcg@10": 0.8024,
        "recall@10": 0.9072,
    },
    # Paper repo, baselines/embedding_models/evaluate_amharic_multilingual_embeddings.ipynb
    # (results cells); the README table agrees.
    "rasyosef/roberta-amharic-text-embedding-medium": {
        "mrr@10": 0.735,
        "ndcg@10": 0.771,
        "recall@10": 0.884,
        "recall@50": 0.955,
        "recall@100": 0.971,
    },
    "intfloat/multilingual-e5-large-instruct": {
        "mrr@10": 0.672,
        "ndcg@10": 0.709,
        "recall@10": 0.825,
        "recall@50": 0.911,
        "recall@100": 0.931,
    },
    "Snowflake/snowflake-arctic-embed-l-v2.0": {
        "mrr@10": 0.659,
        "ndcg@10": 0.701,
        "recall@10": 0.831,
        "recall@50": 0.922,
        "recall@100": 0.942,
    },
    # Paper repo README (see the caveat below).
    "bm25": {
        "mrr@10": 0.657,
        "ndcg@10": 0.682,
        "recall@10": 0.774,
        "recall@50": 0.847,
        "recall@100": 0.871,
    },
}
PUBLISHED_SOURCE = (
    "https://github.com/kidist-amde/amharic-ir-benchmarks (README and "
    "evaluate_amharic_multilingual_embeddings.ipynb); 256-dim: the base model's card"
)
#: Optional hand-written analysis, shown under the tables. The only prose in bench.md.
LEARNED_MD = RESULTS_DIR / "bench_learned.md"

#: Why a published number is not a like-for-like target. Shown under the comparison table.
PUBLISHED_CAVEATS = {
    "bm25": (
        "Not comparable, so the BM25 gap is not part of the 'within 0.01' reproduction check. "
        "The paper's BM25 notebook (baselines/bm25_retriever/run_bm25.ipynb) searched its own "
        "~49,800-passage collection with a 39,729-query file built by "
        "data/prepare_amharic_passage_dataset.ipynb, not this 44,708-passage dataset and its "
        "4,471-query test split. The reproduction check is the dense model against its model "
        "card (MRR@10 0.7747)."
    ),
}


def git_commit(root: Path = ROOT) -> str:
    """Short commit hash, with -dirty if tracked files have uncommitted changes.

    Changes under results/ are ignored: they are what these scripts write, so counting them
    would mark every row after the first one of a session as dirty.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def load_rows(path: Path = BENCH_JSON) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def record(
    row: dict,
    json_path: Path = BENCH_JSON,
    md_path: Path = BENCH_MD,
) -> None:
    """Add or replace (by ``row["name"]``) one result row, then re-render the markdown.

    ``row`` needs: name, model, settings (dict), metrics (dict), n_queries, n_corpus.
    Date and git commit are added here.
    """
    row = {
        **row,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "commit": git_commit(),
    }
    rows = [r for r in load_rows(json_path) if r["name"] != row["name"]] + [row]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    md_path.write_text(
        render_markdown(rows, md_path.with_name(LEARNED_MD.name)), encoding="utf-8", newline="\n"
    )


def _cell(value) -> str:
    """Text safe inside a markdown table cell (prompts can hold newlines)."""
    return str(value).replace("\n", "\\n").replace("|", "\\|")


def _settings(settings: dict) -> str:
    return ", ".join(f"{k}={_cell(v)}" for k, v in settings.items()) or "-"


#: The metric the significance test is run on (the paper's headline metric).
SIG_METRIC = "mrr@10"


def _dagger(row: dict) -> str:
    sig = row.get("significance")
    return " †" if sig and sig["significant"] else ""


def _cost(row: dict, key: str, fmt: str) -> str:
    value = row.get("cost", {}).get(key)
    return format(value, fmt) if value is not None else "–"


def render_markdown(rows: list[dict], learned_path: Path | None = None) -> str:
    learned_path = learned_path or LEARNED_MD
    metrics = list(DEFAULT_METRICS)
    head = ["Config", *metrics, "p50 ms", "p95 ms", "Peak RAM MB", "CPU passages/s", "Commit"]
    lines = [
        "# Benchmark: Amharic passage retrieval",
        "",
        "Generated by `scripts/bench_*.py` from `results/bench.json`. Do not edit by hand.",
        "",
        "Test split: 10% of rasyosef/amharic-passage-retrieval-dataset (revision 3ef7092),",
        "stratified by category, seed 16, as in the paper's training notebooks. Every query",
        "searches all 44,708 passages.",
        "",
        "Cost columns (`scripts/bench_cost.py`, this laptop: Intel i5-8365U, 4 cores, no GPU):",
        "p50/p95 = latency of one query end to end (encode + search + fuse) against the full",
        "index; Peak RAM = peak memory of a fresh process holding the index (and model) and",
        "answering those queries; CPU passages/s = passages indexed per second on CPU",
        "(dense: encoding 200 benchmark passages with the model; BM25: tokenizing + indexing",
        "during the full build; hybrid: both). Single runs on a laptop: treat small latency",
        "differences as noise.",
        "– = not measured yet. † = MRR@10 differs significantly from the baseline (see",
        "Significance).",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for r in rows:
        cells = [
            r["name"],
            *(f"{r['metrics'][m]:.3f}" + (_dagger(r) if m == SIG_METRIC else "") for m in metrics),
            _cost(r, "p50_ms", ".1f"),
            _cost(r, "p95_ms", ".1f"),
            _cost(r, "peak_ram_mb", ",.0f"),
            _cost(r, "encode_passages_per_second", ".1f"),
            r["commit"],
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Settings",
        "",
        "| Config | Model | Settings | Queries | Passages | Date |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [
            r["name"],
            r["model"],
            _settings(r["settings"]),
            f"{r['n_queries']:,}",
            f"{r['n_corpus']:,}",
            r["date"],
        ]
        lines.append("| " + " | ".join(cells) + " |")

    compared = [r for r in rows if r.get("compare_to") in PUBLISHED]
    if compared:
        lines += [
            "",
            "## Compared with the published numbers",
            "",
            f"Published: {PUBLISHED_SOURCE}. Cells show ours / published (difference).",
            "",
            "| Config | " + " | ".join(metrics) + " |",
            "|" + "---|" * (len(metrics) + 1),
        ]
        for r in compared:
            published = PUBLISHED[r["compare_to"]]
            cells = []
            for m in metrics:
                ours, theirs = r["metrics"][m], published.get(m)
                cells.append(
                    f"{ours:.3f} / {theirs:.3f} ({ours - theirs:+.3f})"
                    if theirs is not None
                    else f"{ours:.3f} / –"
                )
            lines.append(f"| {r['name']} | " + " | ".join(cells) + " |")
        caveats = sorted({r["compare_to"] for r in compared} & PUBLISHED_CAVEATS.keys())
        if caveats:
            lines.append("")
            lines += [f"- **Published {m}**: {PUBLISHED_CAVEATS[m]}" for m in caveats]

    tested = [r for r in rows if r.get("significance")]
    if tested:
        sig = tested[0]["significance"]
        lines += [
            "",
            f"## Significance vs {sig['baseline']}",
            "",
            f"Per-query {SIG_METRIC} on the same {sig['n_queries']:,} queries (`scripts/"
            "bench_significance.py`). Δ = row minus baseline. p = two-sided paired t-test, as in",
            f"the paper (significant at p < 0.05, no multiple-comparison correction). 95% CI ="
            f" bootstrap over queries ({sig['n_bootstrap']:,} resamples, seed {sig['seed']}).",
            "Better / worse = queries where the row's reciprocal rank is higher / lower.",
            "",
            f"| Config | Δ {SIG_METRIC} | 95% CI | p | Better / worse | Significant |",
            "|---|---|---|---|---|---|",
        ]
        for r in tested:
            g = r["significance"]
            low, high = g["ci95"]
            p_text = f"{g['p']:.2g}" if g["p"] >= 1e-4 else "<1e-4"
            cells = [
                r["name"],
                f"{g['diff']:+.4f}",
                f"[{low:+.4f}, {high:+.4f}]",
                p_text,
                f"{g['better']:,} / {g['worse']:,}",
                "yes †" if g["significant"] else "no",
            ]
            lines.append("| " + " | ".join(cells) + " |")

    notes = [r for r in rows if r.get("note")]
    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- **{r['name']}**: {r['note']}" for r in notes]

    if learned_path.exists():
        lines += ["", learned_path.read_text(encoding="utf-8").strip()]
    return "\n".join(lines) + "\n"


def update_rows(
    updates: dict[str, dict], json_path: Path = BENCH_JSON, md_path: Path = BENCH_MD
) -> None:
    """Merge fields into existing rows (``{name: {field: value}}``), then re-render.

    A dict value is merged into the row's existing dict for that field (cost measurements
    add up); anything else replaces it.
    """
    rows = load_rows(json_path)
    by_name = {r["name"]: r for r in rows}
    for name, fields in updates.items():
        if name not in by_name:
            raise SystemExit(f"no row named {name!r} in {json_path}: run its bench script first")
        for field, value in fields.items():
            old = by_name[name].get(field)
            merge = isinstance(value, dict) and isinstance(old, dict) and field == "cost"
            by_name[name][field] = {**old, **value} if merge else value
    json_path.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    md_path.write_text(
        render_markdown(rows, md_path.with_name(LEARNED_MD.name)), encoding="utf-8", newline="\n"
    )


def record_cost(name: str, cost: dict, json_path: Path = BENCH_JSON, md_path: Path = BENCH_MD):
    """Attach latency / RAM / speed measurements to an existing row, then re-render."""
    update_rows({name: {"cost": cost}}, json_path, md_path)
