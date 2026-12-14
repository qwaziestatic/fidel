"""Score retrieval on the Wikipedia evaluation set (used by scripts/eval_wiki.py).

Per question and per mode, from the top 10 chunks:

- chunk level: a hit is any chunk marked relevant (the gold chunk or one marked as also
  answering). MRR@10 = 1 / rank of the first hit; Hit@10 = 1 if any hit is in the top 10
  (averaged: the share of questions answered by some top-10 chunk). It is not Recall@10, the
  share of relevant chunks found, because a question can have several relevant chunks.
- article level: a hit is any chunk of an article that holds a relevant chunk. Ranks are
  chunk ranks (several chunks of one article are not merged).

Each mode is compared with hybrid weighted on the same questions (paired t-test and 95%
bootstrap interval, fidel.eval.significance). With about 100 questions the intervals are
wide; verdict() says so plainly instead of reading a winner into noise.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

from fidel.evalset.store import group_of, overlap_band, page_of

MODES = ("bm25", "bm25:no-fold", "dense", "hybrid:weighted", "hybrid:rrf")
BASELINE = "hybrid:weighted"
K = 10
METRICS = ("chunk_mrr@10", "chunk_hit@10", "article_mrr@10", "article_hit@10")
WIDE = 0.10  # an interval wider than this that includes 0 cannot tell the modes apart


def score(ranking: Sequence[str], relevant_chunk_ids: Sequence[str], k: int = K) -> dict:
    top = list(ranking[:k])
    chunks = set(relevant_chunk_ids)
    pages = {page_of(c) for c in chunks}

    def first(hit: Callable[[str], bool]) -> float:
        return next((1.0 / rank for rank, cid in enumerate(top, 1) if hit(cid)), 0.0)

    chunk_mrr = first(lambda c: c in chunks)
    article_mrr = first(lambda c: page_of(c) in pages)
    return {
        "chunk_mrr@10": chunk_mrr,
        "chunk_hit@10": float(chunk_mrr > 0),
        "article_mrr@10": article_mrr,
        "article_hit@10": float(article_mrr > 0),
    }


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(per_question: dict[str, list[dict]]) -> dict[str, dict]:
    """mode -> metric -> mean over questions."""
    return {
        mode: {m: mean([s[m] for s in scores]) for m in METRICS}
        for mode, scores in per_question.items()
    }


def verdict(cmp: dict | None, wide: float = WIDE) -> str:
    if cmp is None:
        return "too few questions to compare (need at least 2)"
    low, high = cmp["ci95"]
    width = high - low
    if low > 0:
        return f"better than {BASELINE}: the 95% interval lies above 0"
    if high < 0:
        return f"worse than {BASELINE}: the 95% interval lies below 0"
    if width > wide:
        return (
            f"too wide to conclude anything: the interval includes 0 and spans {width:.3f}; "
            "a real difference of that size could be hiding in it"
        )
    return f"no difference shown; a difference beyond {max(-low, high):.3f} either way is unlikely"


def compare(per_question: dict[str, list[dict]], baseline: str = BASELINE) -> dict:
    """mode -> metric -> paired comparison with the baseline (plus a verdict)."""
    from fidel.eval.significance import paired_comparison

    base = per_question[baseline]
    out: dict[str, dict] = {}
    for mode, scores in per_question.items():
        if mode == baseline:
            continue
        out[mode] = {}
        for metric in METRICS:
            cmp = None
            if len(scores) >= 2:
                cmp = paired_comparison([s[metric] for s in base], [s[metric] for s in scores])
            out[mode][metric] = {**(cmp or {}), "verdict": verdict(cmp)}
    return out


def breakdown(
    records: Sequence[dict], per_question: dict[str, list[dict]], key: Callable[[dict], str]
) -> list[dict]:
    """Rows of {group, n, too_easy, <mode>: mean chunk MRR@10}, groups sorted by name."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, record in enumerate(records):
        groups[key(record)].append(i)
    rows = []
    for name in sorted(groups):
        idx = groups[name]
        row = {
            "group": name,
            "n": len(idx),
            "too_easy": sum(bool(records[i].get("too_easy")) for i in idx),
        }
        for mode, scores in per_question.items():
            row[mode] = mean([scores[i]["chunk_mrr@10"] for i in idx])
        rows.append(row)
    return rows


def breakdowns(records: Sequence[dict], per_question: dict[str, list[dict]]) -> dict:
    return {
        "origin": breakdown(records, per_question, group_of),
        "topic": breakdown(records, per_question, lambda r: r.get("topic") or "other"),
        "overlap": breakdown(records, per_question, lambda r: overlap_band(r["overlap"])),
    }


# --------------------------------------------------------------------------- markdown


def _num(value, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def render_markdown(result: dict) -> str:
    meta = result["meta"]
    n = meta["n_questions"]
    lines = [
        "# Retrieval on Amharic Wikipedia: Fidel's own evaluation set",
        "",
        "Written by `scripts/eval_wiki.py`. Do not edit by hand.",
        "",
        f"- Split: **{meta['split']}**, {n} accepted question(s) "
        f"(all splits: {meta['counts_by_split']})",
        f"- Questions: `data/evalset/reviewed.jsonl` (sha256 `{meta['reviewed_sha256'][:12]}…`); "
        f"dev/test split seed {meta['split_seed']}",
        f"- Corpus: {meta['dump']}, {meta['n_chunks']:,} chunks; dense model "
        f"`{meta['dense_model']}` @ `{meta['dense_revision'][:7]}`",
        f"- Hybrid: top {meta['candidates']} per retriever; weighted = min-max scores, "
        f"weights {meta['weights']}; RRF k = {meta['rrf_k']}",
        f"- Commit `{meta['commit']}`, {meta['date']}",
        "",
    ]
    if n == 0:
        lines += ["No accepted questions in this split yet.", ""]
        return "\n".join(lines)

    lines += [
        "## Results",
        "",
        "Chunk level: a hit is any chunk marked relevant. Article level: any chunk of an article",
        "that holds a relevant chunk.",
        "",
        "| mode | chunk MRR@10 | chunk Hit@10 | article MRR@10 | article Hit@10 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mode, m in result["summary"].items():
        cells = " | ".join(_num(m[k]) for k in METRICS)
        lines.append(f"| {mode} | {cells} |")
    lines += [
        "",
        "Hit@10: share of questions with at least one relevant chunk (or article) in the top 10.",
        "The benchmark in results/bench.md reports Recall@10 instead; there each question has",
        "exactly one relevant passage, so the two are the same.",
    ]

    comparable = any("diff" in c for m in result["comparisons"].values() for c in m.values())
    lines += ["", f"## Compared with {BASELINE}", ""]
    if not comparable:
        lines.append(verdict(None).capitalize() + ".")
    else:
        lines += _comparison_table(result)
    return "\n".join(lines + _breakdown_sections(result))


def _comparison_table(result: dict) -> list[str]:
    lines = [
        "Difference = mode minus hybrid weighted, on the same questions; 95% bootstrap interval",
        "(10,000 resamples, seed 0) and paired t-test p-value. No correction for multiple",
        f"comparisons. An interval that includes 0 and is wider than {WIDE} is called too wide",
        "to conclude anything.",
        "",
        "| mode | metric | difference | 95% interval | p | reading |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for mode, metrics in result["comparisons"].items():
        for metric, c in metrics.items():
            if "diff" in c:
                interval = f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
                lines.append(
                    f"| {mode} | {metric} | {c['diff']:+.3f} | {interval} | {c['p']:.3f} | "
                    f"{c['verdict']} |"
                )
            else:
                lines.append(f"| {mode} | {metric} | – | – | – | {c['verdict']} |")
    return lines


def _breakdown_sections(result: dict) -> list[str]:
    lines: list[str] = []
    modes = list(result["summary"])
    titles = {
        "origin": "By origin",
        "topic": "By topic",
        "overlap": 'By word overlap with the gold chunk, next to the reviewer\'s "too easy" flag',
    }
    for name, rows in result["breakdowns"].items():
        lines += [
            "",
            f"## {titles[name]}",
            "",
            "Chunk MRR@10 per group. Small groups say little on their own.",
            "",
            "| group | n | too easy | " + " | ".join(modes) + " |",
            "| --- | --- | --- | " + " | ".join("---" for _ in modes) + " |",
        ]
        for row in rows:
            cells = " | ".join(_num(row[m]) for m in modes)
            lines.append(f"| {row['group']} | {row['n']} | {row['too_easy']} | {cells} |")
    lines.append("")
    return lines
