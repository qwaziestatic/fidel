"""Where does homophone folding help or hurt BM25? Per-query comparison of bm25 vs bm25:no-fold.

For each test query: the rank of the right passage with folding (bm25) and without
(bm25:no-fold), from the saved runs. Counts queries where folding moves it up, down or not at
all, then lists the largest changes among queries that contain a word folding changes, with:

- the query words folding changes (original → folded);
- how the right passage spells those words;
- for "hurt" cases, how folding's new top passage spells them (if it isn't the right one).

Writes results/folding_analysis.md. Changes no defaults.

    uv run python scripts/analyze_folding.py
"""

from __future__ import annotations

import sys
from collections import defaultdict

from fidel.eval.bench import load_benchmark, load_run_dict
from fidel.eval.results import RESULTS_DIR
from fidel.text.normalize import NormalizeConfig, normalize, tokenize_bm25

N_EXAMPLES = 15
NO_FOLD = NormalizeConfig(fold_homophones=False)
OUT = RESULTS_DIR / "folding_analysis.md"

# Human review of the examples, written into the report on every run. It applies only to the
# examples it was given: if a re-run picks different examples, the report says so.
REVIEWED_IDS = (
    # hurt
    26801, 17575, 31784, 33190, 33693, 24053, 32026, 43767, 32197, 24890,
    14100, 8589, 15490, 6625, 22264,
    # helped
    41163, 31607, 13515, 41743, 27999, 284, 3240, 4390, 9780, 37159,
    34254, 36088, 6696, 38408, 10480,
)  # fmt: skip
REVIEW = [
    "## Review of the examples (native speaker)",
    "",
    "Reviewed on 2026-12-13 by Dagim Tsegaye Israel (project maintainer, native Amharic",
    f"speaker), who checked all {len(REVIEWED_IDS)} examples below:",
    "",
    "- In every example, the spellings folding merged are the same word written two ways",
    "  (e.g. ኅብረት/ህብረት, ሕዝብ/ህዝብ, ሥልጠና/ስልጠና). In these 30 examples, folding never merged",
    "  two different words.",
    "- So folding's cost on this benchmark is not wrong merges. It comes from the queries being",
    "  the articles' own headlines, which share the article's spelling: without folding, a",
    "  matching variant spelling is extra evidence for the right passage.",
    "- Decision: folding stays on by default until Step 5 measures it on the Wikipedia test set.",
]


# A Markdown hard line break, marked explicitly. markdown() turns it into exactly two trailing
# spaces and strips every other trailing space, so the pre-commit trailing-whitespace hook
# (run with --markdown-linebreak-ext=md, which keeps two-space breaks) never rewrites the report.
BR = "\x00\n"


def markdown(lines: list[str]) -> str:
    """Join report lines: no trailing whitespace except marked hard breaks, one final newline."""
    out = []
    for line in "\n".join(lines).split("\n"):
        if line.endswith("\x00"):
            line = line[:-1].rstrip()
            out.append(line + "  " if line.strip() else "")
        else:
            out.append(line.rstrip())
    return "\n".join(out).rstrip("\n") + "\n"


def rank_of(ranking: list[int], target: int) -> int | None:
    try:
        return ranking.index(target) + 1
    except ValueError:
        return None


def rr(rank: int | None) -> float:
    return 1 / rank if rank else 0.0


def spellings(text: str) -> dict[str, set[str]]:
    """Folded form -> the original spellings used in this text (tokens folding changes)."""
    out = defaultdict(set)
    for token in tokenize_bm25(text, NO_FOLD):
        out[normalize(token)].add(token)
    return out


def folded_words(query: str) -> dict[str, str]:
    """Query tokens that folding changes: original -> folded."""
    return {t: normalize(t) for t in tokenize_bm25(query, NO_FOLD) if normalize(t) != t}


def same_spelling(words: dict[str, str], text: str) -> bool:
    """Does the text use the query's exact spelling for every word folding changes?"""
    tokens = set(tokenize_bm25(text, NO_FOLD))
    return all(original in tokens for original in words)


def show_rank(rank: int | None) -> str:
    return str(rank) if rank else ">100"


def describe(words: dict[str, str], text: str) -> str:
    found = spellings(text)
    parts = []
    for folded in dict.fromkeys(words.values()):
        used = sorted(found.get(folded, set()))
        parts.append(f"{folded}: {' / '.join(used) if used else 'absent'}")
    return "; ".join(parts)


def review_lines(shown: list[int]) -> list[str]:
    """The human review, if it covers exactly the examples shown; otherwise a warning."""
    if list(shown) == list(REVIEWED_IDS):
        return REVIEW
    return [
        "## Review of the examples",
        "",
        "The examples below differ from the ones last reviewed by a native speaker",
        "(2026-12-13), so that review is not repeated here. They need a new review.",
    ]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    bench = load_benchmark()
    fold_run, plain_run = load_run_dict("bm25"), load_run_dict("bm25:no-fold")
    corpus = dict(zip(bench.corpus_ids, bench.corpus, strict=True))

    records = []
    for qid, query in zip(bench.query_ids, bench.queries, strict=True):
        r_fold, r_plain = rank_of(fold_run[qid], qid), rank_of(plain_run[qid], qid)
        records.append(
            {
                "qid": qid,
                "query": query,
                "fold": r_fold,
                "plain": r_plain,
                "delta": rr(r_fold) - rr(r_plain),
                "words": folded_words(query),
                "top_fold": fold_run[qid][0] if fold_run[qid] else None,
            }
        )

    helped = [r for r in records if r["delta"] > 0]
    hurt = [r for r in records if r["delta"] < 0]
    same = [r for r in records if r["delta"] == 0]
    with_words = [r for r in records if r["words"]]
    n = len(records)

    def share(rows) -> str:
        return f"{len(rows):,} ({len(rows) / n:.1%})"

    lines = [
        "# Homophone folding: where it helps and hurts BM25",
        "",
        "Generated by `scripts/analyze_folding.py` from the saved runs of `bm25` (folding on)",
        "and `bm25:no-fold` (folding off). Ranks are the right passage's rank in the top 100.",
        "Passage and query text: rasyosef/amharic-passage-retrieval-dataset (CC BY 4.0).",
        "",
        "## Counts",
        "",
        f"Test queries: {n:,}. Queries containing a word folding changes: {share(with_words)}.",
        "",
        "| Effect of folding on the right passage | Queries | of which have a folded query word |",
        "|---|---|---|",
    ]
    for label, rows in (("rank better", helped), ("rank worse", hurt), ("rank the same", same)):
        lines.append(f"| {label} | {share(rows)} | {sum(1 for r in rows if r['words']):,} |")
    lines += [
        "",
        "Does the right passage use the query's exact spelling for every word folding changes?",
        "(Headline and body come from the same article, so they often share a spelling.)",
        "",
        "| Queries with a folded word | Queries | Right passage uses the query's exact spelling |",
        "|---|---|---|",
    ]
    for label, rows in (("rank better", helped), ("rank worse", hurt), ("rank the same", same)):
        rows = [r for r in rows if r["words"]]
        same_count = sum(1 for r in rows if same_spelling(r["words"], corpus[r["qid"]]))
        pct = f"{same_count / len(rows):.0%}" if rows else "–"
        lines.append(f"| {label} | {len(rows):,} | {same_count:,} ({pct}) |")
    lines += [
        "",
        "A query with no folded word can still move: folding also merges spellings inside the",
        "passages, which changes word counts, document lengths and IDF for everyone.",
        "",
        f"Examples below: the {N_EXAMPLES} largest changes in reciprocal rank among queries that",
        "contain a folded word (where folding acts on the query directly).",
    ]

    def section(title: str, rows: list[dict], hurt_side: bool) -> None:
        rows = sorted((r for r in rows if r["words"]), key=lambda r: -abs(r["delta"]))
        lines.extend(["", f"## {title}", ""])
        for i, r in enumerate(rows[:N_EXAMPLES], 1):
            changes = ", ".join(f"{a}→{b}" for a, b in r["words"].items())
            lines.append(
                f"{i}. **{r['query'].strip()}**{BR}"
                f"   rank without folding {show_rank(r['plain'])} → with folding "
                f"{show_rank(r['fold'])} (query id {r['qid']}){BR}"
                f"   folded query words: {changes}{BR}"
                f"   right passage spells: {describe(r['words'], corpus[r['qid']])}"
            )
            if hurt_side and r["top_fold"] is not None and r["top_fold"] != r["qid"]:
                lines[-1] += (
                    f"{BR}   new top passage (id {r['top_fold']}) spells: "
                    f"{describe(r['words'], corpus[r['top_fold']])}"
                )

    def examples(rows: list[dict]) -> list[int]:
        rows = sorted((r for r in rows if r["words"]), key=lambda r: -abs(r["delta"]))
        return [r["qid"] for r in rows[:N_EXAMPLES]]

    shown = examples(hurt) + examples(helped)
    lines += ["", *review_lines(shown)]

    section("Folding hurt", hurt, hurt_side=True)
    section("Folding helped", helped, hurt_side=False)

    OUT.write_text(markdown(lines), encoding="utf-8", newline="\n")
    print(f"helped {share(helped)}, hurt {share(hurt)}, same {share(same)}")
    print(f"queries with a folded word: {share(with_words)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
