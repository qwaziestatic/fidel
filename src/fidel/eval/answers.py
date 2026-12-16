"""Metrics, report and hand-grading sample for answer generation (scripts/eval_answers.py).

Each evaluated question is a record (a dict) with the question, its gold chunks (none for an
unanswerable question), the Answer from fidel.answer and the judge's grade. This module turns
records into the metrics in results/answers.json, the table in results/answers.md and the
30-answer sample in results/answers_sample.md.

The sample hides the judge's grades so the hand grades are made blind; the agreement script
(scripts/grade_agreement.py) joins the two by question id afterwards.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any

import numpy as np

from fidel.eval.significance import paired_comparison, wilson_interval

SAMPLE_SIZE = 30
SAMPLE_SEED = 20261217
GRADES = ("correct", "partly correct", "wrong")
GRADE_ALIASES = {
    "correct": "correct",
    "c": "correct",
    "partly correct": "partly correct",
    "partly": "partly correct",
    "partial": "partly correct",
    "partially correct": "partly correct",
    "p": "partly correct",
    "wrong": "wrong",
    "incorrect": "wrong",
    "w": "wrong",
}
SAMPLE_COLUMNS = ("#", "id", "question", "reference answer", "Fidel's answer", "sources")
GRADE_COLUMN = "Your grade"
NO_REFERENCE_CELL = "(none: not in Wikipedia)"


def rate(successes: int, n: int) -> dict[str, Any]:
    """A proportion with its 95% Wilson interval."""
    ci = wilson_interval(successes, n)
    return {
        "count": successes,
        "n": n,
        "rate": successes / n if n else None,
        "ci95": list(ci) if ci else None,
    }


def gold_flags(relevant: list[str], passages: list[str], cited: list[str]) -> dict[str, bool]:
    gold = set(relevant)
    return {"gold_in_context": bool(gold & set(passages)), "gold_cited": bool(gold & set(cited))}


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None, "n": 0}
    arr = np.asarray(values, dtype=float)
    return {
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "n": len(values),
    }


def summarize(records: list[dict]) -> dict[str, Any]:
    """Every metric of results/answers.md from the per-question records."""
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    kinds_a = Counter(r["answer"]["kind"] for r in answerable)
    kinds_u = Counter(r["answer"]["kind"] for r in unanswerable)

    in_context = [r for r in answerable if r["gold_in_context"]]
    not_in_context = [r for r in answerable if not r["gold_in_context"]]
    markers = sum(r["answer"]["n_citation_markers"] for r in records)
    bad_markers = sum(r["answer"]["n_invalid_markers"] for r in records)
    with_markers = [r for r in records if r["answer"]["n_citation_markers"] > 0]
    generated = [r for r in records if r["answer"].get("model")]
    plain_answers = [r for r in records if r["answer"]["kind"] == "answer"]

    judged = [r for r in records if r["judge"]["source"] == "judge"]
    faith = [r["judge"]["faithfulness"] for r in judged]
    correctness_a = Counter(r["judge"]["correctness"] for r in answerable)
    by_unanswerable_kind = {}
    for kind in sorted({r.get("unanswerable_kind") for r in unanswerable} - {None}):
        group = [r for r in unanswerable if r.get("unanswerable_kind") == kind]
        refused = sum(r["answer"]["kind"] == "refusal" for r in group)
        by_unanswerable_kind[kind] = rate(refused, len(group))

    tokens: dict[str, list[int]] = {}
    for r in records:
        for name, value in (r["answer"].get("tokens") or {}).items():
            tokens.setdefault(name, []).append(value)

    return {
        "n": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
        "retrieval": {
            "gold_in_context": rate(len(in_context), len(answerable)),
        },
        "citations": {
            "gold_cited": rate(sum(r["gold_cited"] for r in answerable), len(answerable)),
            "gold_cited_when_in_context": rate(
                sum(r["gold_cited"] for r in in_context), len(in_context)
            ),
            "markers": markers,
            "valid_markers": rate(markers - bad_markers, markers),
            "answers_all_citations_valid": rate(
                sum(r["answer"]["n_invalid_markers"] == 0 for r in with_markers),
                len(with_markers),
            ),
            "answers_without_citation": rate(
                sum(not r["answer"]["citations"] for r in plain_answers), len(plain_answers)
            ),
        },
        "script": {
            "answers_with_foreign_script": rate(
                sum(bool(r["answer"].get("foreign_chars")) for r in generated), len(generated)
            ),
            "foreign_chars": dict(
                Counter(c for r in generated for c in r["answer"].get("foreign_chars") or [])
            ),
        },
        "refusals": {
            "answerable": {
                "kinds": dict(kinds_a),
                "false_refusal": rate(kinds_a["refusal"], len(answerable)),
                "refusal_and_answer": rate(kinds_a["refusal+answer"], len(answerable)),
                "false_refusal_gold_in_context": rate(
                    sum(r["answer"]["kind"] == "refusal" for r in in_context), len(in_context)
                ),
                "false_refusal_gold_not_in_context": rate(
                    sum(r["answer"]["kind"] == "refusal" for r in not_in_context),
                    len(not_in_context),
                ),
            },
            "unanswerable": {
                "kinds": dict(kinds_u),
                "correct_refusal": rate(kinds_u["refusal"], len(unanswerable)),
                "refusal_and_answer": rate(kinds_u["refusal+answer"], len(unanswerable)),
                "answered": rate(kinds_u["answer"], len(unanswerable)),
                "correct_refusal_by_kind": by_unanswerable_kind,
            },
        },
        "judge": {
            "judged": len(judged),
            "by_rule": len(records) - len(judged),
            "faithfulness_mean": round(float(np.mean(faith)), 3) if faith else None,
            "faithfulness_counts": {str(k): faith.count(k) for k in range(1, 6)},
            "faithfulness_5": rate(faith.count(5), len(faith)),
            "correctness_answerable": {g: correctness_a[g] for g in GRADES},
            "correct_answerable": rate(correctness_a["correct"], len(answerable)),
        },
        "latency_s": {
            "retrieval": _quantiles(
                [
                    r["answer"]["latency"]["retrieval_s"]
                    for r in records
                    if r["answer"]["latency"].get("retrieval_s") is not None
                ]
            ),
            "generation": _quantiles(
                [
                    r["answer"]["latency"]["generation_s"]
                    for r in records
                    if r["answer"]["latency"].get("generation_s") is not None
                ]
            ),
        },
        "tokens": {
            name: {"mean": round(float(np.mean(v)), 1), "total": int(sum(v))}
            for name, v in sorted(tokens.items())
        },
    }


# --------------------------------------------------------------------------- v1 vs v2

# (key, label, questions it is measured on, True when lower is better)
COMPARISON_METRICS = (
    ("uncited_answer", "uncited answers (reply is an answer with no citation)", "all", True),
    ("foreign_script", "answers with foreign-script characters", "all", True),
    ("false_refusal", "false refusals", "answerable", True),
    ("judge_correct", "judge: correct", "answerable", False),
)


def outcome(record: dict, key: str) -> bool:
    """One question's 0/1 outcome for a comparison metric."""
    a = record["answer"]
    if key == "uncited_answer":
        return a["kind"] == "answer" and not a["citations"]
    if key == "foreign_script":
        return bool(a.get("foreign_chars"))
    if key == "false_refusal":
        return a["kind"] == "refusal"
    if key == "judge_correct":
        return record["judge"]["correctness"] == "correct"
    raise KeyError(key)


def compare_prompts(base: list[dict], new: list[dict]) -> dict[str, Any]:
    """Paired comparison of two prompt versions on the same questions (same order of ids).

    Each metric is a 0/1 outcome per question; the paired test (fidel.eval.significance) is
    run on new minus base. The switch rule: the new prompt may become the default only if it
    has no more false refusals and no fewer judge-correct answers than the base.
    """
    if [r["id"] for r in base] != [r["id"] for r in new]:
        raise ValueError("both prompt versions must answer the same questions in the same order")
    metrics = {}
    for key, label, on, lower_better in COMPARISON_METRICS:
        pairs = [
            (outcome(b, key), outcome(n, key))
            for b, n in zip(base, new, strict=True)
            if on == "all" or b["answerable"]
        ]
        x = [float(b) for b, _ in pairs]
        y = [float(n) for _, n in pairs]
        metrics[key] = {
            "label": label,
            "on": on,
            "lower_is_better": lower_better,
            "base": rate(int(sum(x)), len(x)),
            "new": rate(int(sum(y)), len(y)),
            "paired": paired_comparison(x, y),
        }
    raised = metrics["false_refusal"]["new"]["count"] > metrics["false_refusal"]["base"]["count"]
    lowered = metrics["judge_correct"]["new"]["count"] < metrics["judge_correct"]["base"]["count"]
    reasons = []
    if raised:
        reasons.append("it has more false refusals")
    if lowered:
        reasons.append("it has fewer judge-correct answers")
    return {
        "n_questions": len(base),
        "metrics": metrics,
        "switch_allowed": not reasons,
        "reasons": reasons,
    }


def render_comparison(cmp: dict[str, Any], base: int, new: int, default: int) -> list[str]:
    lines = [
        f"## Prompt v{base} vs v{new} (same {cmp['n_questions']} questions)",
        "",
        f"Prompt v{new} adds two rules to v{base}: every sentence ends with a citation, and",
        "Ethiopic script only (Latin only for names the passage writes in Latin). Each metric is",
        "a 0/1 outcome per question; the difference is v"
        f"{new} minus v{base}, with a paired t-test and a 95% bootstrap interval",
        "(`fidel.eval.significance`, as in the search evaluations).",
        "",
        f"| metric | questions | v{base} | v{new} | difference | 95% CI | p | better / worse |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in cmp["metrics"].values():
        pc = m["paired"]
        b, n = m["base"], m["new"]
        better, worse = (
            (pc["worse"], pc["better"])
            if m["lower_is_better"]
            else (
                pc["better"],
                pc["worse"],
            )
        )
        lines.append(
            f"| {m['label']} | {m['on']} ({b['n']}) | {b['count']} ({b['rate']:.1%}) | "
            f"{n['count']} ({n['rate']:.1%}) | {pc['diff']:+.3f} | "
            f"{pc['ci95'][0]:+.3f} to {pc['ci95'][1]:+.3f} | {pc['p']:.3f} | {better} / {worse} |"
        )
    verdict = (
        f"v{new} has no more false refusals and no fewer judge-correct answers than v{base}, so "
        f"it may become the default."
        if cmp["switch_allowed"]
        else f"v{new} stays off: {' and '.join(cmp['reasons'])} than v{base}."
    )
    lines += [
        "",
        f'"better / worse" counts questions where v{new} did better or worse than v{base}.',
        "",
        f"Rule for making v{new} the default: no more false refusals and no fewer judge-correct "
        f"answers than v{base}. {verdict} **Default prompt: v{default}** "
        "(`DEFAULT_PROMPT_VERSION` in `src/fidel/answer.py`); every other section of this",
        "report and the hand-grading sample file use the default prompt's answers.",
        "",
    ]
    return lines


# --------------------------------------------------------------------------- report


def _pct(r: dict[str, Any]) -> str:
    if not r["n"]:
        return "n/a"
    ci = r["ci95"]
    return f"{r['rate']:.1%} ({r['count']}/{r['n']}; 95% CI {ci[0]:.1%} to {ci[1]:.1%})"


def _hand_grade_note(meta: dict[str, Any]) -> list[str]:
    """What the report says about hand grades, from the grades found in the sample file."""
    graded = meta.get("hand_grades", 0)
    if not graded:
        return [
            "**No hand grades were made.** Every correctness and faithfulness figure in this",
            "report is the judge model's (or the refusal rule's) and has not been checked",
            "against a person. The 30-answer sample (`results/answers_sample.md`, blank grade",
            "column) and `scripts/grade_agreement.py` are kept for a later check.",
        ]
    return [
        f"{graded} answers in `results/answers_sample.md` have hand grades; their agreement",
        "with the judge is in `results/grade_agreement.md` (`scripts/grade_agreement.py`).",
    ]


def render_markdown(
    summary: dict[str, Any], meta: dict[str, Any], comparison: list[str] | None = None
) -> str:
    s = summary
    cit, ref, jdg = s["citations"], s["refusals"], s["judge"]
    a, u = ref["answerable"], ref["unanswerable"]
    lat = s["latency_s"]
    lines = [
        "# Answer generation: evaluation",
        "",
        f"Written by `scripts/eval_answers.py` on {meta['created']} (commit {meta['commit']}).",
        "Do not edit by hand.",
        "",
        "## Setup",
        "",
        "| | |",
        "| --- | --- |",
        f"| questions | {s['n']['answerable']} answerable (test split of the reviewed set) + "
        f"{s['n']['unanswerable']} with no answer in Wikipedia |",
        f"| context | top {meta['k']} chunks from {meta['mode']} search ({meta['fusion']}) |",
        f"| answer model | `{meta['answer_model']}`, prompt v{meta['answer_prompt_version']}, "
        f"temperature {meta['temperature']} |",
        f"| judge model | `{meta['judge_model']}`, prompt v{meta['judge_prompt_version']}, "
        f"temperature {meta['temperature']} |",
        f"| prompts | `src/fidel/answer.py` (sha256 {meta['answer_prompt_sha256'][:12]}), "
        f"`src/fidel/eval/judge.py` (sha256 {meta['judge_prompt_sha256'][:12]}) |",
        "",
        "## Retrieval and citations (answerable questions)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| gold chunk in context (Hit@{meta['k']}) | {_pct(s['retrieval']['gold_in_context'])} |",
        f"| gold chunk cited | {_pct(cit['gold_cited'])} |",
        f"| gold chunk cited, when it was in context | {_pct(cit['gold_cited_when_in_context'])} |",
        "",
        'The model can only cite what it was given, so "gold chunk cited" is bounded by',
        '"gold chunk in context". Another chunk can answer too: a miss here is not always a',
        "wrong answer (see the judge's correctness below).",
        "",
        "## Citation validity (all questions)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| citation numbers pointing to a passage given | {_pct(cit['valid_markers'])} |",
        f"| answers whose citations are all valid | {_pct(cit['answers_all_citations_valid'])} |",
        f"| answers (not refusals) with no citation | {_pct(cit['answers_without_citation'])} |",
        "",
        "Invalid citations are removed from the answer shown to the user.",
        "",
        "## Script (all questions)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| answers with foreign-script characters | "
        f"{_pct(s['script']['answers_with_foreign_script'])} |",
        "| characters found (count of answers) | "
        + (
            ", ".join(
                f"{c} U+{ord(c):04X} ({n})" for c, n in sorted(s["script"]["foreign_chars"].items())
            )
            or "none"
        )
        + " |",
        "",
        "Foreign means outside Ethiopic script, other than ASCII letters, digits and common",
        "punctuation. Such characters are flagged, not removed.",
        "",
        "## Refusals",
        "",
        "A reply is a *refusal* when it contains the refusal sentence (after normalization) and",
        "nothing else of substance; *refusal + answer* when it also has at least 6 other words,",
        "or other words with a citation. A citation alone on the refusal is still a refusal.",
        "",
        "| questions | metric | value |",
        "| --- | --- | --- |",
        f"| no answer in Wikipedia | correct refusals | {_pct(u['correct_refusal'])} |",
        f"| no answer in Wikipedia | refusal + answer | {_pct(u['refusal_and_answer'])} |",
        f"| no answer in Wikipedia | answered anyway | {_pct(u['answered'])} |",
    ]
    for kind, r in u["correct_refusal_by_kind"].items():
        lines.append(f"| no answer: {kind} | correct refusals | {_pct(r)} |")
    lines += [
        f"| answerable | false refusals | {_pct(a['false_refusal'])} |",
        f"| answerable, gold in context | false refusals | "
        f"{_pct(a['false_refusal_gold_in_context'])} |",
        f"| answerable, gold not in context | false refusals | "
        f"{_pct(a['false_refusal_gold_not_in_context'])} |",
        f"| answerable | refusal + answer | {_pct(a['refusal_and_answer'])} |",
        "",
        "## LLM judge",
        "",
        f"`{meta['judge_model']}` graded {jdg['judged']} replies. {jdg['by_rule']} replies that",
        "only refuse were graded by rule instead: correct on a question with no answer in",
        "Wikipedia, wrong on an answerable one.",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| mean faithfulness (1 to 5) | {jdg['faithfulness_mean']} |",
        f"| faithfulness 5 (every claim supported) | {_pct(jdg['faithfulness_5'])} |",
        "| faithfulness counts 1/2/3/4/5 | "
        + " / ".join(str(jdg["faithfulness_counts"][str(k)]) for k in range(1, 6))
        + " |",
        f"| correct, answerable questions | {_pct(jdg['correct_answerable'])} |",
        "| correct / partly correct / wrong, answerable | "
        + " / ".join(str(jdg["correctness_answerable"][g]) for g in GRADES)
        + " |",
        "",
        *_hand_grade_note(meta),
        "",
        *(comparison or []),
        "## Latency and tokens",
        "",
        "| | median | p95 |",
        "| --- | --- | --- |",
        f"| retrieval, s (measured in this run) | {lat['retrieval']['median']} | "
        f"{lat['retrieval']['p95']} |",
        f"| generation, s (measured when the request was sent) | {lat['generation']['median']} | "
        f"{lat['generation']['p95']} |",
        "",
        "Generation latency is the API call alone (pacing waits excluded), recorded with the",
        "cached reply. CPU retrieval latency includes the dense query encoding.",
        "",
        "| tokens per answer | mean | total |",
        "| --- | --- | --- |",
    ]
    for name, t in s["tokens"].items():
        lines.append(f"| {name.replace('_', ' ')} | {t['mean']} | {t['total']} |")
    lines += [
        "",
        "## Limits",
        "",
        *(
            [
                "- Correctness and faithfulness are the LLM judge's grades (and the refusal",
                "  rule's), not a person's: no hand grades were made.",
            ]
            if not meta.get("hand_grades")
            else []
        ),
        "- The answerable questions are LLM drafts accepted by one reviewer and not",
        "  independently audited (`data/evalset/README.md`).",
        "- The unanswerable questions were written by Claude (the AI assistant building Fidel),",
        "  checked by the judge model against the top 10 search results, and have not been",
        "  reviewed by a native speaker.",
        "- Gold chunks come from the reviewer's labels; another chunk may also answer.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- sample


def pick_sample(ids: list[str], n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list[str]:
    """n ids chosen with a fixed seed, independent of the input order; sorted for display."""
    ordered = sorted(ids)
    return sorted(random.Random(seed).sample(ordered, min(n, len(ordered))))


def cell(text: str | None) -> str:
    text = "" if text is None else str(text)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def _row(values: list[str]) -> str:
    return "| " + " | ".join(values) + " |"


def sample_rows(records: list[dict]) -> list[list[str]]:
    rows = []
    for i, r in enumerate(records, start=1):
        sources = "<br>".join(
            f"[{c['n']}] [{cell(c['title'])}]({c['url']})" for c in r["answer"]["citations"]
        )
        reference = r["reference"] if r["answerable"] else NO_REFERENCE_CELL
        rows.append(
            [
                str(i),
                r["id"],
                cell(r["question"]),
                cell(reference),
                cell(r["answer"]["text"]),
                sources,
            ]
        )
    return rows


def _split_row(line: str) -> list[str]:
    inner = line.strip()[1:-1] if line.strip().endswith("|") else line.strip()[1:]
    parts = re.split(r"(?<!\\)\|", inner)
    return [p.strip() for p in parts]


def parse_sample(text: str) -> dict[str, dict[str, str]]:
    """{id: {"answer": answer cell, "grade": grade cell}} from an answers_sample.md table."""
    out: dict[str, dict[str, str]] = {}
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            header = None
            continue
        cells = _split_row(line)
        if header is None:
            header = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if "id" not in header or GRADE_COLUMN not in header or len(cells) != len(header):
            continue
        row = dict(zip(header, cells, strict=True))
        out[row["id"]] = {"answer": row.get("Fidel's answer", ""), "grade": row[GRADE_COLUMN]}
    return out


def normalize_grade(value: str) -> str | None:
    """correct / partly correct / wrong, None when empty; ValueError when unreadable."""
    text = re.sub(r"\s+", " ", value.replace("*", "").replace("_", " ")).strip().lower()
    if not text:
        return None
    if text not in GRADE_ALIASES:
        raise ValueError(f"unreadable grade {value!r}: write correct, partly correct or wrong")
    return GRADE_ALIASES[text]


def render_sample(
    records: list[dict], meta: dict[str, Any], previous: dict[str, dict[str, str]] | None = None
) -> tuple[str, list[str]]:
    """The sample file, keeping grades from `previous` where the answer is unchanged.

    Returns the text and the ids whose old grade was dropped because the answer changed.
    """
    previous = previous or {}
    dropped = []
    lines = [
        "# Answers to grade by hand",
        "",
        f"{len(records)} answers picked at random (seed {meta['sample_seed']}) from the "
        f"{meta['n_records']} in `results/answers.json`, written by `scripts/eval_answers.py`.",
        f"Answer model `{meta['answer_model']}`, prompt v{meta['answer_prompt_version']}; top "
        f"{meta['k']} chunks from {meta['mode']} search.",
        "",
        "How to grade: in the last column write **correct**, **partly correct** or **wrong**",
        "for Fidel's answer to the question, judged against the reference answer and what you",
        'know of the cited articles. For a question marked "(none: not in Wikipedia)" the',
        'right reply is the refusal "በምንጮቹ ውስጥ መልስ አላገኘሁም": correct if it refuses and',
        "claims nothing, partly correct if it refuses but also asserts an answer, wrong if it",
        "answers.",
        "",
        "The judge's grades are not shown here, so the grading is blind. When you are done, run",
        "`uv run poe grade-agreement`. Re-running `scripts/eval_answers.py` keeps your grades",
        "for every answer whose text has not changed.",
        "",
        _row([*SAMPLE_COLUMNS, GRADE_COLUMN]),
        _row(["---"] * (len(SAMPLE_COLUMNS) + 1)),
    ]
    for record, row in zip(records, sample_rows(records), strict=True):
        old = previous.get(record["id"])
        grade = ""
        if old and old["grade"]:
            if old["answer"] == row[4]:
                grade = old["grade"]
            else:
                dropped.append(record["id"])
        lines.append(_row([*row, cell(grade)]))
    lines.append("")
    return "\n".join(lines), dropped
