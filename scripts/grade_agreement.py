"""Agreement between your hand grades and the LLM judge on the 30-answer sample.

Reads the "Your grade" column of results/answers_sample.md (correct / partly correct / wrong)
and the judge's correctness for the same questions from results/answers.json. Writes
results/grade_agreement.json and results/grade_agreement.md: percent agreement, Cohen's kappa,
the confusion matrix, and every graded answer with both grades side by side.

Replies that only refuse were graded by rule, not by the judge model, so agreement is also
reported for the judge-graded answers alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from fidel.eval.agreement import agreement
from fidel.eval.answers import GRADES, normalize_grade, parse_sample
from fidel.eval.results import RESULTS_DIR, git_commit


def fmt(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%}" if pct else f"{value:.3f}"


def render(result: dict) -> str:
    lines = [
        "# Hand grades against the LLM judge",
        "",
        f"Written by `scripts/grade_agreement.py` on {result['created']} "
        f"(commit {result['commit']}). Do not edit by hand.",
        "",
        f"Hand grades: {result['grader']}, blind (the sample file does not show the judge's",
        f"grades). Judge: `{result['judge_model']}`, prompt v{result['judge_prompt_version']}.",
        "",
        "| answers | n | percent agreement | Cohen's kappa |",
        "| --- | --- | --- | --- |",
    ]
    for name, label in (
        ("all", "all graded"),
        ("judge", "graded by the judge model"),
        ("rule", "refusals graded by rule"),
    ):
        a = result["agreement"][name]
        lines.append(
            f"| {label} | {a['n']} | {fmt(a['percent_agreement'], True)} | "
            f"{fmt(a['cohen_kappa'])} |"
        )
    labels = result["agreement"]["all"]["labels"]
    lines += [
        "",
        "Confusion matrix, all graded answers (rows: hand grade, columns: judge):",
        "",
        "| hand \\ judge | " + " | ".join(labels) + " |",
        "| --- |" + " --- |" * len(labels),
    ]
    for label, row in zip(labels, result["agreement"]["all"]["confusion"], strict=True):
        lines.append(f"| {label} | " + " | ".join(map(str, row)) + " |")
    lines += [
        "",
        "## Every graded answer",
        "",
        "| id | hand grade | judge grade | judged by | faithfulness |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in result["rows"]:
        faith = "" if r["faithfulness"] is None else str(r["faithfulness"])
        lines.append(f"| {r['id']} | {r['hand']} | {r['judge']} | {r['source']} | {faith} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--grader", default="Dagim Tsegaye Israel (project maintainer, native Amharic speaker)"
    )
    args = parser.parse_args()

    sample_path = args.results_dir / "answers_sample.md"
    data = json.loads((args.results_dir / "answers.json").read_text(encoding="utf-8"))
    judged = {r["id"]: r["judge"] for r in data["records"]}
    sample = parse_sample(sample_path.read_text(encoding="utf-8"))

    rows, problems = [], []
    for item_id, row in sample.items():
        try:
            hand = normalize_grade(row["grade"])
        except ValueError as exc:
            problems.append(f"{item_id}: {exc}")
            continue
        if hand is None:
            continue
        if item_id not in judged:
            problems.append(f"{item_id}: not in results/answers.json")
            continue
        j = judged[item_id]
        rows.append(
            {
                "id": item_id,
                "hand": hand,
                "judge": j["correctness"],
                "source": j["source"],
                "faithfulness": j["faithfulness"],
            }
        )
    if problems:
        raise SystemExit("Fix these rows in answers_sample.md:\n  " + "\n  ".join(problems))
    if not rows:
        raise SystemExit(f"No grades yet in {sample_path}: fill in the 'Your grade' column.")
    print(f"{len(rows)} of {len(sample)} sampled answers graded")

    def pairs(source: str | None) -> list[tuple[str, str]]:
        return [(r["hand"], r["judge"]) for r in rows if source is None or r["source"] == source]

    result = {
        "created": datetime.now(UTC).date().isoformat(),
        "commit": git_commit(),
        "grader": args.grader,
        "judge_model": data["meta"]["judge_model"],
        "judge_prompt_version": data["meta"]["judge_prompt_version"],
        "graded": len(rows),
        "sampled": len(sample),
        "agreement": {
            "all": agreement(pairs(None), GRADES),
            "judge": agreement(pairs("judge"), GRADES),
            "rule": agreement(pairs("rule"), GRADES),
        },
        "rows": rows,
    }
    (args.results_dir / "grade_agreement.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (args.results_dir / "grade_agreement.md").write_text(
        render(result), encoding="utf-8", newline="\n"
    )
    a = result["agreement"]["all"]
    print(
        f"Percent agreement {fmt(a['percent_agreement'], True)}, "
        f"Cohen's kappa {fmt(a['cohen_kappa'])} (n = {a['n']})"
    )
    print(f"Wrote {args.results_dir / 'grade_agreement.md'} and .json")


if __name__ == "__main__":
    main()
