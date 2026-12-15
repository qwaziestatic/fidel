"""Evaluation gate: run search on the fixed fixture and fail if quality dropped.

Runs BM25, dense and hybrid (weighted) on CPU over tests/fixtures/eval/, compares MRR@10 and
Recall@10 (benchmark) or Hit@10 (Wikipedia) with results/baseline.json, and exits 1 if any
metric drops by more than max(0.02, 2/n), if a re-encoded fixture passage no longer matches
its stored embedding (cosine < 0.999), if today's BM25 tokenization of a fixture query or
sampled passage differs from the stored one, or if the baseline was made on another fixture
or model. The table goes to stdout and, in GitHub Actions, to the job summary.

--update-baseline rewrites results/baseline.json (and .md) from this run. Use it only on
purpose, after a change that is meant to move the numbers or a fixture rebuild.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date

from fidel.eval import gate
from fidel.eval.results import git_commit


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update-baseline", action="store_true", help="rewrite results/baseline.json from this run"
    )
    args = parser.parse_args()

    start = time.perf_counter()
    meta, sets = gate.load_fixture()
    sizes = {s.name: len(s.queries) for s in sets}

    from fidel.retrieval.dense import encode_texts, load_model

    model = load_model(meta["model"], meta["model_revision"], meta["max_seq_length"])

    def encode(texts: list[str]):
        return encode_texts(model, texts, meta["dim"])

    current = {s.name: gate.score(s, gate.rankings(s, encode)) for s in sets}
    checks = gate.passage_check(sets, encode)
    tokens = gate.token_check(gate.load_tokens(meta), sets)
    seconds = time.perf_counter() - start

    if args.update_baseline:
        if not all(c["ok"] for c in checks) or tokens["differ"]:
            raise SystemExit(
                "passages are no longer embedded or tokenized the way the fixture was made: "
                "rebuild the fixture first (scripts/build_eval_fixture.py)"
            )
        baseline = {
            "fixture_sha256": gate.fixture_sha256(meta),
            "model": meta["model"],
            "model_revision": meta["model_revision"],
            "sizes": sizes,
            "thresholds": {k: gate.threshold(v) for k, v in sizes.items()},
            "metrics": current,
            "commit": git_commit(),
            "date": date.today().isoformat(),
        }
        gate.BASELINE.write_text(
            json.dumps(baseline, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        rows = gate.compare(current, current, sizes)
        markdown = gate.render_markdown(rows, checks, tokens, [], meta, sizes).replace(
            "## Evaluation gate: PASSED", "## Evaluation gate baseline"
        )
        markdown += (
            f"\nWritten by `scripts/eval_gate.py --update-baseline` at commit "
            f"`{baseline['commit']}`, {baseline['date']}. Do not edit by hand.\n"
        )
        gate.BASELINE.with_suffix(".md").write_text(markdown, encoding="utf-8", newline="\n")
        print(markdown)
        print(f"Wrote results/baseline.json and results/baseline.md ({seconds:.0f} s)")
        return

    if not gate.BASELINE.exists():
        raise SystemExit("results/baseline.json is missing: run with --update-baseline")
    baseline = json.loads(gate.BASELINE.read_text(encoding="utf-8"))
    problems = gate.baseline_problems(baseline, meta)
    rows = gate.compare(current, baseline["metrics"], sizes)
    markdown = gate.render_markdown(rows, checks, tokens, problems, meta, sizes)
    markdown += f"\nRun time {seconds:.0f} s.\n"
    print(markdown)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(markdown)
    sys.exit(0 if gate.passed(rows, checks, tokens, problems) else 1)


if __name__ == "__main__":
    main()
