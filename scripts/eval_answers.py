"""Evaluate answer generation on the reviewed test questions plus the unanswerable ones.

For each question: retrieve the top k chunks (hybrid search, k = 5), ask LLM_MODEL for a cited
answer (fidel.answer) with every answer prompt version, then have JUDGE_MODEL grade each answer
(fidel.eval.judge). The default prompt's answers make the main report and the hand-grading
sample; the versions are compared on the same questions. Writes:

- results/answers.json: metrics, settings (both models and prompt versions) and every answer;
- results/answers.md: the metrics table;
- results/answers_sample.md: 30 random answers with an empty column for hand grades (grades
  already written there are kept for answers whose text has not changed).

Before any request it prints how many requests the run needs per model and how many are left
today. Every reply is cached, and the client stops at the daily limit (free tier: 500 requests
per model per day, reset at midnight Pacific time): a re-run the next day resumes from the
cache. Results are written only when every question has an answer and a grade.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from fidel import answer as A
from fidel.eval import answers as R
from fidel.eval import judge as J
from fidel.eval.results import RESULTS_DIR, git_commit
from fidel.evalset.store import EVALSET_DIR, read_jsonl
from fidel.retrieval.search import DEFAULT_FUSION, DEFAULT_WEIGHTS

EXIT_QUOTA = 3


def load_questions(evalset_dir: Path, split: str, with_unanswerable: bool) -> list[dict]:
    reviewed = read_jsonl(evalset_dir / "reviewed.jsonl")
    items = [
        {
            "id": r["id"],
            "origin": r["origin"],
            "answerable": True,
            "question": r["question"],
            "reference": r["answer"],
            "relevant_chunk_ids": r["relevant_chunk_ids"],
        }
        for r in reviewed
        if r["status"] == "accepted" and r["split"] == split
    ]
    if with_unanswerable:
        path = evalset_dir / "unanswerable.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run scripts/draft_unanswerable.py first")
        items += [
            {
                "id": r["id"],
                "origin": r["origin"],
                "answerable": False,
                "unanswerable_kind": r["kind"],
                "question": r["question"],
                "reference": None,
                "relevant_chunk_ids": [],
            }
            for r in read_jsonl(path)
        ]
    return items


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=A.DEFAULT_K, help="passages per question")
    parser.add_argument("--mode", default=A.DEFAULT_MODE, choices=("bm25", "dense", "hybrid"))
    parser.add_argument("--split", default="test", choices=("test", "dev"))
    parser.add_argument("--no-unanswerable", action="store_true")
    parser.add_argument("--plan", action="store_true", help="print the request plan and stop")
    parser.add_argument(
        "--prompt-versions",
        type=int,
        nargs="+",
        default=None,
        help="answer prompt versions to evaluate (default: all; the default one is always in)",
    )
    parser.add_argument("--sample-size", type=int, default=R.SAMPLE_SIZE)
    parser.add_argument("--sample-seed", type=int, default=R.SAMPLE_SEED)
    parser.add_argument("--evalset-dir", type=Path, default=EVALSET_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    from fidel.llm import LLMError, QuotaExhausted, make_client
    from fidel.retrieval.search import default_searcher

    items = load_questions(args.evalset_dir, args.split, not args.no_unanswerable)
    writer, grader = make_client("answer"), make_client("judge")
    if writer.model == grader.model:
        raise SystemExit("JUDGE_MODEL must differ from LLM_MODEL (a model must not grade itself)")
    versions = sorted(A.PROMPTS) if args.prompt_versions is None else args.prompt_versions
    default = A.DEFAULT_PROMPT_VERSION
    if default not in versions:
        versions = sorted({*versions, default})
    n_a = sum(i["answerable"] for i in items)
    print(f"{len(items)} questions: {n_a} answerable ({args.split}), {len(items) - n_a} not")
    print(
        f"Answers: {writer.model} (prompt versions {versions}, default v{default}); "
        f"judge: {grader.model} (prompt v{J.PROMPT_VERSION}); top {args.k} {args.mode}"
    )

    # 1. Retrieval for every question (no API calls), shared by every prompt version.
    print("Retrieving ...")
    searcher = default_searcher()
    searcher.search("ኢትዮጵያ", k=1)  # warm-up, so the first question's latency is not inflated
    retrieved = {}
    for item in items:
        retrieved[item["id"]] = A.retrieve(item["question"], searcher, k=args.k, mode=args.mode)

    # 2. The plan: which requests are not cached yet, per prompt version.
    todo = {v: [0, 0] for v in versions}  # version -> [answers, judge]
    for v in versions:
        for item in items:
            results, _ = retrieved[item["id"]]
            passages = A.passages_from(results)
            if not passages:
                continue
            prompt = A.build_prompt(item["question"], passages)
            if not writer.is_cached(prompt, system=A.PROMPTS[v], temperature=A.TEMPERATURE):
                todo[v][0] += 1
                todo[v][1] += 1  # an upper bound: a pure refusal is not judged
                continue
            ans = A.answer_from(
                item["question"], results, writer, args.mode, args.k, prompt_version=v
            )
            if ans.kind != "refusal" and not J.is_cached(
                grader, item["question"], item["reference"], A.format_passages(passages), ans.text
            ):
                todo[v][1] += 1
    answer_todo = sum(t[0] for t in todo.values())
    judge_todo = sum(t[1] for t in todo.values())
    resets = writer.ledger.resets_at().astimezone()
    print("\nRequests this run needs (cache hits are free; retries add more):")
    for v in versions:
        print(f"  prompt v{v}: answers {todo[v][0]:>4}, judge {todo[v][1]:>4}")
    print(
        f"  {writer.model:<28} answers: {answer_todo:>4}   left today: {writer.remaining_today()}"
    )
    print(
        f"  {grader.model:<28} judge:   {judge_todo:>4}{' (at most)' if answer_todo else ''}"
        f"   left today: {grader.remaining_today()}"
    )
    print(f"  Daily limits reset at {resets:%Y-%m-%d %H:%M} local time.")
    over = answer_todo > (writer.remaining_today() or 0) or judge_todo > (
        grader.remaining_today() or 0
    )
    if over:
        print("  This run would pass a daily limit: it will stop there; re-run after the reset.")
    if args.plan:
        return

    # 3. Answer and judge, prompt version by prompt version.
    writer.cache_hits = grader.cache_hits = 0  # the plan read the cache too
    by_version: dict[int, list[dict]] = {}
    done = 0
    try:
        for v in versions:
            records = by_version.setdefault(v, [])
            for i, item in enumerate(items, start=1):
                results, retrieval_s = retrieved[item["id"]]
                ans = A.answer_from(
                    item["question"],
                    results,
                    writer,
                    args.mode,
                    args.k,
                    retrieval_s=retrieval_s,
                    prompt_version=v,
                )
                if ans.kind == "refusal":
                    grade = J.rule_grade(item["answerable"])
                else:
                    grade = J.judge(
                        grader,
                        item["question"],
                        item["reference"],
                        A.format_passages(ans.passages),
                        ans.text,
                    )
                flags = R.gold_flags(
                    item["relevant_chunk_ids"],
                    [p.chunk_id for p in ans.passages],
                    ans.cited_chunk_ids,
                )
                if not item["answerable"]:
                    flags = {"gold_in_context": None, "gold_cited": None}
                records.append({**item, **flags, "answer": ans.to_dict(), "judge": grade})
                done += 1
                foreign = " foreign " + "".join(ans.foreign_chars) if ans.foreign_chars else ""
                print(
                    f"  v{v} [{i:3}/{len(items)}] {item['id']:<24} {ans.kind:<15} "
                    f"{grade['correctness']:<15} faith {grade['faithfulness']}{foreign}"
                )
    except QuotaExhausted as exc:
        total = len(items) * len(versions)
        print(
            f"\nStopped after {done} of {total} answers ({len(versions)} prompt versions): {exc}."
        )
        print("Everything so far is cached. Re-run after the reset to finish; no results written.")
        raise SystemExit(EXIT_QUOTA) from None
    except LLMError as exc:
        raise SystemExit(f"LLM request failed ({exc.code}): {exc}. Stopping.") from None
    records = by_version[default]

    # 4. Results.
    unanswerable = (
        read_jsonl(args.evalset_dir / "unanswerable.jsonl") if (not args.no_unanswerable) else []
    )
    meta = {
        "created": datetime.now(UTC).date().isoformat(),
        "commit": git_commit(),
        "split": args.split,
        "k": args.k,
        "mode": args.mode,
        "fusion": f"{DEFAULT_FUSION} {DEFAULT_WEIGHTS[0]}/{DEFAULT_WEIGHTS[1]}"
        if args.mode == "hybrid"
        else "none",
        "temperature": A.TEMPERATURE,
        "answer_model": writer.model,
        "answer_prompt_version": default,
        "answer_prompt_sha256": sha256(A.PROMPTS[default]),
        "answer_prompt_versions": versions,
        "answer_prompt_sha256_by_version": {str(v): sha256(A.PROMPTS[v]) for v in versions},
        "refusal": A.REFUSAL,
        "judge_model": grader.model,
        "judge_prompt_version": J.PROMPT_VERSION,
        "judge_prompt_sha256": J.prompt_sha256(),
        "unanswerable_author": sorted({r["author"] for r in unanswerable}),
        "unanswerable_check_model": sorted({r["check"]["model"] for r in unanswerable}),
        "requests_sent": {writer.model: writer.calls, grader.model: grader.calls},
        "cache_hits": {writer.model: writer.cache_hits, grader.model: grader.cache_hits},
        "sample_seed": args.sample_seed,
        "n_records": len(records),
    }
    sample_path = args.out_dir / "answers_sample.md"
    previous = (
        R.parse_sample(sample_path.read_text(encoding="utf-8")) if sample_path.exists() else {}
    )
    meta["hand_grades"] = sum(bool(row["grade"].strip()) for row in previous.values())
    summary = R.summarize(records)
    summaries = {str(v): R.summarize(by_version[v]) for v in versions}
    comparison, comparison_md = None, None
    if len(versions) >= 2:
        base, new = versions[0], versions[-1]
        comparison = R.compare_prompts(by_version[base], by_version[new])
        comparison |= {"base": base, "new": new, "default": default}
        comparison_md = R.render_comparison(comparison, base, new, default)
        rule_default = new if comparison["switch_allowed"] else base
        status = (
            "met"
            if comparison["switch_allowed"]
            else "not met: " + ", ".join(comparison["reasons"])
        )
        print(f"\nPrompt v{new} vs v{base}: switch rule {status}.")
        if rule_default != default:
            print(
                f"WARNING: the rule points to v{rule_default}, but DEFAULT_PROMPT_VERSION is "
                f"v{default}. Change it in src/fidel/answer.py and re-run (cache only)."
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "answers.json"
    payload = {
        "meta": meta,
        "summary": summary,
        "summary_by_prompt_version": summaries,
        "prompt_comparison": comparison,
        "records": records,
        "records_other_prompt_versions": {str(v): by_version[v] for v in versions if v != default},
    }
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (args.out_dir / "answers.md").write_text(
        R.render_markdown(summary, meta, comparison_md), encoding="utf-8", newline="\n"
    )

    by_id = {r["id"]: r for r in records}
    picked = [by_id[i] for i in R.pick_sample(list(by_id), args.sample_size, args.sample_seed)]
    text, dropped = R.render_sample(picked, meta, previous)
    sample_path.write_text(text, encoding="utf-8", newline="\n")
    if dropped:
        print(f"Dropped old hand grades for changed answers: {', '.join(dropped)}")

    print(f"\nRequests sent: {meta['requests_sent']}; cache hits: {meta['cache_hits']}")
    print(f"Wrote {out_json}, answers.md and answers_sample.md in {args.out_dir}")


if __name__ == "__main__":
    main()
