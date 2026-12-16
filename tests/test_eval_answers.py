import pytest

from fidel.eval import answers as R


def record(
    i,
    answerable=True,
    kind="answer",
    gold_ctx=True,
    gold_cited=True,
    grade="correct",
    source="judge",
    faith=5,
    markers=1,
    bad=0,
    ukind=None,
    text=None,
    foreign=(),
):
    return {
        "id": f"q{i:02}",
        "answerable": answerable,
        "unanswerable_kind": ukind,
        "question": f"ጥያቄ {i}?",
        "reference": "መልስ" if answerable else None,
        "gold_in_context": gold_ctx if answerable else None,
        "gold_cited": gold_cited if answerable else None,
        "answer": {
            "text": text or f"መልስ {i} [1]።",
            "kind": kind,
            "citations": [{"n": 1, "chunk_id": "1-0", "title": "ርዕስ", "url": "https://x/1"}]
            if markers - bad
            else [],
            "n_citation_markers": markers,
            "n_invalid_markers": bad,
            "foreign_chars": list(foreign),
            "model": "w",
            "latency": {"retrieval_s": 0.1 * i, "generation_s": 1.0},
            "tokens": {"prompt_tokens": 100, "output_tokens": 10},
        },
        "judge": {"correctness": grade, "source": source, "faithfulness": faith},
    }


def records():
    return [
        record(1),
        record(2, grade="partly correct", faith=4),
        record(
            3,
            kind="refusal",
            gold_ctx=False,
            gold_cited=False,
            grade="wrong",
            source="rule",
            faith=None,
            markers=0,
        ),
        record(4, gold_cited=False, markers=2, bad=1, grade="wrong", faith=2),
        record(
            5,
            answerable=False,
            kind="refusal",
            grade="correct",
            source="rule",
            faith=None,
            markers=0,
            ukind="after_dump",
        ),
        record(
            6,
            answerable=False,
            kind="refusal+answer",
            grade="partly correct",
            faith=3,
            ukind="nonexistent",
        ),
        record(7, answerable=False, kind="answer", grade="wrong", faith=1, ukind="near_miss"),
    ]


def test_gold_flags():
    assert R.gold_flags(["a"], ["b", "a"], ["b"]) == {"gold_in_context": True, "gold_cited": False}
    assert R.gold_flags(["a", "c"], ["c"], ["c"]) == {"gold_in_context": True, "gold_cited": True}


def test_summary_separates_refusal_kinds():
    s = R.summarize(records())
    assert s["n"] == {"answerable": 4, "unanswerable": 3}
    assert s["retrieval"]["gold_in_context"]["count"] == 3
    assert s["citations"]["gold_cited"]["count"] == 2
    assert s["citations"]["gold_cited_when_in_context"]["n"] == 3
    a, u = s["refusals"]["answerable"], s["refusals"]["unanswerable"]
    assert a["false_refusal"]["count"] == 1 and a["refusal_and_answer"]["count"] == 0
    assert a["false_refusal_gold_not_in_context"] == R.rate(1, 1)
    assert a["false_refusal_gold_in_context"] == R.rate(0, 3)
    assert u["correct_refusal"]["count"] == 1 and u["refusal_and_answer"]["count"] == 1
    assert u["answered"]["count"] == 1
    assert u["correct_refusal_by_kind"]["after_dump"]["count"] == 1
    # 1 + 1 + 2 + 1 + 1 markers in all, 1 invalid
    assert s["citations"]["markers"] == 6 and s["citations"]["valid_markers"]["count"] == 5
    assert s["citations"]["answers_all_citations_valid"] == R.rate(4, 5)


def test_summary_judge_and_latency():
    s = R.summarize(records())
    j = s["judge"]
    assert j["judged"] == 5 and j["by_rule"] == 2
    assert j["faithfulness_mean"] == pytest.approx((5 + 4 + 2 + 3 + 1) / 5)
    assert j["correctness_answerable"] == {"correct": 1, "partly correct": 1, "wrong": 2}
    assert s["latency_s"]["generation"]["median"] == 1.0
    assert s["tokens"]["prompt_tokens"] == {"mean": 100.0, "total": 700}


def test_rate_has_wilson_interval():
    r = R.rate(0, 15)
    assert r["rate"] == 0 and r["ci95"][0] == 0 and r["ci95"][1] > 0.15
    assert R.rate(0, 0)["rate"] is None


META = {
    "created": "2026-12-16",
    "commit": "abc",
    "k": 5,
    "mode": "hybrid",
    "fusion": "weighted",
    "temperature": 0.0,
    "answer_model": "w",
    "answer_prompt_version": 1,
    "judge_model": "j",
    "judge_prompt_version": 1,
    "answer_prompt_sha256": "a" * 64,
    "judge_prompt_sha256": "b" * 64,
    "sample_seed": 1,
    "n_records": 7,
}


def test_markdown_has_the_metrics_table():
    md = R.render_markdown(R.summarize(records()), META)
    assert "gold chunk in context (Hit@5)" in md and "gold chunk cited" in md
    assert "correct refusals" in md and "false refusals" in md and "refusal + answer" in md
    assert "`w`, prompt v1" in md and "`j`, prompt v1" in md


def test_sample_is_seeded_and_order_free():
    ids = [f"q{i}" for i in range(100)]
    a = R.pick_sample(ids, 30, seed=5)
    assert a == R.pick_sample(list(reversed(ids)), 30, seed=5) and len(set(a)) == 30
    assert a != R.pick_sample(ids, 30, seed=6)


def test_sample_hides_judge_and_round_trips_grades():
    recs = records()
    text, dropped = R.render_sample(recs, META)
    assert not dropped and "faithfulness" not in text.lower().split("how to grade")[1]
    assert "| Your grade |" in text and R.NO_REFERENCE_CELL in text
    parsed = R.parse_sample(text)
    assert set(parsed) == {r["id"] for r in recs} and all(p["grade"] == "" for p in parsed.values())

    graded = text.replace("| q01 |", "| q01 |", 1)
    lines = []
    for line in graded.splitlines():
        if line.startswith("| 1 | q01 |") or line.startswith("| 2 | q02 |"):
            line = line[: line.rstrip().rfind("|")].rstrip()
            line = line[: line.rfind("|") + 1] + (" correct |" if "q01" in line else " wrong |")
        lines.append(line)
    previous = R.parse_sample("\n".join(lines))
    assert previous["q01"]["grade"] == "correct" and previous["q02"]["grade"] == "wrong"

    recs[1]["answer"]["text"] = "ሌላ መልስ [1]።"  # q02's answer changed: its grade is dropped
    again, dropped = R.render_sample(recs, META, previous)
    kept = R.parse_sample(again)
    assert kept["q01"]["grade"] == "correct" and kept["q02"]["grade"] == ""
    assert dropped == ["q02"]


def test_cells_escape_pipes_and_newlines():
    assert R.cell("a|b\nc") == "a\\|b<br>c"
    rec = record(1, text="ሀ | ለ\nሐ [1]")
    text, _ = R.render_sample([rec], META)
    assert R.parse_sample(text)["q01"]["answer"] == "ሀ \\| ለ<br>ሐ [1]"


@pytest.mark.parametrize(
    ("value", "grade"),
    [
        ("correct", "correct"),
        (" **Partly correct** ", "partly correct"),
        ("partial", "partly correct"),
        ("W", "wrong"),
        ("", None),
    ],
)
def test_grade_normalization(value, grade):
    assert R.normalize_grade(value) == grade


def test_unreadable_grade():
    with pytest.raises(ValueError):
        R.normalize_grade("maybe")


def test_foreign_script_metric():
    recs = records()
    recs[0]["answer"]["foreign_chars"] = ["व", "ा"]
    recs[1]["answer"]["foreign_chars"] = ["。"]
    s = R.summarize(recs)["script"]
    assert s["answers_with_foreign_script"] == R.rate(2, 7)
    assert s["foreign_chars"] == {"व": 1, "ा": 1, "。": 1}
    md = R.render_markdown(R.summarize(recs), META)
    assert "answers with foreign-script characters" in md and "U+0935" in md


def _version(recs, **changes):
    import copy

    out = copy.deepcopy(recs)
    for idx, fn in changes.items():
        fn(out[int(idx[1:])])
    return out


def test_compare_prompts_paired_and_switch_rule():
    base = records()
    base[0]["answer"]["citations"] = []  # q01: uncited answer in v1
    better = _version(
        base,
        i0=lambda r: r["answer"]["citations"].append({"n": 1}),  # v2 cites it
    )
    cmp = R.compare_prompts(base, better)
    m = cmp["metrics"]
    assert m["uncited_answer"]["base"]["count"] == 1 and m["uncited_answer"]["new"]["count"] == 0
    assert m["uncited_answer"]["paired"]["worse"] == 1  # new - base = -1 on one question
    assert m["false_refusal"]["base"]["n"] == 4 and m["uncited_answer"]["base"]["n"] == 7
    assert cmp["switch_allowed"] and cmp["n_questions"] == 7

    def refuse(r):
        r["answer"]["kind"] = "refusal"
        r["judge"]["correctness"] = "wrong"

    worse = _version(base, i0=refuse)  # q01 (judged correct) becomes a false refusal
    cmp = R.compare_prompts(base, worse)
    assert not cmp["switch_allowed"]
    assert cmp["reasons"] == [
        "it has more false refusals",
        "it has fewer judge-correct answers",
    ]
    lines = "\n".join(R.render_comparison(cmp, 1, 2, 1))
    assert "v2 stays off" in lines and "**Default prompt: v1**" in lines
    assert "false refusals" in lines and "judge: correct" in lines


def test_compare_prompts_needs_same_questions():
    base = records()
    with pytest.raises(ValueError):
        R.compare_prompts(base, list(reversed(base)))


def test_report_says_when_no_hand_grades_exist():
    md = R.render_markdown(R.summarize(records()), {**META, "hand_grades": 0})
    assert "No hand grades were made" in md and "no hand grades were made" in md
    graded = R.render_markdown(R.summarize(records()), {**META, "hand_grades": 12})
    assert "No hand grades" not in graded and "12 answers" in graded
