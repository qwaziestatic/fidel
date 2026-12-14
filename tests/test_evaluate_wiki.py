import pytest

from fidel.evalset import evaluate
from fidel.evalset.evaluate import BASELINE, breakdowns, compare, render_markdown, score, verdict


def test_chunk_and_article_levels():
    s = score(["5-0", "7-2", "7-0"], ["7-0"])
    assert s["chunk_mrr@10"] == pytest.approx(1 / 3) and s["chunk_hit@10"] == 1.0
    assert s["article_mrr@10"] == pytest.approx(1 / 2)  # 7-2 is from the same article
    miss = score(["5-0"] * 10 + ["7-0"], ["7-0", "8-1"])
    assert miss == {m: 0.0 for m in evaluate.METRICS}
    extra = score(["8-3", "8-1"], ["7-0", "8-1"])  # a second marked chunk counts as a hit
    assert extra["chunk_mrr@10"] == 0.5 and extra["article_mrr@10"] == 1.0


def test_verdicts():
    assert "too few" in verdict(None)
    assert verdict({"ci95": [0.01, 0.2]}).startswith("better")
    assert verdict({"ci95": [-0.2, -0.01]}).startswith("worse")
    assert verdict({"ci95": [-0.15, 0.1]}).startswith("too wide")
    assert verdict({"ci95": [-0.03, 0.02]}).startswith("no difference")


def per_question(n):
    base = [{m: 1.0 if i % 2 else 0.5 for m in evaluate.METRICS} for i in range(n)]
    worse = [{m: 0.0 for m in evaluate.METRICS} for _ in range(n)]
    return {BASELINE: base, "bm25": worse}


def test_compare_needs_two_questions():
    one = compare(per_question(1))
    assert one["bm25"]["chunk_mrr@10"]["verdict"].startswith("too few")
    many = compare(per_question(40))["bm25"]["chunk_mrr@10"]
    assert many["diff"] == pytest.approx(-0.75) and many["verdict"].startswith("worse")


RECORDS = [
    {
        "id": "a",
        "origin": "llm_draft",
        "edited": False,
        "topic": "sport",
        "overlap": 0.9,
        "too_easy": True,
    },
    {"id": "b", "origin": "llm_draft", "edited": True, "topic": "sport", "overlap": 0.3},
    {"id": "c", "origin": "user", "topic": "history", "overlap": 0.1},
]


def test_breakdowns():
    pq = per_question(3)
    b = breakdowns(RECORDS, pq)
    origin = {r["group"]: r for r in b["origin"]}
    assert set(origin) == {"unedited draft", "edited draft", "written by reviewer"}
    assert origin["unedited draft"]["too_easy"] == 1
    assert origin["edited draft"][BASELINE] == 1.0
    topic = {r["group"]: r["n"] for r in b["topic"]}
    assert topic == {"sport": 2, "history": 1}
    assert [r["group"] for r in b["overlap"]] == ["0.00-0.25", "0.25-0.50", "0.75-1.00"]


META = {
    "split": "test",
    "n_questions": 0,
    "counts_by_split": {},
    "split_seed": 1,
    "reviewed_sha256": "ab" * 32,
    "dump": "d",
    "n_chunks": 10,
    "dense_model": "m",
    "dense_revision": "abcdef0123",
    "candidates": 100,
    "weights": [0.5, 0.5],
    "rrf_k": 60,
    "commit": "c",
    "date": "2026-12-14",
}


def test_markdown_empty_and_full():
    empty = render_markdown({"meta": META, "summary": {}, "comparisons": {}, "breakdowns": {}})
    assert "No accepted questions" in empty
    pq = per_question(3)
    result = {
        "meta": META | {"n_questions": 3},
        "summary": evaluate.summarize(pq),
        "comparisons": compare(pq),
        "breakdowns": breakdowns(RECORDS, pq),
    }
    md = render_markdown(result)
    assert "| bm25 | 0.000 |" in md and "## By topic" in md and "too easy" in md
    assert "chunk Hit@10" in md and "Recall" not in md.split("Hit@10: share")[0]
    assert "| bm25 | chunk_mrr@10 | -0.667 |" in md
    one = per_question(1)
    md1 = render_markdown(
        {
            "meta": META | {"n_questions": 1},
            "summary": evaluate.summarize(one),
            "comparisons": compare(one),
            "breakdowns": breakdowns(RECORDS[:1], one),
        }
    )
    assert "Too few questions to compare" in md1 and "| bm25 | chunk_mrr@10" not in md1
