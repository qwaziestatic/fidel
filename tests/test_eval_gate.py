import hashlib
import json

import numpy as np
import pytest

from fidel.eval import gate
from fidel.eval.gate import EvalSet, compare, threshold


def test_threshold_scales_with_set_size():
    assert threshold(300) == 0.02
    assert threshold(100) == 0.02
    assert threshold(30) == pytest.approx(2 / 30)
    assert threshold(10) == 0.2


def test_compare_fails_only_beyond_threshold():
    base = {"wiki": {"bm25": {"mrr@10": 0.90, "hit@10": 1.0}}}
    sizes = {"wiki": 30}
    # Two of 30 questions losing a hit is a drop of 2/30: allowed, exactly at the limit.
    ok = compare({"wiki": {"bm25": {"mrr@10": 0.85, "hit@10": 1 - 2 / 30}}}, base, sizes)
    assert not any(r["failed"] for r in ok)
    bad = compare({"wiki": {"bm25": {"mrr@10": 0.80, "hit@10": 1 - 3 / 30}}}, base, sizes)
    assert [r["metric"] for r in bad if r["failed"]] == ["mrr@10", "hit@10"]
    better = compare({"wiki": {"bm25": {"mrr@10": 0.99, "hit@10": 1.0}}}, base, sizes)
    assert not any(r["failed"] for r in better)
    missing = compare({"wiki": {"dense": {"mrr@10": 0.9}}}, base, sizes)
    assert missing[0]["failed"] and missing[0]["baseline"] is None


def unit(rows):
    v = np.asarray(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def tiny_set():
    texts = ["አዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት።", "ጎንደር የፋሲል ከተማ ናት።", "ሐረር የጀጎል ግንብ ከተማ ናት።"]
    return EvalSet(
        name="wiki",
        second_metric="hit@10",
        queries=[
            {"id": "q1", "text": "የኢትዮጵያ ዋና ከተማ", "relevant": ["p0"]},
            {"id": "q2", "text": "ፋሲል ከተማ", "relevant": ["p1"]},
        ],
        passage_ids=["p0", "p1", "p2"],
        texts=texts,
        embeddings=unit([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    )


def fake_encoder(texts):
    """Query vectors pointing at the passage they ask about (stand-in for the model)."""
    lookup = {"የኢትዮጵያ ዋና ከተማ": [1, 0.1, 0], "ፋሲል ከተማ": [0.1, 1, 0]}
    return unit([lookup.get(t, [0, 0, 1]) for t in texts])


def test_rankings_and_scores_use_production_retrievers():
    s = tiny_set()
    ranked = gate.rankings(s, fake_encoder)
    assert set(ranked) == {"bm25", "dense", "hybrid"}
    assert ranked["dense"][0][0] == "p0" and ranked["dense"][1][0] == "p1"
    scores = gate.score(s, ranked)
    assert scores["dense"] == {"mrr@10": 1.0, "hit@10": 1.0}
    assert scores["hybrid"]["mrr@10"] == 1.0


def test_passage_check_detects_changed_embeddings():
    s = tiny_set()
    same = gate.passage_check([s], lambda texts: s.embeddings[[s.texts.index(t) for t in texts]])
    assert len(same) == 3 and all(c["ok"] for c in same)
    rotated = gate.passage_check([s], lambda texts: unit([[1, 1, 1]] * len(texts)))
    assert not any(c["ok"] for c in rotated)


def test_token_check_detects_normalization_change(monkeypatch):
    s = tiny_set()
    expected = gate.expected_tokens([s], n=3)
    assert gate.token_check(expected, [s]) == {"checked": 5, "differ": []}
    import importlib

    normalize = importlib.import_module("fidel.text.normalize")
    monkeypatch.setattr(normalize, "_fold_table", lambda homophones, fourth: {})
    differ = gate.token_check(expected, [s])["differ"]
    # Folding off changes words with ሐ, ኀ, ሠ ...: only the ሐረር passage has one.
    assert [(d["kind"], d["id"], d["stored"], d["now"]) for d in differ] == [
        ("passage", "p2", ["ሀረር"], ["ሐረር"])
    ]


def test_load_fixture_checks_hashes(tmp_path):
    s = tiny_set()
    (tmp_path / "q.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in s.queries), encoding="utf-8"
    )
    (tmp_path / "p.jsonl").write_text(
        "".join(
            json.dumps({"id": i, "text": t}, ensure_ascii=False) + "\n"
            for i, t in zip(s.passage_ids, s.texts, strict=True)
        ),
        encoding="utf-8",
    )
    np.save(tmp_path / "e.npy", s.embeddings.astype(np.float16))
    files = {
        n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()
        for n in ("q.jsonl", "p.jsonl", "e.npy")
    }
    meta = {
        "dim": 3,
        "files": files,
        "sets": [
            {
                "name": "wiki",
                "second_metric": "hit@10",
                "queries": "q.jsonl",
                "passages": "p.jsonl",
                "embeddings": "e.npy",
            }
        ],
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _, [loaded] = gate.load_fixture(tmp_path)
    assert loaded.passage_ids == s.passage_ids and loaded.embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(loaded.embeddings, axis=1), 1.0)
    (tmp_path / "p.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match its hash"):
        gate.load_fixture(tmp_path)


def test_baseline_problems_and_markdown():
    meta = {"files": {"a": "1"}, "model": "m", "model_revision": "r" * 40}
    good = {"fixture_sha256": gate.fixture_sha256(meta), "model": "m", "model_revision": "r" * 40}
    assert gate.baseline_problems(good, meta) == []
    assert len(gate.baseline_problems(good | {"fixture_sha256": "x", "model": "n"}, meta)) == 2
    rows = compare(
        {"wiki": {"bm25": {"mrr@10": 0.5}}}, {"wiki": {"bm25": {"mrr@10": 0.9}}}, {"wiki": 30}
    )
    checks = [{"set": "wiki", "id": "p0", "cosine": 1.0, "ok": True}]
    tokens = {"checked": 5, "differ": []}
    md = gate.render_markdown(rows, checks, tokens, [], meta, {"wiki": 30})
    assert (
        "FAILED" in md and "| wiki | bm25 | mrr@10 | 0.900 | 0.500 | -0.400 | 0.067 | FAIL |" in md
    )
    assert not gate.passed(rows, checks, tokens, [])
    ok_rows = compare(
        {"wiki": {"bm25": {"mrr@10": 0.9}}}, {"wiki": {"bm25": {"mrr@10": 0.9}}}, {"wiki": 30}
    )
    assert gate.passed(ok_rows, checks, tokens, [])
    assert "| +0.000 |" in gate.render_markdown(ok_rows, checks, tokens, [], meta, {"wiki": 30})
    bad_tokens = {
        "checked": 5,
        "differ": [{"kind": "query", "set": "wiki", "id": "q1", "stored": ["a"], "now": ["b"]}],
    }
    assert not gate.passed(ok_rows, checks, bad_tokens, [])
    assert "FAIL, 1 differ" in gate.render_markdown(
        ok_rows, checks, bad_tokens, [], meta, {"wiki": 30}
    )
    assert not gate.passed(ok_rows, checks, tokens, ["the baseline was made on another fixture"])


def test_committed_fixture_is_intact():
    """The committed fixture matches its hashes and the committed baseline was made on it."""
    meta, sets = gate.load_fixture()
    assert {s.name: len(s.queries) for s in sets} == {"bench": 300, "wiki": 30}
    assert all(s.embeddings.shape[1] == meta["dim"] for s in sets)
    baseline = json.loads(gate.BASELINE.read_text(encoding="utf-8"))
    assert gate.baseline_problems(baseline, meta) == []
    assert gate.token_check(gate.load_tokens(meta), sets)["differ"] == []
