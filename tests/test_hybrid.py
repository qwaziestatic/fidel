import pytest

from fidel.retrieval.hybrid import rrf, weighted_scores


def _ids(hits):
    return [doc for doc, _ in hits]


# ---------------------------------------------------------------- RRF


def test_rrf_hand_computed():
    # k = 60. a: 1/61 + 1/62; b: 1/62 + 1/61; c: 1/63; d: 1/63
    hits = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    scores = dict(hits)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["d"] == pytest.approx(1 / 63)
    # Ties keep first-appearance order: a before b, c before d.
    assert _ids(hits) == ["a", "b", "c", "d"]


def test_rrf_rewards_agreement():
    # x is 2nd in both lists, y is 1st in one list only: 2/62 > 1/61.
    hits = rrf([["y", "x"], ["z", "x"]], k=60)
    assert _ids(hits)[0] == "x"


def test_rrf_small_k_favours_top_ranks():
    # k = 0: y = 1/1 = 1.0 and x = 1/2 + 1/2 = 1.0 tie, so y (seen first) stays ahead.
    hits = rrf([["y", "x"], ["z", "x"]], k=0)
    assert dict(hits)["x"] == pytest.approx(1.0)
    assert _ids(hits)[:2] == ["y", "x"]


def test_rrf_weights_and_limit():
    hits = rrf([["a"], ["b"]], k=60, weights=[1.0, 2.0], limit=1)
    assert hits == [("b", pytest.approx(2 / 61))]


def test_rrf_rejects_bad_input():
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        rrf([["a"]], k=-1)


# ---------------------------------------------------------------- weighted scores


def test_weighted_scores_hand_computed():
    bm25 = [("a", 10.0), ("b", 6.0), ("c", 2.0)]  # normalized: a 1.0, b 0.5, c 0.0
    dense = [("b", 0.9), ("d", 0.7), ("a", 0.5)]  # normalized: b 1.0, d 0.5, a 0.0
    hits = weighted_scores([bm25, dense], weights=[0.5, 0.5])
    scores = dict(hits)
    assert scores["a"] == pytest.approx(0.5)
    assert scores["b"] == pytest.approx(0.75)
    assert scores["c"] == pytest.approx(0.0)
    assert scores["d"] == pytest.approx(0.25)
    assert _ids(hits) == ["b", "a", "d", "c"]


def test_weighted_scores_constant_list_counts_as_one():
    hits = weighted_scores([[("a", 3.0), ("b", 3.0)]])
    assert dict(hits) == {"a": 1.0, "b": 1.0}


def test_weighted_scores_skips_empty_lists():
    assert weighted_scores([[], [("a", 1.0)]], weights=[0.5, 0.5]) == [("a", 0.5)]
