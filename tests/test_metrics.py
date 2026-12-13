"""Metrics against hand-computed toy examples."""

import math

import pytest

from fidel.eval.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k

RANKING = ["d1", "d2", "d3", "d4", "d5"]


# ---------------------------------------------------------------- MRR


def test_mrr_first_hit_at_rank_3():
    assert mrr_at_k(RANKING, {"d3"}, 10) == pytest.approx(1 / 3)


def test_mrr_uses_the_first_of_several_hits():
    assert mrr_at_k(RANKING, {"d4", "d2"}, 10) == pytest.approx(1 / 2)


def test_mrr_hit_outside_cutoff_scores_zero():
    assert mrr_at_k(RANKING, {"d5"}, 4) == 0.0
    assert mrr_at_k(RANKING, {"d5"}, 5) == pytest.approx(1 / 5)


def test_mrr_no_hit():
    assert mrr_at_k(RANKING, {"x"}, 10) == 0.0


# ---------------------------------------------------------------- nDCG


def test_ndcg_single_relevant_at_rank_1_is_perfect():
    assert ndcg_at_k(RANKING, {"d1"}, 10) == pytest.approx(1.0)


def test_ndcg_single_relevant_at_rank_3():
    # DCG = 1/log2(4) = 0.5; ideal DCG = 1/log2(2) = 1
    assert ndcg_at_k(RANKING, {"d3"}, 10) == pytest.approx(0.5)


def test_ndcg_two_relevant_at_ranks_2_and_4():
    # DCG = 1/log2(3) + 1/log2(5) = 0.6309 + 0.4307 = 1.0616
    # ideal = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309  ->  nDCG = 0.6509
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(RANKING, {"d2", "d4"}, 10) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(RANKING, {"d2", "d4"}, 10) == pytest.approx(0.6509, abs=1e-4)


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant, k = 2, both top-2 relevant -> perfect, even though one relevant is missed.
    assert ndcg_at_k(RANKING, {"d1", "d2", "d9"}, 2) == pytest.approx(1.0)


def test_ndcg_no_hit():
    assert ndcg_at_k(RANKING, {"x"}, 10) == 0.0


# ---------------------------------------------------------------- Recall


def test_recall_counts_share_of_relevant_found():
    assert recall_at_k(RANKING, {"d2", "d9"}, 10) == pytest.approx(0.5)
    assert recall_at_k(RANKING, {"d2", "d4"}, 3) == pytest.approx(0.5)
    assert recall_at_k(RANKING, {"d2", "d4"}, 4) == pytest.approx(1.0)


def test_recall_no_hit():
    assert recall_at_k(RANKING, {"x"}, 100) == 0.0


# ---------------------------------------------------------------- evaluate


def test_evaluate_averages_over_queries():
    run = {"q1": ["a", "b", "c"], "q2": ["x", "y", "z"], "q3": ["m"]}
    qrels = {"q1": {"a"}, "q2": {"z"}, "q3": {"nope"}}
    scores = evaluate(run, qrels, ["mrr@10", "recall@2", "ndcg@10"])
    assert scores["mrr@10"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert scores["recall@2"] == pytest.approx((1 + 0 + 0) / 3)
    assert scores["ndcg@10"] == pytest.approx((1 + 0.5 + 0) / 3)


def test_evaluate_scores_missing_query_as_zero():
    scores = evaluate({}, {"q1": {"a"}}, ["mrr@10"])
    assert scores == {"mrr@10": 0.0}


def test_evaluate_default_metric_names():
    scores = evaluate({"q": ["a"]}, {"q": {"a"}})
    assert list(scores) == ["mrr@10", "ndcg@10", "recall@10", "recall@50", "recall@100"]
    assert all(v == 1.0 for v in scores.values())


@pytest.mark.parametrize("bad", ["map@10", "mrr", "mrr@x"])
def test_evaluate_rejects_unknown_metrics(bad):
    with pytest.raises(ValueError):
        evaluate({"q": ["a"]}, {"q": {"a"}}, [bad])


def test_per_query_lists_each_query_in_qrels_order():
    from fidel.eval.metrics import per_query

    run = {"q1": ["a", "b"], "q2": ["x", "y"]}
    qrels = {"q2": {"y"}, "q1": {"a"}, "q3": {"z"}}
    assert per_query(run, qrels, "mrr@10") == pytest.approx([0.5, 1.0, 0.0])
    # The mean of per_query equals evaluate().
    assert sum(per_query(run, qrels, "recall@1")) / 3 == pytest.approx(
        evaluate(run, qrels, ["recall@1"])["recall@1"]
    )
