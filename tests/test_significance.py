import numpy as np
import pytest

from fidel.eval.significance import paired_comparison


def test_identical_systems_are_not_significant():
    scores = [0.0, 0.5, 1.0, 1 / 3]
    result = paired_comparison(scores, scores)
    assert result["diff"] == 0.0
    assert result["p"] == 1.0
    assert not result["significant"]
    assert result["ci95"] == [0.0, 0.0]


def test_clear_improvement_is_significant_and_interval_excludes_zero():
    rng = np.random.default_rng(1)
    baseline = rng.uniform(0, 0.6, size=500)
    system = baseline + 0.2 + rng.normal(0, 0.05, size=500)
    result = paired_comparison(baseline, system, n_bootstrap=2000)
    assert result["diff"] == pytest.approx(0.2, abs=0.01)
    assert result["p"] < 1e-10
    assert result["significant"]
    low, high = result["ci95"]
    assert 0 < low < result["diff"] < high


def test_noise_only_is_usually_not_significant():
    rng = np.random.default_rng(2)
    baseline = rng.uniform(0, 1, size=300)
    system = baseline + rng.normal(0, 0.1, size=300)  # mean difference ~0
    result = paired_comparison(baseline, system, n_bootstrap=2000)
    low, high = result["ci95"]
    assert low < 0 < high
    assert not result["significant"]


def test_hand_checked_counts_and_mean():
    result = paired_comparison([0.0, 1.0, 0.5, 0.5], [1.0, 1.0, 0.0, 0.5], n_bootstrap=100)
    assert result["diff"] == pytest.approx((1 + 0 - 0.5 + 0) / 4)
    assert (result["better"], result["worse"]) == (1, 1)


def test_bootstrap_is_reproducible_with_a_seed():
    a, b = [0.1, 0.4, 0.9, 0.2, 0.7], [0.3, 0.4, 1.0, 0.1, 0.9]
    assert paired_comparison(a, b)["ci95"] == paired_comparison(a, b)["ci95"]


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_comparison([0.1, 0.2], [0.1])


def test_wilson_interval():
    from fidel.eval.significance import wilson_interval

    low, high = wilson_interval(0, 30)
    assert low == 0.0 and 0.11 < high < 0.12  # never zero width, even at 0 of 30
    low, high = wilson_interval(30, 30)
    assert 0.88 < low < 0.89 and high == 1.0
    low, high = wilson_interval(15, 30)
    assert abs((low + high) / 2 - 0.5) < 1e-9 and 0.33 < low < 0.34
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(31, 30)
