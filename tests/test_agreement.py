import pytest

from fidel.eval.agreement import agreement, cohen_kappa, confusion, percent_agreement

LABELS = ("correct", "partly correct", "wrong")


def test_perfect_and_empty():
    pairs = [("correct", "correct"), ("wrong", "wrong"), ("partly correct", "partly correct")]
    assert percent_agreement(pairs) == 1.0 and cohen_kappa(pairs) == 1.0
    assert percent_agreement([]) is None and cohen_kappa([]) is None


def test_kappa_known_value():
    # 2x2 textbook case: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> p_o .7, p_e .5, kappa .4
    pairs = (
        [("correct", "correct")] * 20
        + [("correct", "wrong")] * 5
        + [("wrong", "correct")] * 10
        + [("wrong", "wrong")] * 15
    )
    assert percent_agreement(pairs) == pytest.approx(0.7)
    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_kappa_undefined_when_one_label_only():
    assert cohen_kappa([("correct", "correct")] * 4) is None


def test_kappa_below_chance():
    pairs = [("correct", "wrong"), ("wrong", "correct")]
    assert cohen_kappa(pairs) == pytest.approx(-1.0)


def test_confusion_rows_are_first_rater():
    pairs = [("correct", "wrong"), ("correct", "correct"), ("wrong", "wrong")]
    assert confusion(pairs, LABELS) == [[1, 0, 1], [0, 0, 0], [0, 0, 1]]
    out = agreement(pairs, LABELS)
    assert out["n"] == 3 and out["labels"] == list(LABELS)
