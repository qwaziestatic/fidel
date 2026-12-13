import numpy as np
import pytest

from fidel.retrieval.bm25 import NO_HIT, BM25Index
from fidel.retrieval.dense import normalize_rows, search, truncate
from fidel.text.normalize import NormalizeConfig

# ---------------------------------------------------------------- dense


def test_normalize_rows_gives_unit_length():
    out = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out.dtype == np.float32
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])


def test_truncate_keeps_leading_dims_and_renormalizes():
    vectors = normalize_rows(np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 0.0, 0.0, 5.0]]))
    out = truncate(vectors, 2)
    assert out.shape == (2, 2)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.allclose(out[0], [2**-0.5, 2**-0.5])
    assert np.allclose(out[1], [1.0, 0.0])


def test_truncate_rejects_bad_dims():
    with pytest.raises(ValueError):
        truncate(np.ones((1, 4)), 5)


def test_search_returns_best_first_with_cosine_scores():
    passages = normalize_rows(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    queries = normalize_rows(np.array([[1.0, 0.1], [0.0, 1.0]]))
    indices, scores = search(queries, passages, k=2)
    assert indices.tolist() == [[0, 2], [1, 2]]
    assert scores[1, 0] == pytest.approx(1.0)
    assert scores[1, 1] == pytest.approx(2**-0.5, abs=1e-6)


def test_search_caps_k_at_corpus_size():
    passages = normalize_rows(np.eye(2))
    indices, _ = search(passages, passages, k=10)
    assert indices.shape == (2, 2)


# ---------------------------------------------------------------- BM25

DOCS = [
    "የኢትዮጵያ ዋና ከተማ አዲስ አበባ ነው።",
    "ሐገር ሰላም ናት፣ ህዝቡም ደስተኛ ነው።",
    "Abebe Bikila won the marathon in Rome.",
]


def test_bm25_finds_the_matching_passage():
    index = BM25Index.build(DOCS)
    indices, scores = index.search(["አዲስ አበባ", "marathon ROME"], k=3)
    assert indices[0, 0] == 0
    assert indices[1, 0] == 2
    assert scores[0, 0] > 0


def test_bm25_uses_homophone_folding_from_the_config():
    folded = BM25Index.build(DOCS)
    assert folded.search(["ሀገር"], k=1)[0][0, 0] == 1
    unfolded = BM25Index.build(DOCS, NormalizeConfig(fold_homophones=False))
    assert unfolded.search(["ሀገር"], k=1)[0][0, 0] == NO_HIT


def test_bm25_marks_zero_score_slots_as_no_hit():
    indices, scores = BM25Index.build(DOCS).search(["ማራቶን"], k=3)
    assert (indices == NO_HIT).all()
    assert (scores == 0).all()


def test_bm25_save_and_load_round_trip(tmp_path):
    config = NormalizeConfig(fold_fourth_order=True)
    index = BM25Index.build(DOCS, config)
    index.save(tmp_path / "idx")
    loaded = BM25Index.load(tmp_path / "idx")
    assert loaded.config == config
    assert loaded.size == 3
    assert loaded.search(["አዲስ አበባ"], k=3)[0].tolist() == index.search(["አዲስ አበባ"], k=3)[0].tolist()
