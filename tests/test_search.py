"""search() modes and fusion, with stand-in backends (src/fidel/retrieval/search.py)."""

import pytest

from fidel.retrieval.search import DEFAULT_FUSION, Searcher

BM25 = [("a", 12.0), ("b", 9.0), ("c", 3.0)]
DENSE = [("c", 0.90), ("b", 0.80), ("d", 0.50)]
ROWS = {cid: {"title": f"T{cid}", "url": f"https://am.wikipedia.org/wiki/{cid}", "text": cid}
        for cid in "abcd"}  # fmt: skip


@pytest.fixture
def searcher():
    calls = []

    def bm25(query, n):
        calls.append(("bm25", n))
        return BM25[:n]

    def dense(query, n):
        calls.append(("dense", n))
        return DENSE[:n]

    s = Searcher(bm25=bm25, dense=dense, fetch=lambda ids: {i: ROWS[i] for i in ids})
    s.calls = calls
    return s


def test_default_hybrid_is_weighted_minmax(searcher):
    assert DEFAULT_FUSION == "weighted"
    results = searcher.search("q", k=4)
    # bm25 min-max: a 1, b 2/3, c 0; dense: c 1, b 0.75, d 0 -> b 0.708, a 0.5, c 0.5, d 0
    assert [r.chunk_id for r in results] == ["b", "a", "c", "d"]
    assert results[0].score == pytest.approx(0.5 * 6 / 9 + 0.5 * 0.75)
    assert results[0].scores == {"bm25": 9.0, "dense": 0.80}


def test_rrf_is_selectable(searcher):
    results = searcher.search("q", k=4, fusion="rrf")
    # c: 1/63 + 1/61 = 0.032266 just beats b: 1/62 + 1/62 = 0.032258 (weighted gives b first)
    assert [r.chunk_id for r in results] == ["c", "b", "a", "d"]


def test_hybrid_takes_candidates_from_each_retriever(searcher):
    searcher.search("q", k=3)
    assert searcher.calls == [("bm25", 100), ("dense", 100)]


def test_single_modes_and_urls(searcher):
    bm25 = searcher.search("q", k=2, mode="bm25")
    assert [(r.chunk_id, r.score) for r in bm25] == [("a", 12.0), ("b", 9.0)]
    dense = searcher.search("q", k=1, mode="dense")
    assert dense[0].chunk_id == "c" and dense[0].url == "https://am.wikipedia.org/wiki/c"
    assert all(r.url and r.title for r in bm25 + dense)


def test_rejects_unknown_mode_or_fusion(searcher):
    with pytest.raises(ValueError, match="mode"):
        searcher.search("q", mode="sparse")
    with pytest.raises(ValueError, match="fusion"):
        searcher.search("q", fusion="max")


def test_empty_query_or_missing_rows(searcher):
    assert searcher.search("  ") == []
    searcher.fetch = lambda ids: {i: ROWS[i] for i in ids if i != "b"}
    assert "b" not in [r.chunk_id for r in searcher.search("q", k=4)]
