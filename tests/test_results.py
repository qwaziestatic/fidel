import json

from fidel.eval import results

METRICS = {"mrr@10": 0.5, "ndcg@10": 0.6, "recall@10": 0.7, "recall@50": 0.8, "recall@100": 0.9}


def _row(name, model="bm25", **extra):
    return {
        "name": name,
        "model": model,
        "settings": {"k1": 1.5},
        "metrics": METRICS,
        "n_queries": 4471,
        "n_corpus": 44708,
        **extra,
    }


def test_record_writes_json_and_markdown(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    results.record(_row("bm25", note="a note"), json_path, md_path)

    rows = json.loads(json_path.read_text(encoding="utf-8"))["rows"]
    assert [r["name"] for r in rows] == ["bm25"]
    assert rows[0]["commit"] and rows[0]["date"]

    md = md_path.read_text(encoding="utf-8")
    assert "Do not edit by hand" in md
    assert "| bm25 | bm25 | k1=1.5 | 0.500 | 0.600 | 0.700 | 0.800 | 0.900 | 4,471 | 44,708 |" in md
    # Compared with the published BM25 numbers: 0.500 - 0.657 = -0.157
    assert "0.500 / 0.657 (-0.157)" in md
    assert "- **Published bm25**: Not comparable" in md
    assert "- **bm25**: a note" in md


def test_record_replaces_rows_with_the_same_name(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    results.record(_row("a", model="m"), json_path, md_path)
    results.record(_row("b", model="m"), json_path, md_path)
    results.record({**_row("a", model="m"), "settings": {"k1": 2.0}}, json_path, md_path)

    rows = json.loads(json_path.read_text(encoding="utf-8"))["rows"]
    assert [r["name"] for r in rows] == ["b", "a"]
    assert rows[1]["settings"] == {"k1": 2.0}
    assert "Compared with the published" not in md_path.read_text(encoding="utf-8")
