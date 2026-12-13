import json
import subprocess

import pytest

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
    results.record(_row("bm25", note="a note", compare_to="bm25"), json_path, md_path)

    rows = json.loads(json_path.read_text(encoding="utf-8"))["rows"]
    assert [r["name"] for r in rows] == ["bm25"]
    assert rows[0]["commit"] and rows[0]["date"]

    md = md_path.read_text(encoding="utf-8")
    assert "Do not edit by hand" in md
    # Main table: metrics, then cost columns (not measured yet), then the commit.
    assert "| bm25 | 0.500 | 0.600 | 0.700 | 0.800 | 0.900 | – | – | – | – |" in md
    # Settings table.
    assert "| bm25 | bm25 | k1=1.5 | 4,471 | 44,708 |" in md
    # Compared with the published BM25 numbers: 0.500 - 0.657 = -0.157
    assert "0.500 / 0.657 (-0.157)" in md
    assert "- **Published bm25**: Not comparable" in md
    assert "- **bm25**: a note" in md
    # LF on every OS, so results/ never trips Git's line-ending conversion on Windows.
    assert b"\r\n" not in json_path.read_bytes()
    assert b"\r\n" not in md_path.read_bytes()


def test_record_replaces_rows_with_the_same_name(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    results.record(_row("a", model="m"), json_path, md_path)
    results.record(_row("b", model="m"), json_path, md_path)
    results.record({**_row("a", model="m"), "settings": {"k1": 2.0}}, json_path, md_path)

    rows = json.loads(json_path.read_text(encoding="utf-8"))["rows"]
    assert [r["name"] for r in rows] == ["b", "a"]
    assert rows[1]["settings"] == {"k1": 2.0}
    assert "Compared with the published" not in md_path.read_text(encoding="utf-8")


def test_only_rows_with_compare_to_are_compared(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    results.record(_row("bm25:no-fold"), json_path, md_path)  # an ablation: no compare_to
    assert "Compared with the published" not in md_path.read_text(encoding="utf-8")


def test_partially_published_numbers_show_a_dash(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    base256 = "rasyosef/roberta-amharic-text-embedding-base@256"
    results.record(_row("dense@256", compare_to=base256), json_path, md_path)
    md = md_path.read_text(encoding="utf-8")
    assert "0.500 / 0.769 (-0.269)" in md  # MRR@10 is on the model card (0.7686)
    assert "0.800 / –" in md  # Recall@50 is not


def test_record_cost_fills_the_cost_columns(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    results.record(_row("bm25"), json_path, md_path)
    results.record_cost(
        "bm25", {"p50_ms": 4.25, "p95_ms": 9.0, "peak_ram_mb": 1234.4}, json_path, md_path
    )
    md = md_path.read_text(encoding="utf-8")
    assert "| bm25 | 0.500 | 0.600 | 0.700 | 0.800 | 0.900 | 4.2 | 9.0 | 1,234 | – |" in md
    with pytest.raises(SystemExit):
        results.record_cost("missing", {}, json_path, md_path)


def test_learned_notes_are_appended_from_next_to_the_markdown(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    (tmp_path / "bench_learned.md").write_text("## What we learned\n\nText.\n", encoding="utf-8")
    results.record(_row("bm25"), json_path, md_path)
    assert md_path.read_text(encoding="utf-8").endswith("## What we learned\n\nText.\n")


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "code.py").write_text("x = 1\n")
    (tmp_path / "results" / "bench.json").write_text("{}\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_git_commit_is_clean_on_a_fresh_commit(repo):
    assert not results.git_commit(repo).endswith("-dirty")


def test_git_commit_ignores_changes_under_results(repo):
    (repo / "results" / "bench.json").write_text('{"rows": []}\n')
    assert not results.git_commit(repo).endswith("-dirty")


def test_git_commit_flags_changed_code(repo):
    (repo / "code.py").write_text("x = 2\n")
    assert results.git_commit(repo).endswith("-dirty")


def test_significance_marks_rows_and_renders_a_section(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    results.record(_row("base", model="m"), json_path, md_path)
    results.record(_row("hybrid", model="m"), json_path, md_path)
    sig = {
        "baseline": "base",
        "diff": 0.0298,
        "ci95": [0.021, 0.0386],
        "p": 3e-12,
        "significant": True,
        "n_queries": 4471,
        "better": 600,
        "worse": 300,
        "n_bootstrap": 10000,
        "seed": 0,
    }
    results.update_rows({"hybrid": {"significance": sig}}, json_path, md_path)
    md = md_path.read_text(encoding="utf-8")
    assert "| hybrid | 0.500 † | 0.600 |" in md
    assert "| base | 0.500 | 0.600 |" in md
    assert "## Significance vs base" in md
    assert "| hybrid | +0.0298 | [+0.0210, +0.0386] | <1e-4 | 600 / 300 | yes † |" in md


def test_prompts_with_newlines_do_not_break_the_table(tmp_path):
    json_path, md_path = tmp_path / "bench.json", tmp_path / "bench.md"
    row = _row("e5+prompts", model="m")
    row["settings"] = {"query_prefix": "Instruct: x\nQuery: ", "sep": "a|b"}
    results.record(row, json_path, md_path)
    md = md_path.read_text(encoding="utf-8")
    assert "query_prefix=Instruct: x\\nQuery: , sep=a\\|b |" in md
