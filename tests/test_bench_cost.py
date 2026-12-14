"""Which rows scripts/bench_cost.py --all measures: none that use a NOT_MEASURED_HERE model."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_cost.py"
E5 = "intfloat/multilingual-e5-large-instruct"
BASE = "rasyosef/roberta-amharic-text-embedding-base"


@pytest.fixture(scope="module")
def bench_cost():
    spec = importlib.util.spec_from_file_location("bench_cost", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROWS = {
    "bm25": {"model": "bm25", "settings": {}},
    "dense:base": {"model": BASE, "settings": {}},
    "dense:e5": {"model": E5, "settings": {}},
    "dense:e5+prompts": {"model": E5, "settings": {}},
    "hybrid:rrf(bm25+base)": {
        "model": "bm25 + dense:base",
        "settings": {"dense_run": "dense:base"},
    },
    "hybrid:rrf(bm25+e5)": {"model": "bm25 + dense:e5", "settings": {"dense_run": "dense:e5"}},
}


@pytest.mark.parametrize(
    ("name", "measured"),
    [
        ("bm25", True),
        ("dense:base", True),
        ("hybrid:rrf(bm25+base)", True),
        ("dense:e5", False),
        ("dense:e5+prompts", False),
        ("hybrid:rrf(bm25+e5)", False),
    ],
)
def test_all_skips_models_not_measured_here(bench_cost, name, measured):
    assert bench_cost.measured_by_all(name, ROWS) is measured


def test_both_multilingual_baselines_are_skipped(bench_cost):
    assert E5 in bench_cost.NOT_MEASURED_HERE
    assert "Snowflake/snowflake-arctic-embed-l-v2.0" in bench_cost.NOT_MEASURED_HERE
