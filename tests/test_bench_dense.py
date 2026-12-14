"""The precomputed-query-embeddings checks in scripts/bench_dense.py."""

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_dense.py"


@pytest.fixture
def bench_dense(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("bench_dense", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ids = tmp_path / "test_query_ids.txt"
    ids.write_bytes(b"5\n2\n9\n")
    monkeypatch.setattr(module, "TEST_IDS_PATH", ids)
    return module


def _emb_dir(tmp_path, sha, files):
    directory = tmp_path / "emb"
    directory.mkdir()
    for name in files:
        (directory / name).write_bytes(b"")
    meta = {"query_files": files, "test_ids_sha256": sha}
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return directory


SHA = hashlib.sha256(b"5\n2\n9\n").hexdigest()
FILES = {"queries.npy": "", "queries-prompted.npy": "query: "}


def test_picks_the_file_made_with_the_same_prompt(bench_dense, tmp_path):
    directory = _emb_dir(tmp_path, SHA, FILES)
    stored = bench_dense.read_meta(directory)
    assert bench_dense.precomputed_queries(directory, stored, "") == directory / "queries.npy"
    prompted = bench_dense.precomputed_queries(directory, stored, "query: ")
    assert prompted == directory / "queries-prompted.npy"


def test_no_file_for_another_prompt_means_encode_locally(bench_dense, tmp_path):
    directory = _emb_dir(tmp_path, SHA, FILES)
    stored = bench_dense.read_meta(directory)
    assert bench_dense.precomputed_queries(directory, stored, "passage: ") is None
    assert bench_dense.precomputed_queries(directory, None, "") is None


def test_refuses_query_embeddings_from_a_different_split(bench_dense, tmp_path):
    directory = _emb_dir(tmp_path, "0" * 64, FILES)
    with pytest.raises(SystemExit, match="different test split"):
        bench_dense.precomputed_queries(directory, bench_dense.read_meta(directory), "")


def _run_main(bench_dense, monkeypatch, tmp_path, *argv):
    from fidel.eval.bench import Benchmark

    tiny = Benchmark([0, 1], ["a", "b"], [0], ["a"], {0: {0}})
    monkeypatch.setattr(bench_dense, "load_benchmark", lambda limit=None: tiny)
    monkeypatch.setattr(bench_dense, "cache_dir", lambda model: tmp_path / "emb")
    monkeypatch.setattr("sys.argv", ["bench_dense.py", *argv])
    bench_dense.main()


def test_precomputed_only_refuses_to_load_the_model(bench_dense, monkeypatch, tmp_path):
    def no_model(*args, **kwargs):
        raise AssertionError("the model must not be loaded")

    # A stand-in module: importing the real sentence-transformers takes ~40 s.
    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = no_model
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    with pytest.raises(SystemExit, match=r"--precomputed-only: no usable passages\.npy"):
        _run_main(bench_dense, monkeypatch, tmp_path, "--precomputed-only")


def test_precomputed_only_needs_the_query_file(bench_dense, monkeypatch, tmp_path):
    directory = _emb_dir(tmp_path, SHA, {"queries.npy": ""})
    (directory / "passages.npy").write_bytes(b"")
    with pytest.raises(SystemExit, match="--precomputed-only: no usable query file"):
        _run_main(bench_dense, monkeypatch, tmp_path, "--precomputed-only", "--query-prefix", "x")


@pytest.mark.parametrize("extra", [["--limit", "5"], ["--encode-only"]])
def test_precomputed_only_rejects_limit_and_encode_only(bench_dense, monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit, match="cannot be combined"):
        _run_main(bench_dense, monkeypatch, tmp_path, "--precomputed-only", *extra)
