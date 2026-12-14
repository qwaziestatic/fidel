"""Chunk export and embedding import checks (src/fidel/ingest/corpus.py, stats.py)."""

import hashlib
import json

import numpy as np
import pytest

from fidel.ingest.chunk import chunk_article
from fidel.ingest.corpus import NORMALIZATION, export_sha256, read_imported, write_export
from fidel.ingest.stats import load_stats, update_stats

MODEL = "rasyosef/roberta-amharic-text-embedding-base"


@pytest.fixture
def chunks():
    return chunk_article(1, "ሀ", "u1", "ሀ ለ።") + chunk_article(2, "ለ", "u2", "መ ሰ።")


def test_export_file_and_sha(tmp_path, chunks):
    path = tmp_path / "chunks.jsonl"
    sha = write_export(chunks, path)
    data = path.read_bytes()
    assert sha == hashlib.sha256(data).hexdigest() == export_sha256(chunks)
    assert b"\r\n" not in data
    lines = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    assert lines == [{"chunk_id": "1-0", "text": "ሀ\nሀ ለ።"}, {"chunk_id": "2-0", "text": "ለ\nመ ሰ።"}]
    assert (tmp_path / "chunks.jsonl.sha256").read_text(
        encoding="utf-8"
    ) == f"{sha}  chunks.jsonl\n"


def _imported(tmp_path, chunks, **changes):
    meta = {
        "model": MODEL,
        "model_revision": "abc",
        "max_seq_length": 510,
        "normalization": NORMALIZATION,
        "chunks_sha256": export_sha256(chunks),
    } | changes
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.save(tmp_path / "embeddings.npy", np.ones((changes.get("rows", len(chunks)), 4), np.float32))
    return tmp_path


def test_import_accepts_matching_files(tmp_path, chunks):
    meta, vectors = read_imported(_imported(tmp_path, chunks), chunks, MODEL)
    assert vectors.shape == (2, 4) and meta["model_revision"] == "abc"


def test_import_refuses_other_chunks(tmp_path, chunks):
    with pytest.raises(SystemExit, match="SHA-256"):
        read_imported(_imported(tmp_path, chunks, chunks_sha256="0" * 64), chunks, MODEL)
    with pytest.raises(SystemExit, match="SHA-256"):
        read_imported(_imported(tmp_path, chunks), chunks[:1], MODEL)


def test_import_refuses_other_model_or_normalization_or_rows(tmp_path, chunks):
    with pytest.raises(SystemExit, match="not rasyosef"):
        read_imported(_imported(tmp_path, chunks, model="other/model"), chunks, MODEL)
    with pytest.raises(SystemExit, match="normalization"):
        read_imported(_imported(tmp_path, chunks, normalization="folded"), chunks, MODEL)
    with pytest.raises(SystemExit, match="rows"):
        read_imported(_imported(tmp_path, chunks, rows=3), chunks, MODEL)


def test_update_stats_keeps_other_sections(tmp_path):
    js, md = tmp_path / "s.json", tmp_path / "s.md"
    update_stats("dump", {"date": "20261201", "size": 9422620}, js, md)
    update_stats("chunks", {"chunks": 19108, "avg_words_per_chunk": 99.3}, js, md)
    stats = load_stats(js)
    assert stats["dump"]["date"] == "20261201" and stats["chunks"]["chunks"] == 19108
    text = md.read_text(encoding="utf-8")
    assert "| size | 9,422,620 |" in text and "| avg_words_per_chunk | 99.3 |" in text
    assert "CC BY-SA 4.0" in text
