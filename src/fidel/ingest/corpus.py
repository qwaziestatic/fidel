"""The chunked corpus: load articles, chunk them, export chunks for a GPU, check embeddings.

The export (data/wiki/chunks.jsonl) has one {"chunk_id", "text"} object per line, in a fixed
order, and its SHA-256 identifies the exact chunk set. Embeddings made from it elsewhere
(notebooks/encode_wiki.ipynb) carry that SHA-256 in their meta.json, and are only imported
if it matches the chunks this code produces now from data/wiki/articles.jsonl.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from fidel.ingest.chunk import MAX_TOKENS, MAX_WORDS, MIN_WORDS, Chunk, TokenCounter, chunk_article
from fidel.settings import ROOT

WIKI_DIR = ROOT / "data" / "wiki"
ARTICLES = WIKI_DIR / "articles.jsonl"
DUMP_JSON = WIKI_DIR / "dump.json"
CHUNKS_EXPORT = WIKI_DIR / "chunks.jsonl"
CHUNKS_META = WIKI_DIR / "chunks.meta.json"  # tokenizer + cap the export was made with
BM25_DIR = ROOT / "data" / "index" / "wiki-bm25"
NORMALIZATION = "nfc+whitespace"  # what the chunk text (and so the embedding) went through


def load_articles(path: Path = ARTICLES, limit: int | None = None) -> list[dict]:
    articles = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            articles.append(json.loads(line))
            if limit is not None and len(articles) >= limit:
                break
    return articles


def token_counter(model: str, revision: str) -> TokenCounter:
    """Token count with the model's own tokenizer at one revision, special tokens included
    (what the model actually reads)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer.model_max_length = 1 << 30  # we count long texts on purpose: no length warning

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    return count


def chunk_articles(
    articles: list[dict],
    count_tokens: TokenCounter | None = None,
    max_tokens: int = MAX_TOKENS,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> list[Chunk]:
    chunks = []
    for a in articles:
        chunks += chunk_article(
            a["page_id"], a["title"], a["url"], a["text"], min_words, max_words,
            count_tokens, max_tokens,
        )  # fmt: skip
    return chunks


def export_lines(chunks: list[Chunk]) -> Iterator[str]:
    for c in chunks:
        yield json.dumps({"chunk_id": c.chunk_id, "text": c.text}, ensure_ascii=False) + "\n"


def export_sha256(chunks: list[Chunk]) -> str:
    digest = hashlib.sha256()
    for line in export_lines(chunks):
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def write_export(chunks: list[Chunk], path: Path = CHUNKS_EXPORT) -> str:
    """Write chunks.jsonl and chunks.jsonl.sha256 (sha256sum format); return the SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(export_lines(chunks))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == export_sha256(chunks)
    Path(f"{path}.sha256").write_text(f"{sha}  {path.name}\n", encoding="utf-8", newline="\n")
    return sha


def read_imported(directory: Path, chunks: list[Chunk], model: str) -> tuple[dict, np.ndarray]:
    """meta.json + embeddings.npy from the encoding notebook, checked against our chunks.

    Refuses files made for another chunk set (SHA-256) or another model, or whose row count
    doesn't match.
    """
    meta_path, emb_path = directory / "meta.json", directory / "embeddings.npy"
    for path in (meta_path, emb_path):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = export_sha256(chunks)
    if meta.get("chunks_sha256") != expected:
        raise SystemExit(
            f"embeddings were made from chunks with SHA-256 {meta.get('chunks_sha256')}, "
            f"but the current chunks have {expected}: re-export and re-encode"
        )
    if meta.get("model") != model:
        raise SystemExit(f"embeddings are from {meta.get('model')}, not {model}")
    for key in ("model_revision", "max_seq_length", "normalization"):
        if key not in meta:
            raise SystemExit(f"meta.json has no {key}")
    if meta["normalization"] != NORMALIZATION:
        raise SystemExit(f"embeddings used text normalization {meta['normalization']!r}")
    vectors = np.load(emb_path, mmap_mode="r")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise SystemExit(f"embeddings.npy has shape {vectors.shape}, expected {len(chunks)} rows")
    return meta, np.asarray(vectors, dtype=np.float32)
