"""Dense retrieval helpers: encode, truncate (Matryoshka) and cosine top-k search."""

from __future__ import annotations

import numpy as np


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Unit-length rows (float32). All-zero rows stay zero."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).tiny)


def truncate(vectors: np.ndarray, dim: int | None) -> np.ndarray:
    """Keep the first ``dim`` values of each vector and re-normalize (Matryoshka truncation).

    Models trained with Matryoshka loss (the Amharic base model: 768 and 256) keep most of their
    quality in the leading dimensions, so this needs no re-encoding.
    """
    if dim is None or dim == vectors.shape[1]:
        return normalize_rows(vectors)
    if not 0 < dim < vectors.shape[1]:
        raise ValueError(f"cannot truncate {vectors.shape[1]}-dim vectors to {dim}")
    return normalize_rows(vectors[:, :dim])


def encode(model, texts: list[str], batch_size: int = 32, prefix: str = "") -> np.ndarray:
    """Unit-length float32 embeddings from a sentence-transformers model."""
    return normalize_rows(
        model.encode(
            [prefix + text for text in texts] if prefix else texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )


def encode_texts(model, texts: list[str], dim: int | None = None, batch_size: int = 32):
    """Embeddings the way the Wikipedia search makes them: NFC + whitespace cleanup only
    (fidel.ingest.chunk.clean), no prefix, cut to ``dim``. Used for queries at search time
    and by the evaluation gate, so both go through the same code."""
    from fidel.ingest.chunk import clean

    return truncate(encode(model, [clean(t) for t in texts], batch_size), dim)


def search(
    queries: np.ndarray, passages: np.ndarray, k: int, chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k passage indices and cosine scores per query (inputs must be unit length)."""
    import torch

    passages_t = torch.from_numpy(np.ascontiguousarray(passages))
    k = min(k, passages.shape[0])
    indices, scores = [], []
    for start in range(0, len(queries), chunk):
        sims = torch.from_numpy(np.ascontiguousarray(queries[start : start + chunk])) @ passages_t.T
        top = torch.topk(sims, k=k, dim=1)
        indices.append(top.indices.numpy())
        scores.append(top.values.numpy())
    return np.concatenate(indices), np.concatenate(scores)


def resolve_revision(model: str) -> str:
    """The commit hash of a Hugging Face model: from the Hub, else from the local cache."""
    try:
        from huggingface_hub import HfApi

        sha = HfApi().model_info(model).sha
        if sha:
            return sha
    except Exception:
        pass
    from huggingface_hub import snapshot_download

    return snapshot_download(model, local_files_only=True).replace("\\", "/").rsplit("/", 1)[-1]


def load_model(model: str, revision: str, max_seq_length: int | None = None, device: str = "cpu"):
    """A sentence-transformers model pinned to one revision."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model, revision=revision, device=device)
    if max_seq_length:
        st.max_seq_length = max_seq_length
    return st
