"""Read and write documents, chunks and embeddings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence

import numpy as np
import psycopg

from fidel.ingest.chunk import Chunk


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def upsert_documents(conn: psycopg.Connection, articles: Iterable[dict], dump_date: str) -> int:
    rows = [
        (a["page_id"], a["title"], a["url"], a["revision_id"], a["timestamp"] or None, dump_date)
        for a in articles
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO documents (page_id, title, url, revision_id, revision_timestamp, dump_date)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (page_id) DO UPDATE SET
                title = EXCLUDED.title, url = EXCLUDED.url, revision_id = EXCLUDED.revision_id,
                revision_timestamp = EXCLUDED.revision_timestamp, dump_date = EXCLUDED.dump_date,
                updated_at = now()
            """,
            rows,
        )
    return len(rows)


def upsert_chunks(conn: psycopg.Connection, chunks: Sequence[Chunk]) -> int:
    """Insert or update chunks. A chunk whose text changed loses its embedding."""
    rows = [
        (c.chunk_id, c.page_id, c.index, c.text, c.n_words, text_sha256(c.text)) for c in chunks
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (chunk_id, page_id, chunk_index, text, n_words, text_sha256)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
                text = EXCLUDED.text, n_words = EXCLUDED.n_words,
                text_sha256 = EXCLUDED.text_sha256,
                embedding = CASE WHEN chunks.text_sha256 = EXCLUDED.text_sha256
                                 THEN chunks.embedding END,
                embedding_model_id = CASE WHEN chunks.text_sha256 = EXCLUDED.text_sha256
                                          THEN chunks.embedding_model_id END
            """,
            rows,
        )
    return len(rows)


def delete_stale(
    conn: psycopg.Connection, chunks: Sequence[Chunk], all_documents: bool
) -> tuple[int, int]:
    """Remove chunks of the given pages that the new chunking no longer produces; with
    all_documents, also remove documents not in this corpus. Returns (documents, chunks)."""
    page_ids = sorted({c.page_id for c in chunks})
    chunk_ids = [c.chunk_id for c in chunks]
    docs = 0
    with conn.cursor() as cur:
        if all_documents:
            cur.execute("DELETE FROM documents WHERE NOT (page_id = ANY(%s))", (page_ids,))
            docs = cur.rowcount
        cur.execute(
            "DELETE FROM chunks WHERE page_id = ANY(%s) AND NOT (chunk_id = ANY(%s))",
            (page_ids, chunk_ids),
        )
        return docs, cur.rowcount


def model_id(
    conn: psycopg.Connection,
    model: str,
    revision: str,
    dim: int,
    max_seq_length: int,
    normalization: str,
    settings: dict | None = None,
) -> int:
    """The embedding_models row for these settings, created if missing. ``settings`` is only
    stored when the row is created; use :func:`merge_model_settings` to update it."""
    row = conn.execute(
        """
        INSERT INTO embedding_models (model, revision, dim, max_seq_length, normalization, settings)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (model, revision, dim, max_seq_length, normalization)
            DO UPDATE SET settings = embedding_models.settings
        RETURNING id
        """,
        (model, revision, dim, max_seq_length, normalization, json.dumps(settings or {})),
    ).fetchone()
    return int(row[0])


IMPORT_PROVENANCE = ("source", "device", "chunks_sha256")


def merge_settings(old: dict, new: dict, keys: Sequence[str] = IMPORT_PROVENANCE) -> dict:
    """old with the given keys taken from new (where new has them). Other keys are kept, so a
    row's settings say where its embeddings came from last, without losing anything else."""
    return {**old, **{k: new[k] for k in keys if k in new}}


def merge_model_settings(conn: psycopg.Connection, embedding_model_id: int, new: dict) -> dict:
    """Merge provenance keys from new into an embedding_models row's settings; return them."""
    (old,) = conn.execute(
        "SELECT settings FROM embedding_models WHERE id = %s", (embedding_model_id,)
    ).fetchone()
    merged = merge_settings(old or {}, new)
    if merged != old:
        conn.execute(
            "UPDATE embedding_models SET settings = %s WHERE id = %s",
            (json.dumps(merged), embedding_model_id),
        )
    return merged


def chunks_to_embed(
    conn: psycopg.Connection, chunk_ids: Sequence[str], embedding_model_id: int
) -> list[tuple[str, str]]:
    """(chunk_id, text) of the given chunks not yet embedded with this model, in id order."""
    return conn.execute(
        """
        SELECT chunk_id, text FROM chunks
        WHERE chunk_id = ANY(%s) AND embedding_model_id IS DISTINCT FROM %s
        ORDER BY page_id, chunk_index
        """,
        (list(chunk_ids), embedding_model_id),
    ).fetchall()


def set_embeddings(
    conn: psycopg.Connection,
    chunk_ids: Sequence[str],
    vectors: np.ndarray,
    embedding_model_id: int,
) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE chunks SET embedding = %s, embedding_model_id = %s WHERE chunk_id = %s",
            [
                (np.asarray(v, dtype=np.float32), embedding_model_id, cid)
                for cid, v in zip(chunk_ids, vectors, strict=True)
            ],
        )


def all_chunks(conn: psycopg.Connection) -> list[tuple[str, str]]:
    """(chunk_id, text) of every chunk, in a fixed order."""
    return conn.execute(
        "SELECT chunk_id, text FROM chunks ORDER BY page_id, chunk_index"
    ).fetchall()


def counts(conn: psycopg.Connection, embedding_model_id: int | None = None) -> dict[str, int]:
    docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
    chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    embedded = conn.execute(
        "SELECT count(*) FROM chunks WHERE embedding_model_id = %s", (embedding_model_id,)
    ).fetchone()[0]
    return {"documents": docs, "chunks": chunks, "embedded": embedded}
