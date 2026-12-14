"""Postgres + pgvector access."""

from __future__ import annotations

import psycopg

from fidel.settings import database_url


def connect(register_vector: bool = True, **kwargs) -> psycopg.Connection:
    """A connection to the configured database, with the pgvector type registered."""
    conn = psycopg.connect(database_url(), **kwargs)
    if register_vector:
        from pgvector.psycopg import register_vector as register

        register(conn)
    return conn


def vector_dim(conn: psycopg.Connection, table: str = "chunks", column: str = "embedding") -> int:
    """The declared dimension of a vector column (its type modifier)."""
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = %s::regclass AND attname = %s",
        (table, column),
    ).fetchone()
    if row is None:
        raise LookupError(f"{table}.{column} does not exist: run `uv run poe migrate`")
    return int(row[0])
