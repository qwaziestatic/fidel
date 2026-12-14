-- Documents (Wikipedia articles), their chunks, and the embeddings of the chunks.
-- The vector size placeholder is filled in by `uv run poe migrate` from EMBED_DIM (default 768).

CREATE EXTENSION IF NOT EXISTS vector;

-- Which model and settings produced an embedding. A chunk counts as embedded only for the
-- row its embedding_model_id points to.
CREATE TABLE embedding_models (
    id              serial PRIMARY KEY,
    model           text        NOT NULL,  -- Hugging Face id
    revision        text        NOT NULL,  -- model commit hash
    dim             integer     NOT NULL,  -- after optional Matryoshka truncation
    max_seq_length  integer     NOT NULL,
    normalization   text        NOT NULL,  -- text cleanup applied before embedding
    settings        jsonb       NOT NULL DEFAULT '{}'::jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (model, revision, dim, max_seq_length, normalization)
);

CREATE TABLE documents (
    page_id             integer PRIMARY KEY,
    title               text        NOT NULL,
    url                 text        NOT NULL,  -- source article (CC BY-SA 4.0)
    revision_id         bigint      NOT NULL,
    revision_timestamp  timestamptz,
    dump_date           date        NOT NULL,  -- amwiki-YYYYMMDD the text comes from
    updated_at          timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    chunk_id            text PRIMARY KEY,  -- "<page id>-<chunk index>"
    page_id             integer NOT NULL REFERENCES documents (page_id) ON DELETE CASCADE,
    chunk_index         integer NOT NULL,
    text                text    NOT NULL,  -- title + passage, NFC + whitespace cleanup only
    n_words             integer NOT NULL,
    text_sha256         text    NOT NULL,
    embedding           vector({{EMBED_DIM}}),
    embedding_model_id  integer REFERENCES embedding_models (id),
    UNIQUE (page_id, chunk_index),
    CHECK ((embedding IS NULL) = (embedding_model_id IS NULL))
);

-- Approximate nearest neighbours by cosine distance (embedding <=> query).
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_embedding_model ON chunks (embedding_model_id);
