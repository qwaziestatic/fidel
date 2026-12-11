# Fidel

Search and question answering for Amharic.

## Goal

Amharic-first retrieval-augmented question answering: hybrid search (BM25 + Amharic-specific
dense embeddings), answers with citations, served through a FastAPI API, a Telegram bot, a small
web page and an MCP server.

## Evidence rule

Every quality claim is backed by an evaluation script in this repo that anyone can re-run.
Scripts write results to `results/*.json` and `results/*.md`. Nobody types numbers by hand.

## Everything is free

Open models from Hugging Face, CPU first, a free-tier LLM API for generation, no paid services.

## Models, data, corpus

- Default dense model: `rasyosef/roberta-amharic-text-embedding-base` (768-dim, cosine
  similarity, max 510 tokens, no query or passage prefixes).
- Small serving variant: `rasyosef/roberta-amharic-text-embedding-medium`.
- Multilingual baselines to beat: `intfloat/multilingual-e5-large-instruct` and
  `Snowflake/snowflake-arctic-embed-l-v2.0`.
- Benchmark: `rasyosef/amharic-passage-retrieval-dataset` (CC BY 4.0).
  Reference code: https://github.com/kidist-amde/amharic-ir-benchmarks (Apache 2.0).
- Corpus: Amharic Wikipedia (CC BY-SA 4.0). Every answer shown to a user links its source article.

## Layout

- `src/fidel/`: the package. `tests/`: pytest tests. `scripts/`: runnable scripts.
- `data/` is git-ignored (downloads, indexes, caches). `results/` is committed.
- Python 3.11+, managed with uv (`pyproject.toml`). Lint and format with ruff.

## Commands (Windows: poethepoet, not make)

This project is developed on Windows, so there is no Makefile. Tasks are poethepoet tasks in
`pyproject.toml`. Wherever a prompt or doc says `make <target>`, run `uv run poe <target>`:

| make        | poe                  | what it does                                  |
| ----------- | -------------------- | --------------------------------------------- |
| make setup  | `uv run poe setup`   | install dependencies, install pre-commit hook |
| make lint   | `uv run poe lint`    | ruff check + ruff format --check              |
| make format | `uv run poe format`  | ruff format + ruff check --fix                |
| make test   | `uv run poe test`    | pytest                                        |
| make db-up  | `uv run poe db-up`   | start Postgres + pgvector and wait until healthy |
| make db-down| `uv run poe db-down` | stop Postgres (data volume is kept)           |

New `make <x>` targets in later steps become new poe tasks with the same name.
`.gitattributes` forces LF line endings for `*.sh`, `*.py`, `Dockerfile` and `*.yml`.

## Working rules

- Small, reviewable changes. Tests for every module.
- Stop after each task and summarize what changed, what you ran, and anything you were unsure about.
- The user reviews and commits. Never commit, push or create branches.
- Never put secrets in code or logs. Settings live in `.env` (git-ignored); `.env.example`
  holds placeholders only.
