# Fidel

Fidel is open-source search and question answering for Amharic. It combines keyword search (BM25)
with Amharic-specific dense embeddings, answers questions in Amharic with citations to Amharic
Wikipedia, and will be reachable through an API, a Telegram bot, a small web page and an MCP
server. Every quality number in this repo comes from an evaluation script you can re-run.

Status: early development. No retrieval code yet.

## Run setup and tests

You need [uv](https://docs.astral.sh/uv/) and, for the database, Docker.

```sh
uv run poe setup     # install dependencies and the pre-commit hook
uv run poe lint      # ruff lint + format check
uv run poe test      # pytest
uv run poe db-up     # start Postgres 16 + pgvector (waits until healthy)
uv run poe db-down   # stop it
```

Copy `.env.example` to `.env` and fill in your own values before running anything that needs
the database or an API key. The database listens on `localhost:5433` by default (set
`POSTGRES_PORT` to change it), so it doesn't clash with a locally installed Postgres.

## License

Code: Apache 2.0 (see [LICENSE](LICENSE)).
