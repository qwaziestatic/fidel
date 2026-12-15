# Fidel

Fidel is open-source search and question answering for Amharic. It combines keyword search (BM25)
with Amharic-specific dense embeddings, answers questions in Amharic with citations to Amharic
Wikipedia, and will be reachable through an API, a Telegram bot, a small web page and an MCP
server. Every quality number in this repo comes from an evaluation script you can re-run.

Status: early development. Benchmark results are in [results/bench.md](results/bench.md); the
Wikipedia corpus is described in [results/wiki_corpus.md](results/wiki_corpus.md).

## Run setup and tests

You need [uv](https://docs.astral.sh/uv/) and, for the database, Docker.

```sh
uv run poe setup     # install dependencies and the pre-commit hook
uv run poe lint      # ruff lint + format check
uv run poe test      # pytest
uv run poe db-up     # start Postgres 16 + pgvector (waits until healthy)
uv run poe db-down   # stop it
uv run poe migrate   # create the tables (documents, chunks, embeddings) in the database
```

## Build the Wikipedia index

```sh
uv run python scripts/fetch_wiki.py                     # dated dump -> data/wiki/articles.jsonl
uv run python scripts/index_wiki.py --limit 500         # small end-to-end run, encodes on CPU
uv run python scripts/index_wiki.py --export-chunks     # all chunks -> data/wiki/chunks.jsonl
# encode chunks.jsonl on a free GPU with notebooks/encode_wiki.ipynb, then:
uv run python scripts/index_wiki.py --import-embeddings data/wiki/emb/<model>
```

`fetch_wiki.py` uses a dated dump (`amwiki-YYYYMMDD`), never "latest", and records its date and
checksums in `results/wiki_corpus.json`; `--date YYYYMMDD` rebuilds exactly that corpus.

Copy `.env.example` to `.env` and fill in your own values before running anything that needs
the database or an API key. The database listens on `localhost:5433` by default (set
`POSTGRES_PORT` to change it), so it doesn't clash with a locally installed Postgres.

## Evaluation set (Amharic Wikipedia questions)

```sh
uv run poe draft-questions   # sample 150 chunks, draft one question each with the LLM (cached)
uv run poe review            # review tool on http://127.0.0.1:8765
uv run poe eval-wiki         # score all search modes on the test split -> results/wiki_eval.md
```

Drafting needs `LLM_PROVIDER`, `LLM_MODEL` and `LLM_API_KEY` in `.env`. The set lives in
`data/evalset/` and is committed; its data card is `data/evalset/README.md`.

## Evaluation gate (CI)

Every pull request runs `uv run poe eval-gate`, which:

- scores BM25, dense and hybrid search on a small fixed fixture in `tests/fixtures/eval/`;
- fails if a metric drops below `results/baseline.json` by more than max(0.02, 2/n);
- fails if passages are no longer embedded or tokenized the way the fixture was made.

The gate uses the default base model, not the medium one. Passage embeddings are precomputed,
so a run stays well under the 10-minute budget on a CPU runner; the time is printed in the
job summary.

Rebuild the baseline only on purpose:

```sh
uv run python scripts/eval_gate.py --update-baseline
```

The fixture's README explains when the fixture itself needs rebuilding.

## License

Code: Apache 2.0 (see [LICENSE](LICENSE)).

Corpus: text from [Amharic Wikipedia](https://am.wikipedia.org/), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Every search result and answer
Fidel shows carries the URL of its source article, and text derived from Wikipedia stays under
CC BY-SA 4.0.

Benchmark data: [rasyosef/amharic-passage-retrieval-dataset](https://huggingface.co/datasets/rasyosef/amharic-passage-retrieval-dataset)
(CC BY 4.0).

The evaluation-gate fixture redistributes a small part of both; credits and licenses are in
[tests/fixtures/eval/ATTRIBUTION.md](tests/fixtures/eval/ATTRIBUTION.md).
