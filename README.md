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

## Cited answers

```sh
uv run python -m fidel.answer "ዓባይ ወንዝ የት ይጀምራል?"   # one answer, with its sources
uv run poe draft-unanswerable   # check the 15 questions with no answer in Wikipedia
uv run poe eval-answers         # answer + judge the test questions -> results/answers.md
uv run poe grade-agreement      # hand grades in results/answers_sample.md vs the judge
```

`fidel.answer` gives the model the top 5 hybrid-search passages and asks for an Amharic answer
from those passages only, with citations like [1][2], or the refusal "በምንጮቹ ውስጥ መልስ
አላገኘሁም". Citations to passages that were not given are removed. `LLM_MODEL` writes the
answers and `JUDGE_MODEL` grades them, so no model grades itself. Both run at temperature 0.
Answers that contain letters outside Ethiopic script are flagged, not changed.
`eval-answers` runs every answer prompt version (`PROMPTS` in `src/fidel/answer.py`) on the same
questions and compares them in `results/answers.md`. A new version becomes the default only if
it has no more false refusals and no fewer judge-correct answers.

Answer quality in `results/answers.md` is graded by the LLM judge only: no hand grades were
made, so the judge's grades have not been checked against a person. The 30-answer sample
`results/answers_sample.md` (blank grade column) and `uv run poe grade-agreement` are kept for
that check later.

The free tier allows 15 requests a minute and 500 a day per model. The client paces its
requests and caches every reply in `data/llm_cache/`. It counts requests per model and per day
(the quota resets at midnight Pacific time) and stops cleanly at the limit; a re-run the next
day resumes from the cache. `eval-answers` prints the requests it needs before sending any
(`--plan` prints only that).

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
