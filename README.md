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

## API and web page

```sh
docker compose up -d --build      # database + API on http://127.0.0.1:8000
uv run python -m fidel.api         # or the API alone, outside Docker
```

- `/` is a small web page: an Amharic question box, the answer with clickable citations, the
  cited sources first and the other searched passages under them.
- `GET /health` checks the database, the BM25 index and the embedding model. It never calls
  the LLM.
- `GET /search?q=&k=&mode=` returns ranked chunks with their source URLs.
- `POST /ask {"question": "..."}` returns:
  - the answer and its kind (answer / refusal / refusal + answer);
  - the valid citations;
  - `foreign_chars`;
  - all 5 passages searched.
- OpenAPI docs are at `/docs`.

**When the LLM can't answer.** If the LLM is out of quota, slower than `LLM_TIMEOUT_S` (20 s)
or fails, `/ask` still returns the passages with an Amharic notice (`status: "unavailable"`).
Errors are always JSON, never a bare 500.

**Limits.**
- `/ask` is rate-limited per client IP (`ASK_RATE_PER_MINUTE`, `ASK_RATE_PER_HOUR`).
- Questions are limited to 300 characters.
- A repeated question (same text after NFC and whitespace cleanup) is answered from memory,
  with no search and no LLM call.
- `X-Forwarded-For` is read only when the request comes from an address in
  `TRUSTED_PROXIES` (for Caddy in front, later).

**Logs.** One JSON object per line, with the request id, latency per stage and token counts.
Questions, client addresses and keys are never logged.

**Docker image.**
- It installs CPU-only PyTorch: `uv.lock` resolves torch from the PyTorch CPU index, and the
  build fails if a CUDA build of torch is installed.
- It runs as a non-root user.
- The model weights are downloaded **at build time**, at the revision the database's
  embeddings were made with (`EMBED_REVISION` build argument). The container runs with
  `HF_HUB_OFFLINE=1`, so a revision mismatch fails at startup instead of silently loading other
  weights.
  - The weights come from Hugging Face, or from a local Hugging Face cache of the model when
    `HF_MODEL_DIR` points to one: a 425 MB download is slow on some connections. Either way
    the build checks the weights' SHA-256 against the Hub's record for that revision and
    loads the model offline before the image is finished.
  - Trade-off: the image is about 0.4 GB larger and a model change means a rebuild.
  - In return, a start needs no network or Hugging Face download, a restart is as fast as
    loading from disk, and the image built in CI is exactly what runs on the VM.
- `data/` is git-ignored and not in the image. Compose mounts `data/index` read-only and
  `data/llm_cache` read-write: LLM replies and the daily request counts are shared with the
  scripts. On a Linux host the API runs as uid 10001, so that user must be able to write
  `data/llm_cache`.

**Image build in CI.** `.github/workflows/docker.yml` builds the API image when `Dockerfile`,
`.dockerignore`, `pyproject.toml`, `uv.lock` or `docker/` change on `main`, or on demand
(Actions → "Docker image" → Run workflow). It downloads the model from the Hub with the SHA-256
check, runs `docker/check_image.py` in the container with no network and no database
(non-root user, CPU-only torch, offline model load and encode, the API imports), and writes the
image size and torch version to the run summary. It does not push the image anywhere yet.

**Latency and memory.** `uv run python scripts/measure_api.py` starts the API as a local process
(`python -m fidel.api`, Postgres must be up), sends `/search` and `/ask` for 20 dev questions,
restarts the process for a disk-cache pass, and records the memory of the process tree. LLM
replies go to a new, empty cache directory (`LLM_CACHE_DIR`), so the first `/ask` pass calls
the LLM about 20 times; the daily count stays in `data/llm_cache/usage.json`. Results are in
`results/api_latency.md`. `--target docker` measures a running `docker compose up` instead,
with `docker stats` for memory.

## Telegram bot

```sh
uv run python -m fidel.bot --check   # names any missing setting; checks the API and database
uv run poe bot                       # long polling (the API must be running: uv run poe api)
```

The bot is a separate process that asks the API over HTTP (`POST /ask`). It never imports the
retrieval code. It needs `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ADMIN_ID`, `BOT_API_KEY` and
`FEEDBACK_SALT` in `.env` (see `.env.example`), and `uv run poe migrate` for its two tables.

- Any text message in a private chat is a question. The bot shows "typing…" while it waits,
  then replies with the answer and numbered source links matching the `[n]` citations. Replies
  are Telegram HTML with all text escaped, split at 4096 characters without breaking a tag.
- When `/ask` returns `unavailable`, the bot shows the Amharic notice and the searched
  passages.
- 👍/👎 buttons sit under each answer: one vote per user and answer, and pressing again changes
  it.
- `/stats` works for `TELEGRAM_ADMIN_ID` only. It shows today's LLM requests used and left,
  read from `data/llm_cache/usage.json`, plus question and vote counts. "Today" is the LLM
  quota day, midnight to midnight Pacific time.

**Limits.**
- The bot sends `BOT_API_KEY` in the `X-Bot-Api-Key` header. The API compares it in constant
  time and skips its per-IP limit for the bot; a wrong key gets 401.
- The bot limits each Telegram user to 5 questions a minute and 60 an hour
  (`BOT_RATE_PER_MINUTE`, `BOT_RATE_PER_HOUR`) and answers with a polite Amharic notice.

**Privacy.** `bot_questions` and `feedback` never hold a Telegram user id, username or phone
number. Users are stored as HMAC-SHA256(user id, `FEEDBACK_SALT`), and `/start` says so in one
Amharic line.

**Logs.** JSON lines, with no question text. The httpx, httpcore and telegram loggers are set
to WARNING. Every line, including full tracebacks, goes through a redactor that removes the bot
token (python-telegram-bot puts it in every API URL), `BOT_API_KEY` and `FEEDBACK_SALT`.
`tests/test_bot_logs.py` proves it with a rejected token, a network error and a failing
handler.

**Docker.** `docker/bot.Dockerfile` installs only the `bot` dependency group: no torch, no
model. `docker compose up` starts it after the API is healthy. CI builds it and runs
`docker/check_bot_image.py` offline. Webhook mode for production is set with
`TELEGRAM_WEBHOOK_URL` (Step 12).

## MCP server

```sh
uv run python -m fidel.mcp                     # stdio, for Claude Desktop (the API must be running)
uv run poe mcp-smoke --transport stdio         # list the tools and call each once
uv run poe mcp-smoke --transport http          # the same over /mcp, with MCP_API_KEY from .env
```

Two read-only tools for AI assistants:
- `search_amharic(query, k, mode)` returns numbered Amharic Wikipedia passages with URLs and
  costs no LLM call.
- `ask_amharic(question)` returns Fidel's cited answer and uses one request from the daily
  LLM budget.

The tools are written once (`src/fidel/mcp/tools.py`) and served two ways:
- **stdio** is a thin HTTP client of the API: no torch, starts in about 1.3 s.
- **Streamable HTTP** at `/mcp` inside the API needs `Authorization: Bearer <MCP_API_KEY>`. It
  is mounted only when the key is set. It accepts only the hosts in `MCP_ALLOWED_HOSTS` and is
  limited per key.

`/ask` and `ask_amharic` share one code path (`src/fidel/api/engine.py`): the cache, the LLM
timeout fallback and the logs. Setup, including the Claude Desktop config, is in
[docs/mcp.md](docs/mcp.md). Output from the running API is in `results/mcp_smoke_*.md`.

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
