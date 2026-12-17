# API latency and memory

Written by `scripts/measure_api.py` on 2026-12-17 (commit a92a048-dirty). Do not edit by hand.

- API: `python -m fidel.api` (local process, this repo's venv) on Windows 11, 4 cores / 8 threads, 16 GiB RAM.
- Questions: 20 from the dev split (seed 20261218).
- /ask settings: top 5 hybrid passages, LLM `gemini-3.5-flash-lite`.
- Latency is the client's wall clock per request (median / p95 / max). The per-IP rate limits were off for the run; first-time /ask requests were spaced 5.0 s apart so the LLM client's own pacing adds no wait. LLM reply cache: new, empty directory.

| endpoint | path | n | median ms | p95 ms | max ms | server median ms |
| --- | --- | --- | --- | --- | --- | --- |
| GET /search | hybrid, k = 10 | 20 | 125.3 | 601.1 | 643.1 | 121.8 |
| POST /ask | first time (retrieval + LLM) | 20 | 3977.1 | 10792.7 | 12098.3 | 3957.1 |
| POST /ask | repeated (question cache) | 20 | 16.8 | 30.2 | 30.9 | 0.1 |
| POST /ask | after restart (retrieval + LLM disk cache) | 20 | 71.3 | 97.9 | 115.5 | 67.2 |

Per /ask run (server-side stages, median ms):

| run | retrieve | generate | replies | LLM disk-cache hits |
| --- | --- | --- | --- | --- |
| first time (retrieval + LLM) | 113.5 | 3799.8 | answer 20 | 0 |
| repeated (question cache) | 0.0 | 0.0 | answer 20 | 0 |
| after restart (retrieval + LLM disk cache) | 65.3 | 1.9 | answer 20 | 20 |

## Memory (resident set size of the server's process tree, psutil)

| when | memory | share |
| --- | --- | --- |
| idle after startup | 1.00 GiB RSS (2 processes) | 6.4% of RAM |
| after /search and /ask | 1.01 GiB RSS (2 processes) | 6.4% of RAM |
| after restart and /ask | 1.01 GiB RSS (2 processes) | 6.4% of RAM |

Start to healthy (model, BM25 index and database check): 24 s.
Restart to healthy: 52 s.

The first /ask pass calls the LLM for questions it has not seen, so its latency depends on the free-tier API; a repeated question is served from memory, and after a restart the LLM disk cache answers without an API call.
