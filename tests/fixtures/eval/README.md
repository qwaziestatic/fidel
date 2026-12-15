# Evaluation-gate fixture

A small, fixed set of queries and passages for `scripts/eval_gate.py`, the quality gate that
runs on every pull request. Built by `scripts/build_eval_fixture.py`; do not edit by hand.
Licenses and credits are in [ATTRIBUTION.md](ATTRIBUTION.md).

## Contents

| file | what |
| --- | --- |
| `bench_queries.jsonl` | 300 benchmark test queries, each with its one relevant passage id |
| `bench_passages.jsonl.gz` | their passages plus 1,000 other benchmark test passages as distractors |
| `bench_passages.f16.npy` | the passages' embeddings (float16, 768 dimensions) |
| `wiki_queries.jsonl` | 30 accepted questions from the Wikipedia test split, with their relevant chunks |
| `wiki_passages.jsonl.gz` | those chunks plus 1,000 random Wikipedia chunks as distractors |
| `wiki_passages.f16.npy` | the chunks' embeddings (float16, 768 dimensions) |
| `tokens.json` | today's BM25 tokens of every query and of 20 seeded passages |
| `meta.json` | model and revision, seeds, sources, and the SHA-256 of every file above |

Queries and distractors are picked with a fixed seed (20261215), so a rebuild gives the same
bytes. Benchmark passages keep their source `link` and Wikipedia chunks their article `url`.

## Why distractors

With only the relevant passages, every system scores close to 1.0 and a real regression has
little room to show. The distractors bring the baseline MRR@10 of every system clearly below
1.0 (see `results/baseline.md` for the numbers).

## Why precomputed embeddings

Encoding the 2,330 fixture passages on a free CPU runner would take far longer than the
10-minute budget. Their embeddings come from the GPU runs already used for the benchmark and
the Wikipedia index, stored as float16 at the dimension the Searcher uses. Queries are encoded
live with the production code. To catch a change in how passages are embedded, the gate
re-encodes 20 seeded passages live and fails if any cosine with its stored embedding is
below 0.999.

## What the gate checks

1. **Scores.** BM25, dense and hybrid (weighted) run on CPU through the production code:
   - benchmark set: MRR@10 and Recall@10;
   - Wikipedia set: MRR@10 and Hit@10, as in `results/wiki_eval.md`.

   A metric fails when it drops below `results/baseline.json` by more than max(0.02, 2/n).
   That is 0.020 for the 300 benchmark queries and 0.067 for the 30 Wikipedia questions, so
   one or two questions moving in the small set do not fail the build.
2. **Passage embeddings:** the cosine check above.
3. **Tokenization.** Every query and 20 seeded passages are tokenized for BM25 with today's
   code, and must match `tokens.json`.
   - The scores alone miss most normalization bugs. The gate indexes the fixture with the
     same code it tokenizes queries with, so a consistent change still matches query words to
     passage words. Examples: folding switched off, or a fold map shifted by one letter.
   - In production, the BM25 index and the embeddings are built ahead of time, so such a
     change would make live queries disagree with the stored index.

## Limits

- The 30 Wikipedia questions come from `data/evalset/`. Like the rest of that set, they are
  LLM drafts accepted by the maintainer and have not been independently audited. That is fine
  for a regression gate, which compares runs with each other, not absolute quality. Don't read
  the fixture scores as Fidel's quality: that is `results/bench.md` and
  `results/wiki_eval.md`.
- Hit@10 for BM25 and hybrid on the Wikipedia set is already 1.0, so a drop has to come from
  a real loss. MRR@10 moves first.

## Rebuilding (on purpose only)

A deliberate change to normalization, the model or the fixture choice needs a new fixture and
a new baseline. Production would need re-indexing for the same change.

```sh
uv run python scripts/build_eval_fixture.py          # needs data/bench/, the database
uv run python scripts/eval_gate.py --update-baseline # rewrites results/baseline.json
```

If passage text processing for embeddings changes, the stored embeddings must be re-encoded
on a GPU too. Until then the cosine check fails.
