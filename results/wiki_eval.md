# Retrieval on Amharic Wikipedia: Fidel's own evaluation set

Written by `scripts/eval_wiki.py`. Do not edit by hand.

- Split: **test**, 1 accepted question(s) (all splits: {'test': 1})
- Questions: `data/evalset/reviewed.jsonl` (sha256 `51bc9d71876f…`); dev/test split seed 20261214
- Corpus: amwiki-20261201-pages-articles.xml.bz2, 19,906 chunks; dense model `rasyosef/roberta-amharic-text-embedding-base` @ `80a9e25`
- Hybrid: top 100 per retriever; weighted = min-max scores, weights [0.5, 0.5]; RRF k = 60
- Commit `66f1088-dirty`, 2026-12-14

## Results

Chunk level: a hit is any chunk marked relevant. Article level: any chunk of an article
that holds a relevant chunk.

| mode | chunk MRR@10 | chunk Hit@10 | article MRR@10 | article Hit@10 |
| --- | --- | --- | --- | --- |
| bm25 | 0.000 | 0.000 | 0.125 | 1.000 |
| bm25:no-fold | 0.000 | 0.000 | 0.125 | 1.000 |
| dense | 0.167 | 1.000 | 0.200 | 1.000 |
| hybrid:weighted | 0.111 | 1.000 | 0.250 | 1.000 |
| hybrid:rrf | 0.125 | 1.000 | 0.250 | 1.000 |

Hit@10: share of questions with at least one relevant chunk (or article) in the top 10.
The benchmark in results/bench.md reports Recall@10 instead; there each question has
exactly one relevant passage, so the two are the same.

## Compared with hybrid:weighted

Too few questions to compare (need at least 2).

## By origin

Chunk MRR@10 per group. Small groups say little on their own.

| group | n | too easy | bm25 | bm25:no-fold | dense | hybrid:weighted | hybrid:rrf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| step 4 check | 1 | 0 | 0.000 | 0.000 | 0.167 | 0.111 | 0.125 |

## By topic

Chunk MRR@10 per group. Small groups say little on their own.

| group | n | too easy | bm25 | bm25:no-fold | dense | hybrid:weighted | hybrid:rrf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| other | 1 | 0 | 0.000 | 0.000 | 0.167 | 0.111 | 0.125 |

## By word overlap with the gold chunk, next to the reviewer's "too easy" flag

Chunk MRR@10 per group. Small groups say little on their own.

| group | n | too easy | bm25 | bm25:no-fold | dense | hybrid:weighted | hybrid:rrf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.75-1.00 | 1 | 0 | 0.000 | 0.000 | 0.167 | 0.111 | 0.125 |
