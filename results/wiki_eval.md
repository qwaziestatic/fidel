# Retrieval on Amharic Wikipedia: Fidel's own evaluation set

Written by `scripts/eval_wiki.py`. Do not edit by hand.

- Split: **test**, 113 accepted question(s) (all splits: {'dev': 38, 'test': 113})
- Questions: `data/evalset/reviewed.jsonl` (sha256 `fc22f89d48da…`); dev/test split seed 20261214
- Corpus: amwiki-20261201-pages-articles.xml.bz2, 19,906 chunks; dense model `rasyosef/roberta-amharic-text-embedding-base` @ `80a9e25`
- Hybrid: top 100 per retriever; weighted = min-max scores, weights [0.5, 0.5]; RRF k = 60
- Commit `f2e15c0-dirty`, 2026-12-15

## About these questions

All 151 questions (150 LLM drafts and 1 kept from the Step 4 search check) were accepted by Dagim Tsegaye Israel (project maintainer, native Amharic speaker) using the review tool. The set has not been independently audited, so some wrong answers, questions close to the passage's wording, or unmarked relevant chunks may remain. This page scores the 113 in the test split.

The drafts were written from the passage, so the questions mostly use the article's own spelling. bm25 against bm25:no-fold (homophone folding on and off) therefore says little about real user queries, which spell the same word in different ways. Folding stays on, its current setting.

## Results

Chunk level: a hit is any chunk marked relevant. Article level: any chunk of an article
that holds a relevant chunk.

| mode | chunk MRR@10 | chunk Hit@10 | article MRR@10 | article Hit@10 |
| --- | --- | --- | --- | --- |
| bm25 | 0.764 | 0.894 | 0.810 | 0.929 |
| bm25:no-fold | 0.775 | 0.894 | 0.815 | 0.929 |
| dense | 0.496 | 0.619 | 0.550 | 0.646 |
| hybrid:weighted | 0.768 | 0.912 | 0.820 | 0.947 |
| hybrid:rrf | 0.686 | 0.894 | 0.741 | 0.929 |

Hit@10: share of questions with at least one relevant chunk (or article) in the top 10.
The benchmark in results/bench.md reports Recall@10 instead; there each question has
exactly one relevant passage, so the two are the same.

## Compared with hybrid:weighted

Difference = mode minus hybrid weighted, on the same questions; 95% bootstrap interval
(10,000 resamples, seed 0) and paired t-test p-value. No correction for multiple
comparisons. An interval that includes 0 and is wider than 0.1 is called too wide
to conclude anything.

| mode | metric | difference | 95% interval | p | reading |
| --- | --- | --- | --- | --- | --- |
| bm25 | chunk_mrr@10 | -0.004 | [-0.055, +0.048] | 0.882 | too wide to conclude anything: the interval includes 0 and spans 0.104; a real difference of that size could be hiding in it |
| bm25 | chunk_hit@10 | -0.018 | [-0.071, +0.035] | 0.529 | too wide to conclude anything: the interval includes 0 and spans 0.106; a real difference of that size could be hiding in it |
| bm25 | article_mrr@10 | -0.010 | [-0.064, +0.043] | 0.710 | too wide to conclude anything: the interval includes 0 and spans 0.107; a real difference of that size could be hiding in it |
| bm25 | article_hit@10 | -0.018 | [-0.071, +0.027] | 0.482 | no difference shown; a difference beyond 0.071 either way is unlikely |
| bm25:no-fold | chunk_mrr@10 | +0.007 | [-0.047, +0.060] | 0.812 | too wide to conclude anything: the interval includes 0 and spans 0.107; a real difference of that size could be hiding in it |
| bm25:no-fold | chunk_hit@10 | -0.018 | [-0.071, +0.035] | 0.529 | too wide to conclude anything: the interval includes 0 and spans 0.106; a real difference of that size could be hiding in it |
| bm25:no-fold | article_mrr@10 | -0.005 | [-0.060, +0.049] | 0.862 | too wide to conclude anything: the interval includes 0 and spans 0.110; a real difference of that size could be hiding in it |
| bm25:no-fold | article_hit@10 | -0.018 | [-0.071, +0.027] | 0.482 | no difference shown; a difference beyond 0.071 either way is unlikely |
| dense | chunk_mrr@10 | -0.273 | [-0.346, -0.204] | 0.000 | worse than hybrid:weighted: the 95% interval lies below 0 |
| dense | chunk_hit@10 | -0.292 | [-0.381, -0.212] | 0.000 | worse than hybrid:weighted: the 95% interval lies below 0 |
| dense | article_mrr@10 | -0.269 | [-0.342, -0.202] | 0.000 | worse than hybrid:weighted: the 95% interval lies below 0 |
| dense | article_hit@10 | -0.301 | [-0.389, -0.221] | 0.000 | worse than hybrid:weighted: the 95% interval lies below 0 |
| hybrid:rrf | chunk_mrr@10 | -0.083 | [-0.123, -0.045] | 0.000 | worse than hybrid:weighted: the 95% interval lies below 0 |
| hybrid:rrf | chunk_hit@10 | -0.018 | [-0.053, +0.018] | 0.319 | no difference shown; a difference beyond 0.053 either way is unlikely |
| hybrid:rrf | article_mrr@10 | -0.079 | [-0.119, -0.042] | 0.000 | worse than hybrid:weighted: the 95% interval lies below 0 |
| hybrid:rrf | article_hit@10 | -0.018 | [-0.053, +0.018] | 0.319 | no difference shown; a difference beyond 0.053 either way is unlikely |

## By origin

Chunk MRR@10 per group. Small groups say little on their own.

| group | n | too easy | bm25 | bm25:no-fold | dense | hybrid:weighted | hybrid:rrf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| step 4 check | 1 | 0 | 0.000 | 0.000 | 0.167 | 0.111 | 0.125 |
| unedited draft | 112 | 0 | 0.771 | 0.782 | 0.499 | 0.774 | 0.691 |

## By topic

Chunk MRR@10 per group. Small groups say little on their own.

| group | n | too easy | bm25 | bm25:no-fold | dense | hybrid:weighted | hybrid:rrf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| culture | 14 | 0 | 0.620 | 0.627 | 0.452 | 0.762 | 0.695 |
| geography | 13 | 0 | 0.620 | 0.620 | 0.343 | 0.676 | 0.631 |
| history | 14 | 0 | 0.929 | 0.929 | 0.571 | 0.833 | 0.627 |
| other | 17 | 0 | 0.626 | 0.626 | 0.135 | 0.520 | 0.383 |
| people | 12 | 0 | 0.833 | 0.875 | 0.540 | 0.799 | 0.743 |
| religion | 14 | 0 | 0.768 | 0.774 | 0.607 | 0.857 | 0.812 |
| science | 16 | 0 | 0.875 | 0.906 | 0.719 | 0.860 | 0.811 |
| sport | 13 | 0 | 0.865 | 0.865 | 0.651 | 0.885 | 0.846 |

## By word overlap with the gold chunk, next to the reviewer's "too easy" flag

Chunk MRR@10 per group. Small groups say little on their own.

| group | n | too easy | bm25 | bm25:no-fold | dense | hybrid:weighted | hybrid:rrf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00-0.25 | 4 | 0 | 0.375 | 0.375 | 0.250 | 0.500 | 0.500 |
| 0.25-0.50 | 18 | 0 | 0.607 | 0.616 | 0.491 | 0.685 | 0.613 |
| 0.50-0.75 | 59 | 0 | 0.837 | 0.847 | 0.548 | 0.855 | 0.771 |
| 0.75-1.00 | 32 | 0 | 0.768 | 0.782 | 0.434 | 0.688 | 0.593 |
