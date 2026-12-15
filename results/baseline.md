## Evaluation gate baseline

Fixture: bench 300 questions, wiki 30 questions; model `rasyosef/roberta-amharic-text-embedding-base` @ `80a9e25`. A metric fails when it drops by more than max(0.02, 2/n): bench 0.020, wiki 0.067.

| set | system | metric | baseline | current | change | allowed drop | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bench | bm25 | mrr@10 | 0.896 | 0.896 | +0.000 | 0.020 | ok |
| bench | bm25 | recall@10 | 0.943 | 0.943 | +0.000 | 0.020 | ok |
| bench | dense | mrr@10 | 0.959 | 0.959 | +0.000 | 0.020 | ok |
| bench | dense | recall@10 | 0.990 | 0.990 | +0.000 | 0.020 | ok |
| bench | hybrid | mrr@10 | 0.952 | 0.952 | +0.000 | 0.020 | ok |
| bench | hybrid | recall@10 | 0.997 | 0.997 | +0.000 | 0.020 | ok |
| wiki | bm25 | mrr@10 | 0.907 | 0.907 | +0.000 | 0.067 | ok |
| wiki | bm25 | hit@10 | 1.000 | 1.000 | +0.000 | 0.067 | ok |
| wiki | dense | mrr@10 | 0.725 | 0.725 | +0.000 | 0.067 | ok |
| wiki | dense | hit@10 | 0.933 | 0.933 | +0.000 | 0.067 | ok |
| wiki | hybrid | mrr@10 | 0.983 | 0.983 | +0.000 | 0.067 | ok |
| wiki | hybrid | hit@10 | 1.000 | 1.000 | +0.000 | 0.067 | ok |

Passage embeddings: 20 fixture passages re-encoded live, lowest cosine with the stored embedding 1.00000 (must be >= 0.999): ok.

Tokenization: 350 fixture texts tokenized live for BM25: all match the stored tokens.

Written by `scripts/eval_gate.py --update-baseline` at commit `1258ba3-dirty`, 2026-12-16. Do not edit by hand.
