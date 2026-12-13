## What we learned (so far: 10 of 15 rows)

Pending: the Amharic medium model and the two multilingual baselines (e5-large-instruct and
Arctic Embed L v2.0, each with and without the model card's query prompt) need their
embeddings from a GPU. This section will be rewritten when their rows are in.

- **Best configuration: weighted hybrid (BM25 + Amharic base).** MRR@10 0.805 with folded
  BM25 and 0.806 with unfolded BM25, against 0.775 for the base model alone: +0.030 and
  +0.032, both significant (paired t-test p < 1e-11; 95% bootstrap intervals
  [+0.022, +0.038] and [+0.023, +0.040]). Its weights (0.5 / 0.5) were not tuned. The cost
  over dense alone is about 140 MB more peak RAM (≈1,326 vs 1,181 MB) for the BM25 index;
  latency is the same within noise, because encoding the query dominates. The 0.002
  difference between the folded and unfolded BM25 side was not tested and is not a finding.
- **RRF (k = 60) is not a significant improvement:** MRR@10 +0.005 (folded) and +0.007
  (unfolded) over dense, with p = 0.25 and 0.13 and intervals that include 0.
- **Base at 256 dims costs a little, measurably:** MRR@10 0.769 vs 0.775 (−0.006,
  significant, p = 0.001), matching the model card's 256-dim numbers, for about 90 MB less
  peak RAM (1,094 vs 1,181 MB).
- **For a small server, the model matters more than the vector size** (results/model_ram.md).
  PyTorch and sentence-transformers alone take 433 MB; loading the base model raises that to
  929 MB (+496 MB), the medium model to 679 MB (+247 MB). The 768-dim vectors for 44,708
  passages are 131 MB (44 MB at 256 dims). So switching base → medium saves about 250 MB of
  model memory, while cutting to 256 dims saves about 90 MB. The medium model's quality cost on
  our split is not measured yet (its row is pending). Vector memory grows with the corpus; these
  figures are for 44,708 passages.
- **BM25 alone is cheap but much weaker:** p50 under 1 ms and about 200 MB peak RAM, but
  MRR@10 0.09–0.10 below the dense model (significant for every BM25 variant).
- **Homophone folding lowers BM25 on this news benchmark,** and the per-query analysis
  (results/folding_analysis.md) shows where: folding moved the right passage down for 384 of
  4,471 queries (8.6%) and up for 111 (2.5%). Among the queries where it hurt and the query
  contains a folded word, 63% have a right passage that uses the query's exact spelling,
  against 38% where it helped: in this dataset the query is the article's own headline, so
  headline and body often share a (rarer) spelling, and folding removes that signal. A review
  by Dagim Tsegaye Israel (project maintainer, native Amharic speaker) on 2026-12-13 of the
  30 largest changes, 15 hurt and 15 helped, found that in every one the merged spellings
  are the same word written two ways (e.g. ኅብረት/ህብረት, ሕዝብ/ህዝብ, ሥልጠና/ስልጠና): in these
  30 examples, folding never merged two different words.
  So its cost here is not wrong merges; it comes from the queries being the articles' own
  headlines. Real questions against Wikipedia will not share the article's spelling, so
  folding stays on by default until Step 5's Wikipedia test set measures it.
