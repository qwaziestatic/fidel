## What we learned (Step 3: all 15 rows)

Every number below is in the results table or the significance section above. "Significant"
means the paired t-test against the Amharic base model (p < 0.05, no correction for multiple
comparisons); differences between two other rows were not tested and are marked as such.
One benchmark: news headlines as queries, article bodies as passages.

- **All five published dense numbers reproduce.** Amharic base (768 and 256 dims), Amharic
  medium, multilingual-e5-large-instruct and Arctic Embed L v2.0 match the published MRR@10,
  nDCG@10 and recall to three decimals (differences ±0.000 in "Compared with the published
  numbers"). The paper's BM25 is not comparable (different passage collection; see the note).
- **Best configuration: weighted hybrid of BM25 and the Amharic base model.** MRR@10 0.806
  with unfolded BM25 and 0.805 with folded BM25, against 0.775 for the base model alone:
  +0.032 and +0.030, both significant (95% intervals [+0.023, +0.040] and [+0.022, +0.038]).
  The 0.5 / 0.5 weights were not tuned. The 0.002 gap between its two BM25 variants was not
  tested.
- **RRF (k = 60) is not a significant improvement:** +0.005 and +0.007 over the base model,
  p = 0.25 and 0.13, intervals that include 0. Default hybrid fusion is therefore weighted.
- **Amharic models beat the multilingual ones.** The best multilingual row (Arctic with its
  query prompt, 0.721) is 0.054 below the base model (significant); without prompts e5 is
  0.103 and Arctic 0.116 below it (both significant). Even the medium model (0.735) is above
  every multilingual row in the table; that difference was not tested.
- **Query prompts matter for the multilingual models.** With the model card's prompt, e5 goes
  from 0.672 to 0.710 and Arctic from 0.659 to 0.721 (table; the prompted vs plain
  difference was not tested in bench.md). The order of the two flips: without prompts e5 is
  ahead, with prompts Arctic is. The paper's no-prompt setting is the comparable one, but it
  understates both models.
- **Smaller options cost quality, measurably.** Base cut to 256 dims: −0.006 (significant,
  interval [−0.010, −0.002]). Medium model: −0.040 (significant, interval [−0.047, −0.032]),
  about seven times the cost of the 256-dim cut.
- **For a small server, the model matters more than the vector size.** Peak RAM serving the
  44,708 passages: base 1,181 MB, base at 256 dims 1,094 MB (−87 MB), medium 833 MB
  (−348 MB). Medium also encodes passages on CPU about twice as fast (2.5 vs 1.2 per second).
  Query latency is the same within noise (p50 57.1 vs 58.8 ms). results/model_ram.md splits
  the memory into libraries, model and vectors.
- **Hybrid costs memory, not latency:** the weighted hybrid peaks at 1,326 MB against 1,181 MB
  for dense alone (the BM25 index), at p50 58.5 vs 58.8 ms: encoding the query dominates.
- **BM25 alone is cheap but much weaker:** p50 under 1 ms and about 200 MB peak RAM, but
  MRR@10 0.09 to 0.10 below the base model (significant for all four variants).
- **Normalization choices move BM25 a little on this benchmark:** MRR@10 0.673 to 0.683 across
  the four variants; homophone folding scores 0.676 against 0.683 without it (not tested). The
  per-query analysis and the native-speaker review of where folding helps and hurts are in
  results/folding_analysis.md. Folding stays on by default until Step 5 measures it on the
  Wikipedia test set.
- **Not measured:** latency and RAM of the multilingual models (they were encoded on a GPU and
  not downloaded to the laptop), and any tuning of the hybrid weights or RRF k.
