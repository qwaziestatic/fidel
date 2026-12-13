## What we learned (so far: 8 of 11 rows)

Pending: the Amharic medium model and the two multilingual baselines (e5-large-instruct,
Arctic Embed L v2.0) still need their passages encoded on a GPU. This section will be
rewritten when their rows are in.

- **Best configuration: weighted hybrid (BM25 + Amharic base).** MRR@10 0.805 against 0.775
  for the base model alone (+0.030) and 0.676 for BM25 alone (+0.129); it is also best on
  nDCG@10 (0.835) and Recall@10 (0.930). Its weights (0.5 / 0.5) were not tuned. The cost
  over dense alone is about 140 MB more peak RAM (1,325 vs 1,181 MB) for the BM25 index;
  latency is the same within noise (p50 58.6 vs 58.8 ms), because encoding the query
  dominates.
- **RRF (k = 60) helps much less** than the weighted fusion: MRR@10 0.780 (+0.005 over
  dense), and its Recall@10 (0.908) is below dense alone (0.913).
- **Base at 256 dims costs little:** MRR@10 0.769 vs 0.775 (−0.006), matching the model
  card's 256-dim numbers, with about 90 MB less peak RAM (1,094 vs 1,181 MB) and a third of
  the vector storage.
- **BM25 is cheap but weaker:** p50 under 1 ms and about 200 MB peak RAM, against about
  59 ms and 1.2 GB for the dense model; it indexes hundreds of passages per second on CPU,
  where the dense model encodes 1.2 per second.
- **Homophone folding hurts BM25 on this news benchmark.** MRR@10 is 0.683 without folding,
  0.676 with it (−0.008) and 0.673 with fourth-order folding too. Switching all
  normalization off (0.682) is about the same as no folding. This is one news dataset; it
  says nothing yet about Amharic Wikipedia, where Step 5's test set will measure it again.
