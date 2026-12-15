# Attribution

The evaluation-gate fixture holds material from two sources. Both licenses allow
redistribution with attribution.

## Amharic Passage Retrieval Dataset (CC BY 4.0)

`bench_queries.jsonl`, `bench_passages.jsonl.gz` and the embeddings in
`bench_passages.f16.npy` come from:

- Dataset: [rasyosef/amharic-passage-retrieval-dataset](https://huggingface.co/datasets/rasyosef/amharic-passage-retrieval-dataset),
  revision `3ef7092c24f5494b79b09e0264b73528044c1c03`.
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Changes: the fixture keeps 300 test queries and 1,300 test passages, unchanged apart from the
selection. Each passage keeps its source `link`. The embeddings were computed from the
passages with `rasyosef/roberta-amharic-text-embedding-base`.

Citations, as the dataset card gives them:

```bibtex
@inproceedings{mekonnen2025amharic,
  title={Optimized Text Embedding Models and Benchmarks for Amharic Passage Retrieval},
  author={Kidist Amde Mekonnen, Yosef Worku Alemneh, Maarten de Rijke },
  booktitle={Findings of ACL},
  year={2025}
}

@misc{https://doi.org/10.48550/arxiv.2103.05639,
  doi = {10.48550/ARXIV.2103.05639},
  url = {https://arxiv.org/abs/2103.05639},
  author = {Azime, Israel Abebe and Mohammed, Nebil},
  title = {An Amharic News Text classification Dataset},
  publisher = {arXiv},
  year = {2021}
}
```

## Amharic Wikipedia (CC BY-SA 4.0)

`wiki_passages.jsonl.gz`, the embeddings in `wiki_passages.f16.npy` and `wiki_queries.jsonl`
come from:

- Source: [Amharic Wikipedia](https://am.wikipedia.org/), dump `amwiki-20261201`.
- License: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).

Changes: the article text was cleaned (markup, templates and reference sections removed)
and split into chunks of about 150–300 words, as described in `results/wiki_corpus.md`. Each
chunk keeps the URL of its article, where the authors are listed in the page history.

The questions and answers were drafted by `gemini-3.5-flash-lite` from these chunks and
accepted by Dagim Tsegaye Israel (project maintainer, native Amharic speaker); see
`data/evalset/README.md`. As adaptations of Wikipedia text, these files and the questions
are shared under CC BY-SA 4.0.
