"""The Amharic passage retrieval benchmark, split exactly as the paper and model cards did.

Source of the split (read, not guessed):
https://github.com/kidist-amde/amharic-ir-benchmarks, notebook
``baselines/embedding_models/RoBERTa-Base-Amharic_Embd/roberta_base_amharic_embedding_training.ipynb``:

    dataset = load_dataset("rasyosef/amharic-passage-retrieval-dataset", split="train")
    dataset = dataset.add_column("id", range(len(dataset)))
    dataset = dataset.class_encode_column("category")
    dataset = dataset.train_test_split(test_size=0.1, seed=16, stratify_by_column="category")
    corpus  = all rows (train + test): id -> passage
    queries = test rows: id -> query
    relevant passage of query id = the passage with the same id

The model cards confirm it: trained on 40,237 rows of dataset revision 3ef7092, i.e. the
44,708 rows minus a 4,471-row test split. The corpus is all 44,708 passages, not only the test
passages: retrieving from the full collection is what the published numbers measure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DATASET = "rasyosef/amharic-passage-retrieval-dataset"
#: Older name of the same Hugging Face repo (it redirects to DATASET).
DATASET_ALIAS = "rasyosef/amharic-news-retrieval-dataset"
#: Revision the published models were trained and evaluated on (from the model cards).
DATASET_REVISION = "3ef7092c24f5494b79b09e0264b73528044c1c03"

SPLIT_ARGS = {"test_size": 0.1, "seed": 16, "stratify_by_column": "category"}
N_ROWS, N_TRAIN, N_TEST = 44_708, 40_237, 4_471

ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = ROOT / "data" / "bench"
TEST_IDS_PATH = BENCH_DIR / "test_query_ids.txt"
RUNS_DIR = BENCH_DIR / "runs"
INDEX_DIR = BENCH_DIR / "index"
EMB_DIR = BENCH_DIR / "emb"
TOP_K = 100


def safe_name(name: str) -> str:
    """A config name (``dense:model@256``) as a file name."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


@dataclass
class Benchmark:
    """Queries, corpus and relevance judgments. Ids are row numbers in the dataset."""

    corpus_ids: list[int]
    corpus: list[str]
    query_ids: list[int]
    queries: list[str]
    qrels: dict[int, set[int]] = field(repr=False)
    limited: bool = False

    def describe(self) -> str:
        kind = "LIMITED (not comparable)" if self.limited else "full"
        return f"{kind}: {len(self.query_ids):,} queries over {len(self.corpus_ids):,} passages"


def load_rows(revision: str = DATASET_REVISION):
    """All 44,708 rows with an ``id`` column = row number, as the paper's notebook adds it."""
    from datasets import load_dataset

    dataset = load_dataset(DATASET, split="train", revision=revision)
    return dataset.add_column("id", range(len(dataset)))


def split_rows(dataset):
    """The paper's split. Returns a DatasetDict with ``train`` and ``test``."""
    return dataset.class_encode_column("category").train_test_split(**SPLIT_ARGS)


def read_test_ids(path: Path = TEST_IDS_PATH) -> list[int]:
    if not path.exists():
        raise SystemExit(f"{path} not found: run `uv run python scripts/bench_load.py` first.")
    return [int(line) for line in path.read_text(encoding="utf-8").split()]


def load_benchmark(limit: int | None = None, distractors_per_query: int = 9) -> Benchmark:
    """Load the benchmark using the saved test query ids from ``scripts/bench_load.py``.

    ``limit`` keeps the first ``limit`` test queries and a small corpus (their passages plus
    ``distractors_per_query`` other passages each). It is for quick checks only: scores on a
    small corpus are much higher than on the full one and are never written to results/.
    """
    rows = load_rows()
    test_ids = read_test_ids()
    queries_col, passages_col = rows["query"], rows["passage"]

    if limit is None:
        corpus_ids = list(range(len(rows)))
        query_ids = test_ids
    else:
        query_ids = test_ids[:limit]
        wanted = set(query_ids)
        others = (i for i in range(len(rows)) if i not in wanted)
        extra = [next(others) for _ in range(limit * distractors_per_query)]
        corpus_ids = sorted(wanted.union(extra))

    return Benchmark(
        corpus_ids=corpus_ids,
        corpus=[passages_col[i] for i in corpus_ids],
        query_ids=query_ids,
        queries=[queries_col[i] for i in query_ids],
        qrels={qid: {qid} for qid in query_ids},
        limited=limit is not None,
    )


# ---------------------------------------------------------------- saved runs


def run_from_indices(bench: Benchmark, indices) -> dict[int, list[int]]:
    """Rows of passage positions (-1 = no hit) -> query id -> ranked passage ids."""
    return {
        qid: [bench.corpus_ids[i] for i in row if i >= 0]
        for qid, row in zip(bench.query_ids, indices, strict=True)
    }


def save_run(name: str, bench: Benchmark, indices, scores) -> Path:
    """Save top-k passage ids and scores per query, for fusion and later analysis."""
    import numpy as np

    ids = np.where(indices >= 0, np.asarray(bench.corpus_ids)[np.maximum(indices, 0)], -1)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{safe_name(name)}.npz"
    np.savez_compressed(
        path,
        query_ids=np.asarray(bench.query_ids),
        passage_ids=ids.astype(np.int32),
        scores=np.asarray(scores, dtype=np.float32),
    )
    return path


def load_run(name: str) -> tuple[list[int], list[list[tuple[int, float]]]]:
    """Query ids and, per query, (passage id, score) hits best first."""
    import numpy as np

    path = RUNS_DIR / f"{safe_name(name)}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found: run the script that makes {name!r} first.")
    data = np.load(path)
    hits = [
        [(int(p), float(s)) for p, s in zip(ids, scores, strict=True) if p >= 0]
        for ids, scores in zip(data["passage_ids"], data["scores"], strict=True)
    ]
    return data["query_ids"].tolist(), hits


def save_hits(name: str, query_ids: list[int], hits: list[list[tuple[int, float]]], k: int = TOP_K):
    """Save (passage id, score) lists, best first, in the same format as :func:`save_run`."""
    import numpy as np

    ids = np.full((len(query_ids), k), -1, dtype=np.int32)
    scores = np.zeros((len(query_ids), k), dtype=np.float32)
    for row, query_hits in enumerate(hits):
        for col, (pid, score) in enumerate(query_hits[:k]):
            ids[row, col], scores[row, col] = pid, score
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{safe_name(name)}.npz"
    np.savez_compressed(path, query_ids=np.asarray(query_ids), passage_ids=ids, scores=scores)
    return path


def load_run_dict(name: str) -> dict[int, list[int]]:
    """A saved run as query id -> ranked passage ids."""
    query_ids, hits = load_run(name)
    return {
        qid: [pid for pid, _ in query_hits] for qid, query_hits in zip(query_ids, hits, strict=True)
    }
