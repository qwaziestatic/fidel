"""Reproduce the paper's held-out split of the Amharic passage retrieval dataset.

Writes data/bench/test_query_ids.txt (one row id per line) and results/bench_split.json (sizes,
revision and a SHA-256 of the id list, so anyone can check they got the same split).

Checks, any of which failing stops the script without saving a split:
1. The old dataset name resolves to the same repo and file as the current one.
2. The data file at the pinned revision is byte-identical to the one on main.
3. Split sizes are 40,237 train / 4,471 test, as the model cards report.
4. The first training rows match the sample rows printed on the model cards, which
   sentence-transformers fills from the first rows of the training split.

    uv run python scripts/bench_load.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from fidel.eval.bench import (
    BENCH_DIR,
    DATASET,
    DATASET_ALIAS,
    DATASET_REVISION,
    N_ROWS,
    N_TEST,
    N_TRAIN,
    SPLIT_ARGS,
    TEST_IDS_PATH,
    load_rows,
    split_rows,
)
from fidel.eval.results import RESULTS_DIR

CARD_MODELS = (
    "rasyosef/roberta-amharic-text-embedding-base",
    "rasyosef/roberta-amharic-text-embedding-medium",
)


def fail(message: str) -> None:
    print(f"\nSTOP: {message}\nNo split was saved.")
    sys.exit(1)


def parquet_sha(info) -> dict[str, str]:
    return {s.rfilename: s.lfs.sha256 for s in info.siblings if s.rfilename.endswith(".parquet")}


def check_dataset_identity(api: HfApi) -> None:
    pinned = api.dataset_info(DATASET, revision=DATASET_REVISION, files_metadata=True)
    main = api.dataset_info(DATASET, files_metadata=True)
    alias = api.dataset_info(DATASET_ALIAS, files_metadata=True)
    print(f"{DATASET_ALIAS} resolves to {alias.id} @ {alias.sha[:7]}")
    if alias.id != DATASET or parquet_sha(alias) != parquet_sha(main):
        fail(f"{DATASET_ALIAS} is not the same data as {DATASET}")
    print(f"pinned revision {DATASET_REVISION[:7]} vs main {main.sha[:7]}:")
    for name, sha in parquet_sha(pinned).items():
        same = parquet_sha(main).get(name) == sha
        print(f"  {name} sha256={sha[:12]}… {'identical' if same else 'DIFFERENT'}")
        if not same:
            fail("the data file changed after the revision the models were trained on")


def card_sample_anchors(model: str) -> list[str]:
    """The anchor (query) column of the 'Samples' table on a sentence-transformers model card."""
    text = Path(hf_hub_download(model, "README.md")).read_text(encoding="utf-8")
    section = text.split("* Samples:", 1)[1].split("* Loss:", 1)[0]
    anchors = []
    for line in section.splitlines():
        cells = re.findall(r"<code>(.*?)</code>", line)
        if cells:
            anchors.append(cells[0])
    return anchors


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    api = HfApi()
    check_dataset_identity(api)

    rows = load_rows()
    if len(rows) != N_ROWS:
        fail(f"expected {N_ROWS:,} rows, got {len(rows):,}")
    split = split_rows(rows)
    train, test = split["train"], split["test"]
    print(f"\nsplit {SPLIT_ARGS}: train {len(train):,}, test {len(test):,}")
    if (len(train), len(test)) != (N_TRAIN, N_TEST):
        fail(f"expected {N_TRAIN:,} / {N_TEST:,}")

    for model in CARD_MODELS:
        expected = card_sample_anchors(model)
        ours = train["query"][: len(expected)]
        print(f"\nmodel card samples of {model}:")
        for want, got in zip(expected, ours, strict=True):
            print(f"  {'match' if want == got else 'MISMATCH'}: {want}")
        if not expected or ours != expected:
            fail(f"first training rows differ from the {model} card")

    test_ids = test["id"]
    if set(test_ids) & set(train["id"]):
        fail("train and test share rows")
    id_text = "\n".join(map(str, test_ids)) + "\n"
    digest = hashlib.sha256(id_text.encode()).hexdigest()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    TEST_IDS_PATH.write_text(id_text, encoding="utf-8", newline="\n")
    names = test.features["category"].names
    summary = {
        "dataset": DATASET,
        "revision": DATASET_REVISION,
        "split": SPLIT_ARGS,
        "source": "kidist-amde/amharic-ir-benchmarks, baselines/embedding_models/*/"
        "*_training.ipynb",
        "rows": len(rows),
        "train": len(train),
        "test": len(test),
        "test_ids_sha256": digest,
        "test_categories": dict(Counter(names[c] for c in test["category"]).most_common()),
        "verified_against_model_cards": list(CARD_MODELS),
    }
    (RESULTS_DIR / "bench_split.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\nsaved {len(test_ids):,} test query ids to {TEST_IDS_PATH}")
    print(f"sha256 of the id list: {digest}")
    print(f"test categories: {summary['test_categories']}")


if __name__ == "__main__":
    main()
