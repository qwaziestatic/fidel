"""The evaluation gate: score search on a small fixed fixture and compare with a baseline.

The fixture (tests/fixtures/eval/, built by scripts/build_eval_fixture.py) holds two sets:

- bench: benchmark test queries, each with its one relevant passage, plus distractor passages
  (other benchmark test passages). Metrics MRR@10 and Recall@10.
- wiki: accepted Wikipedia test questions with their relevant chunks, plus random chunks as
  distractors. Metrics MRR@10 and Hit@10 (any relevant chunk in the top 10), as in
  results/wiki_eval.md.

Passage embeddings are precomputed (float16) because encoding all passages on a CPU runner
takes too long. Everything else runs live through the production code: BM25 indexing and
query tokenization (fidel.text.normalize), query embedding (fidel.retrieval.dense.encode_texts)
and hybrid fusion (fidel.retrieval.search.Searcher). A sample of passages is re-encoded live
and must match its stored embedding (cosine >= MIN_COSINE), so a change to how passages are
embedded is caught too.

Tokenization check: the fixture also stores the BM25 tokens (fidel.text.normalize.tokenize_bm25)
of every fixture query and of N_TOKEN_CHECK seeded passages, and the gate fails if the current
code tokenizes any of them differently. The scores alone miss most normalization bugs: the gate
re-indexes the fixture with the same code it tokenizes queries with, so a consistent change
(folding switched off, a fold map shifted by one letter) still matches query words to passage
words. In production the BM25 index and the passage embeddings are built ahead of time, so the
same change would make live queries disagree with the stored index. A deliberate
normalization change therefore needs a fixture rebuild and a new baseline, as production
needs re-indexing.

A metric fails when it drops below the baseline by more than max(MIN_DROP, 2 / n): with 30
questions, one or two questions moving do not fail the build.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fidel.eval.metrics import mrr_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "eval"
BASELINE = ROOT / "results" / "baseline.json"
SYSTEMS = ("bm25", "dense", "hybrid")
K = 10
MIN_DROP = 0.02
MIN_COSINE = 0.999
N_PASSAGE_CHECK = 20
PASSAGE_CHECK_SEED = 20261215
N_TOKEN_CHECK = 20
TOKEN_CHECK_SEED = 20261216
TOKENIZER = "fidel.text.normalize.tokenize_bm25 (default NormalizeConfig)"


def threshold(n: int) -> float:
    """Largest allowed drop for a set of n questions: max(0.02, 2 / n)."""
    return max(MIN_DROP, 2 / n)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- fixture


@dataclass
class EvalSet:
    name: str
    second_metric: str  # "recall@10" (bench) or "hit@10" (wiki)
    queries: list[dict]  # {"id", "text", "relevant": [passage ids]}
    passage_ids: list[str]
    texts: list[str]
    embeddings: np.ndarray  # float32, unit length, row i = passage_ids[i]

    @property
    def metrics(self) -> tuple[str, str]:
        return ("mrr@10", self.second_metric)


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def load_fixture(directory: Path = FIXTURE_DIR) -> tuple[dict, list[EvalSet]]:
    """meta.json and the two sets. Every file is checked against the hash in meta.json."""
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    for name, expected in meta["files"].items():
        if sha256(directory / name) != expected:
            raise SystemExit(f"fixture file {name} does not match its hash in meta.json")
    sets = []
    for spec in meta["sets"]:
        queries = read_jsonl(directory / spec["queries"])
        passages = read_jsonl(directory / spec["passages"])
        embeddings = unit_rows(np.load(directory / spec["embeddings"]))
        if len(passages) != len(embeddings) or embeddings.shape[1] != meta["dim"]:
            raise SystemExit(f"fixture set {spec['name']}: passages and embeddings disagree")
        sets.append(
            EvalSet(
                name=spec["name"],
                second_metric=spec["second_metric"],
                queries=[
                    {"id": q["id"], "text": q["text"], "relevant": q["relevant"]} for q in queries
                ],
                passage_ids=[p["id"] for p in passages],
                texts=[p["text"] for p in passages],
                embeddings=embeddings,
            )
        )
    return meta, sets


def load_tokens(meta: dict, directory: Path = FIXTURE_DIR) -> dict:
    """The stored BM25 tokens (tokens.json, listed in meta.json and hash-checked)."""
    return json.loads((directory / meta["tokens"]).read_text(encoding="utf-8"))


def fixture_sha256(meta: dict) -> str:
    """One hash over all fixture files (from their hashes in meta.json)."""
    joined = "\n".join(f"{k} {v}" for k, v in sorted(meta["files"].items()))
    return hashlib.sha256(joined.encode()).hexdigest()


# --------------------------------------------------------------------------- scoring

Encoder = Callable[[list[str]], np.ndarray]  # texts -> unit-length vectors (fixture dim)


def rankings(evalset: EvalSet, encode_queries: Encoder) -> dict[str, list[list[str]]]:
    """Top-K passage ids per query for bm25, dense and hybrid (weighted fusion)."""
    from fidel.retrieval.bm25 import NO_HIT, BM25Index
    from fidel.retrieval.search import Searcher

    index = BM25Index.build(evalset.texts)
    texts = [q["text"] for q in evalset.queries]
    vectors = dict(zip(texts, encode_queries(texts), strict=True))
    ids = evalset.passage_ids

    def bm25(query: str, n: int):
        found, scores = index.search([query], n)
        return [(ids[i], float(s)) for i, s in zip(found[0], scores[0], strict=True) if i != NO_HIT]

    def dense(query: str, n: int):
        scores = evalset.embeddings @ vectors[query]
        top = np.argsort(-scores, kind="stable")[:n]
        return [(ids[i], float(scores[i])) for i in top]

    def no_text(chunk_ids):
        return {cid: {"title": "", "url": "", "text": ""} for cid in chunk_ids}

    searcher = Searcher(bm25=bm25, dense=dense, fetch=no_text, fusion="weighted")
    return {
        system: [[r.chunk_id for r in searcher.search(t, k=K, mode=system)] for t in texts]
        for system in SYSTEMS
    }


def score(evalset: EvalSet, ranked: dict[str, list[list[str]]]) -> dict[str, dict[str, float]]:
    """system -> metric -> mean over the set's queries."""
    out = {}
    for system, lists in ranked.items():
        mrr, second = [], []
        for query, ranking in zip(evalset.queries, lists, strict=True):
            relevant = set(query["relevant"])
            mrr.append(mrr_at_k(ranking, relevant, K))
            if evalset.second_metric == "recall@10":
                second.append(recall_at_k(ranking, relevant, K))
            else:  # hit@10
                second.append(float(any(cid in relevant for cid in ranking[:K])))
        out[system] = {"mrr@10": float(np.mean(mrr)), evalset.second_metric: float(np.mean(second))}
    return out


def pick_passages(sets: Sequence[EvalSet], n: int, seed: int) -> list[tuple[EvalSet, int]]:
    """n (set, passage index) pairs picked at random from all fixture passages."""
    pool = [(s, i) for s in sets for i in range(len(s.passage_ids))]
    return random.Random(seed).sample(pool, min(n, len(pool)))


def expected_tokens(
    sets: Sequence[EvalSet], n: int = N_TOKEN_CHECK, seed: int = TOKEN_CHECK_SEED
) -> dict:
    """BM25 tokens of every query and of n seeded passages, as the current code makes them
    (stored in the fixture by scripts/build_eval_fixture.py)."""
    from fidel.text.normalize import tokenize_bm25

    passages: dict[str, dict[str, list[str]]] = {s.name: {} for s in sets}
    for s, i in pick_passages(sets, n, seed):
        passages[s.name][s.passage_ids[i]] = tokenize_bm25(s.texts[i])
    return {
        "tokenizer": TOKENIZER,
        "seed": seed,
        "queries": {s.name: {q["id"]: tokenize_bm25(q["text"]) for q in s.queries} for s in sets},
        "passages": passages,
    }


def token_check(expected: dict, sets: Sequence[EvalSet]) -> dict:
    """Compare today's tokenization with the stored one. Returns the number of texts checked
    and the ones that differ (kind, set, id, a few differing tokens)."""
    from fidel.text.normalize import tokenize_bm25

    by_name = {s.name: s for s in sets}
    texts = {
        "query": {name: {q["id"]: q["text"] for q in by_name[name].queries} for name in by_name},
        "passage": {
            name: dict(zip(s.passage_ids, s.texts, strict=True)) for name, s in by_name.items()
        },
    }
    checked, differ = 0, []
    for kind, key in (("query", "queries"), ("passage", "passages")):
        for set_name, items in expected[key].items():
            for item_id, tokens in items.items():
                live = tokenize_bm25(texts[kind][set_name][item_id])
                checked += 1
                if live != tokens:
                    old = [t for t in tokens if t not in live][:3]
                    new = [t for t in live if t not in tokens][:3]
                    differ.append(
                        {"kind": kind, "set": set_name, "id": item_id, "stored": old, "now": new}
                    )
    return {"checked": checked, "differ": differ}


def passage_check(
    sets: Sequence[EvalSet],
    encode_passages: Encoder,
    n: int = N_PASSAGE_CHECK,
    seed: int = PASSAGE_CHECK_SEED,
) -> list[dict]:
    """Re-encode n fixture passages picked at random (fixed seed) and compare each with its
    stored embedding. A cosine below MIN_COSINE means passages are no longer embedded the way
    the fixture was made."""
    picked = pick_passages(sets, n, seed)
    live = encode_passages([s.texts[i] for s, i in picked])
    rows = []
    for (s, i), vector in zip(picked, live, strict=True):
        cosine = float(np.dot(unit_rows(vector[None, :])[0], s.embeddings[i]))
        rows.append(
            {"set": s.name, "id": s.passage_ids[i], "cosine": cosine, "ok": cosine >= MIN_COSINE}
        )
    return rows


# --------------------------------------------------------------------------- comparison


def compare(current: dict, baseline: dict, sizes: dict[str, int]) -> list[dict]:
    """One row per set / system / metric; failed when the drop exceeds threshold(n)."""
    rows = []
    for set_name, systems in current.items():
        limit = threshold(sizes[set_name])
        for system, metrics in systems.items():
            for metric, value in metrics.items():
                base = baseline.get(set_name, {}).get(system, {}).get(metric)
                drop = None if base is None else base - value
                rows.append(
                    {
                        "set": set_name,
                        "system": system,
                        "metric": metric,
                        "baseline": base,
                        "current": value,
                        "drop": drop,
                        "threshold": limit,
                        "failed": base is None or drop > limit + 1e-12,
                    }
                )
    return rows


def baseline_problems(baseline: dict, meta: dict) -> list[str]:
    """Reasons the baseline cannot be compared with this fixture (fail rather than guess)."""
    problems = []
    if baseline.get("fixture_sha256") != fixture_sha256(meta):
        problems.append("the baseline was made on a different fixture")
    if (
        baseline.get("model") != meta["model"]
        or baseline.get("model_revision") != meta["model_revision"]
    ):
        problems.append("the baseline was made with a different model or revision")
    return problems


def passed(rows: list[dict], checks: list[dict], tokens: dict, problems: list[str]) -> bool:
    return (
        not problems
        and not any(r["failed"] for r in rows)
        and all(c["ok"] for c in checks)
        and not tokens["differ"]
    )


def render_markdown(
    rows: list[dict],
    checks: list[dict],
    tokens: dict,
    problems: list[str],
    meta: dict,
    sizes: dict[str, int],
) -> str:
    ok = passed(rows, checks, tokens, problems)
    lines = [
        f"## Evaluation gate: {'PASSED' if ok else 'FAILED'}",
        "",
        f"Fixture: {', '.join(f'{k} {v} questions' for k, v in sizes.items())}; model "
        f"`{meta['model']}` @ `{meta['model_revision'][:7]}`. A metric fails when it drops "
        f"by more than max({MIN_DROP}, 2/n): "
        + ", ".join(f"{k} {threshold(v):.3f}" for k, v in sizes.items())
        + ".",
        "",
        "| set | system | metric | baseline | current | change | allowed drop | |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        base = "–" if r["baseline"] is None else f"{r['baseline']:.3f}"
        change = "–" if r["drop"] is None else f"{0.0 - r['drop'] + 0.0:+.3f}"
        mark = "FAIL" if r["failed"] else "ok"
        lines.append(
            f"| {r['set']} | {r['system']} | {r['metric']} | {base} | "
            f"{r['current']:.3f} | {change} | {r['threshold']:.3f} | {mark} |"
        )
    worst = min(c["cosine"] for c in checks) if checks else float("nan")
    bad = [c for c in checks if not c["ok"]]
    lines += [
        "",
        f"Passage embeddings: {len(checks)} fixture passages re-encoded live, lowest cosine "
        f"with the stored embedding {worst:.5f} (must be >= {MIN_COSINE}): "
        + ("ok." if not bad else f"FAIL for {', '.join(c['id'] for c in bad)}."),
    ]
    differ = tokens["differ"]
    lines += [
        "",
        f"Tokenization: {tokens['checked']} fixture texts tokenized live for BM25: "
        + (
            "all match the stored tokens."
            if not differ
            else f"FAIL, {len(differ)} differ from the stored tokens, so the stored indexes no "
            "longer match what queries are turned into. If the change is meant, rebuild the "
            "fixture (`scripts/build_eval_fixture.py`) and the baseline on purpose."
        ),
    ]
    for d in differ[:5]:
        lines.append(f"- {d['kind']} {d['set']}/{d['id']}: stored {d['stored']} → now {d['now']}")
    for p in problems:
        lines += [
            "",
            f"**Baseline problem:** {p}. Rebuild it on purpose with "
            "`uv run python scripts/eval_gate.py --update-baseline`.",
        ]
    lines.append("")
    return "\n".join(lines)
