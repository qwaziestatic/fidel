"""The Wikipedia evaluation set: drafts, reviewed questions, dev/test split and word overlap.

Files in data/evalset/ (committed, unlike the rest of data/):

- sample.json: the sampled chunks, with the seed and parameters that picked them.
- drafts.jsonl: one LLM draft per sampled chunk (status "draft").
- audit.json: the accepted drafts picked for the audit, with the seed that picked them.
- reviewed.jsonl: every reviewed question, one JSON object per line, rewritten in full on
  each save. Fields:

  id                  "draft-<chunk_id>", "own-<n>" or "step4-<n>"
  origin              llm_draft | user | step4_check
  status              accepted | rejected
  question, answer    the final text (after any edit)
  draft_question, draft_answer   the LLM's text (drafts only)
  edited              question or answer differs from the draft
  too_easy            the reviewer's flag
  chunk_id            the gold chunk; page_id, title, url, topic describe its article
  relevant_chunk_ids  the gold chunk plus any other chunk marked as also answering
  overlap             share of the question's distinct words found in the gold chunk
  split, split_seed   dev | test, set when accepted (see split_for)
  model               LLM that wrote the draft (drafts only)
  audited, audit      set on the drafts re-checked in the audit (see audit_fields)
  reviewed_at         UTC timestamp of the last save
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from fidel import settings
from fidel.text.normalize import tokenize_bm25

EVALSET_DIR = settings.ROOT / "data" / "evalset"
SAMPLE = "sample.json"
DRAFTS = "drafts.jsonl"
REVIEWED = "reviewed.jsonl"
AUDIT = "audit.json"

ORIGINS = ("llm_draft", "user", "step4_check")
STATUSES = ("accepted", "rejected")
SPLIT_SEED = 20261214
DEV_SHARE = 0.3
OVERLAP_BANDS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
AUDIT_SEED = 20261215
AUDIT_OUTCOMES = ("kept", "edited", "rejected")
AUDIT_SNAPSHOT = ("status", "question", "answer", "too_easy", "relevant_chunk_ids")

# Items added by the project itself, not drafted by the LLM or written by the reviewer.
STEP4_ITEMS = (
    {
        "id": "step4-1",
        "origin": "step4_check",
        "question": "የኢትዮጵያ ዋና ከተማ",
        "answer": "አዲስ አበባ",
        "chunk_id": "1547-0",
        "note": "The Step 4 search check (scripts/check_wiki_search.py), kept as a question.",
    },
)


# --------------------------------------------------------------------------- pure helpers


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def page_of(chunk_id: str) -> int:
    """Chunk ids are "<page_id>-<index>"."""
    return int(chunk_id.rsplit("-", 1)[0])


def split_for(item_id: str, seed: int = SPLIT_SEED, dev_share: float = DEV_SHARE) -> str:
    """dev or test, fixed per item id and seed: a hash, so earlier assignments never move
    when more questions are accepted (the dev share is about 30%, not exactly)."""
    digest = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
    return "dev" if int.from_bytes(digest[:8], "big") / 2**64 < dev_share else "test"


def overlap(question: str, chunk_text: str) -> float:
    """Share of the question's distinct words, after BM25 normalization (homophone folding,
    no punctuation, lowercase), that also appear in the chunk. 1.0 means every word of the
    question is in the passage; Amharic affixes make exact matches rarer than in English."""
    words = set(tokenize_bm25(question))
    if not words:
        return 0.0
    return len(words & set(tokenize_bm25(chunk_text))) / len(words)


def overlap_band(value: float) -> str:
    for low, high in OVERLAP_BANDS:
        if value < high or high == OVERLAP_BANDS[-1][1]:
            return f"{low:.2f}-{high:.2f}"
    raise AssertionError


def group_of(record: dict) -> str:
    """The origin breakdown used in reports."""
    if record["origin"] == "user":
        return "written by reviewer"
    if record["origin"] == "step4_check":
        return "step 4 check"
    return "edited draft" if record.get("edited") else "unedited draft"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    """Atomic rewrite: a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- the store


class EvalStore:
    """Drafts and reviewed questions on disk. ``chunk_text(chunk_id)`` gives a chunk's text
    (for word overlap); ``chunk_info(chunk_id)`` its title, url and topic."""

    def __init__(self, directory: Path = EVALSET_DIR) -> None:
        self.directory = directory

    @property
    def drafts_path(self) -> Path:
        return self.directory / DRAFTS

    @property
    def reviewed_path(self) -> Path:
        return self.directory / REVIEWED

    def drafts(self) -> list[dict]:
        return read_jsonl(self.drafts_path)

    def reviewed(self) -> list[dict]:
        return read_jsonl(self.reviewed_path)

    def reviewed_by_id(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.reviewed()}

    def draft(self, item_id: str) -> dict | None:
        return next((d for d in self.drafts() if d["id"] == item_id), None)

    def next_draft(self) -> dict | None:
        done = self.reviewed_by_id()
        return next((d for d in self.drafts() if d["id"] not in done), None)

    def next_own_id(self) -> str:
        numbers = [int(r["id"].split("-")[1]) for r in self.reviewed() if r["origin"] == "user"]
        return f"own-{max(numbers, default=0) + 1}"

    def save(self, record: dict) -> dict:
        """Insert or replace a reviewed record (matched by id)."""
        records = self.reviewed()
        for i, old in enumerate(records):
            if old["id"] == record["id"]:
                records[i] = record
                break
        else:
            records.append(record)
        write_jsonl(self.reviewed_path, records)
        return record

    def summary(self) -> dict:
        drafts = self.drafts()
        reviewed = self.reviewed()
        accepted = [r for r in reviewed if r["status"] == "accepted"]
        done = {r["id"] for r in reviewed}
        return {
            "drafts": len(drafts),
            "drafts_left": sum(d["id"] not in done for d in drafts),
            "reviewed": len(reviewed),
            "accepted": len(accepted),
            "rejected": sum(r["status"] == "rejected" for r in reviewed),
            "edited": sum(bool(r.get("edited")) for r in accepted),
            "own": sum(r["origin"] == "user" for r in accepted),
            "too_easy": sum(bool(r.get("too_easy")) for r in accepted),
            "dev": sum(r.get("split") == "dev" for r in accepted),
            "test": sum(r.get("split") == "test" for r in accepted),
        }


def build_record(
    *,
    item_id: str,
    origin: str,
    status: str,
    question: str,
    answer: str,
    chunk_id: str,
    chunk_text: str,
    info: dict,
    relevant_chunk_ids: Iterable[str] = (),
    too_easy: bool = False,
    draft: dict | None = None,
    previous: dict | None = None,
    extra: dict | None = None,
) -> dict:
    """A reviewed record with derived fields (edited, overlap, split) filled in."""
    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}")
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    question, answer = question.strip(), answer.strip()
    if status == "accepted" and not question:
        raise ValueError("an accepted question cannot be empty")
    relevant = [chunk_id, *(c for c in dict.fromkeys(relevant_chunk_ids) if c != chunk_id)]
    record = {
        "id": item_id,
        "origin": origin,
        "status": status,
        "question": question,
        "answer": answer,
    }
    if draft is not None:
        record["draft_question"] = draft["question"]
        record["draft_answer"] = draft["answer"]
        record["model"] = draft.get("model")
        record["edited"] = (question, answer) != (
            draft["question"].strip(),
            draft["answer"].strip(),
        )
    else:
        record["edited"] = False
    record |= {
        "too_easy": bool(too_easy),
        "chunk_id": chunk_id,
        "page_id": page_of(chunk_id),
        "title": info.get("title"),
        "url": info.get("url"),
        "topic": info.get("topic", "other"),
        "relevant_chunk_ids": relevant,
        "overlap": round(overlap(question, chunk_text), 4),
    }
    if status == "accepted":
        # Keep an earlier assignment if there is one (it is deterministic anyway).
        old_split = (previous or {}).get("split")
        record["split"] = old_split or split_for(item_id)
        record["split_seed"] = (previous or {}).get("split_seed", SPLIT_SEED)
    record |= extra or {}
    record["reviewed_at"] = now()
    return record


def ensure_step4_items(store: EvalStore, chunk_text, chunk_info) -> list[str]:
    """Add the Step 4 check items as accepted questions if they are not there yet."""
    added = []
    existing = store.reviewed_by_id()
    for item in STEP4_ITEMS:
        if item["id"] in existing:
            continue
        store.save(
            build_record(
                item_id=item["id"],
                origin=item["origin"],
                status="accepted",
                question=item["question"],
                answer=item["answer"],
                chunk_id=item["chunk_id"],
                chunk_text=chunk_text(item["chunk_id"]),
                info=chunk_info(item["chunk_id"]),
                extra={"note": item["note"]},
            )
        )
        added.append(item["id"])
    return added


# --------------------------------------------------------------------------- audit


def audit_sample(store: EvalStore, n: int, seed: int = AUDIT_SEED) -> list[str]:
    """The ids of n accepted LLM drafts to re-check, picked at random with a fixed seed.

    The first call samples from all accepted drafts (sorted by id) and saves the pick to
    audit.json; later calls return the saved pick, so the same drafts come up again even
    after some of them have been rejected or edited.
    """
    path = store.directory / AUDIT
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["n"], saved["seed"]) != (n, seed):
            raise ValueError(
                f"audit.json holds an audit of {saved['n']} with seed {saved['seed']}, "
                f"not {n} with seed {seed}"
            )
        return saved["ids"]
    pool = sorted(
        r["id"]
        for r in store.reviewed()
        if r["origin"] == "llm_draft" and r["status"] == "accepted"
    )
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} accepted drafts, cannot audit {n}")
    ids = random.Random(seed).sample(pool, n)
    record = {
        "n": n,
        "seed": seed,
        "method": "random.Random(seed).sample(accepted LLM drafts sorted by id, n)",
        "pool_size": len(pool),
        "created": now(),
        "ids": ids,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return ids


def audit_fields(previous: dict, record: dict, seed: int = AUDIT_SEED) -> dict:
    """ "audited": true plus the audit outcome, comparing ``record`` with the state before the
    first audit save (kept in audit.before, so re-opening an audited item keeps it).

    outcome: rejected (status rejected), edited (question or answer changed) or kept (text
    unchanged). too_easy and extra_chunks (relevant chunks added) are recorded beside it.
    """
    before = (previous.get("audit") or {}).get("before") or {
        k: previous.get(k) for k in AUDIT_SNAPSHOT
    }
    if record["status"] == "rejected":
        outcome = "rejected"
    elif (record["question"], record["answer"]) != (before["question"], before["answer"]):
        outcome = "edited"
    else:
        outcome = "kept"
    added = set(record["relevant_chunk_ids"]) - set(before.get("relevant_chunk_ids") or [])
    return {
        "audited": True,
        "audit": {
            "outcome": outcome,
            "too_easy": bool(record.get("too_easy")),
            "extra_chunks": len(added),
            "seed": seed,
            "audited_at": now(),
            "before": before,
        },
    }


def audit_plan(store: EvalStore) -> dict | None:
    """The saved audit sample (audit.json), or None if no audit has been started."""
    path = store.directory / AUDIT
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def audit_summary(records: Iterable[dict], plan: dict | None = None) -> dict:
    """Counts over audited records, each with a 95% Wilson interval for its share.
    ``plan`` is audit.json (how many were picked, with which seed)."""
    from fidel.eval.significance import wilson_interval

    audited = [r for r in records if r.get("audited")]
    n = len(audited)
    counts = {o: sum(r["audit"]["outcome"] == o for r in audited) for o in AUDIT_OUTCOMES}
    counts["too_easy"] = sum(bool(r["audit"]["too_easy"]) for r in audited)
    counts["extra_chunks"] = sum(r["audit"]["extra_chunks"] > 0 for r in audited)
    return {
        "planned": plan["n"] if plan else None,
        "seed": plan["seed"] if plan else None,
        "audited": n,
        "counts": {
            k: {"count": c, "share": c / n if n else None, "wilson95": wilson_interval(c, n)}
            for k, c in counts.items()
        },
    }
