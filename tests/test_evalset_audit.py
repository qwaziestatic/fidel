import json

import pytest
from fastapi.testclient import TestClient

from fidel.evalset.review_app import create_app
from fidel.evalset.store import (
    AUDIT_SEED,
    EvalStore,
    append_jsonl,
    audit_fields,
    audit_plan,
    audit_sample,
    audit_summary,
    build_record,
)

TEXT = "ፋሲል ግንብ በጎንደር ይገኛል።"
CHUNKS = {
    f"{i}-0": {
        "chunk_id": f"{i}-0",
        "title": f"t{i}",
        "url": f"u{i}",
        "text": TEXT,
        "topic": "history",
        "n_words": 4,
    }
    for i in range(1, 13)
}


def rows(ids):
    return {c: CHUNKS[c] for c in ids if c in CHUNKS}


def accepted_store(tmp_path, n=12):
    """n drafts, all accepted unchanged in a first pass, plus one own question."""
    store = EvalStore(tmp_path)
    for i in range(1, n + 1):
        draft = {
            "id": f"draft-{i}-0",
            "chunk_id": f"{i}-0",
            "question": f"ጥያቄ {i}?",
            "answer": "ጎንደር",
            "model": "m-1",
            "status": "draft",
        }
        append_jsonl(store.drafts_path, draft)
        store.save(
            build_record(
                item_id=draft["id"],
                origin="llm_draft",
                status="accepted",
                question=draft["question"],
                answer=draft["answer"],
                chunk_id=draft["chunk_id"],
                chunk_text=TEXT,
                info=CHUNKS["1-0"],
                draft=draft,
            )
        )
    store.save(
        build_record(
            item_id="own-1",
            origin="user",
            status="accepted",
            question="q?",
            answer="",
            chunk_id="1-0",
            chunk_text=TEXT,
            info={},
        )
    )
    return store


def test_audit_sample_is_seeded_saved_and_reused(tmp_path):
    store = accepted_store(tmp_path)
    ids = audit_sample(store, 5)
    assert len(set(ids)) == 5 and all(i.startswith("draft-") for i in ids)  # drafts only
    plan = audit_plan(store)
    assert plan["seed"] == AUDIT_SEED and plan["pool_size"] == 12 and plan["ids"] == ids
    # Rejecting one does not change the pick: it is read back from audit.json.
    record = store.reviewed_by_id()[ids[0]] | {"status": "rejected"}
    store.save(record)
    assert audit_sample(store, 5) == ids
    # The same seed over the same pool picks the same drafts in a fresh directory.
    other = accepted_store(tmp_path / "again")
    assert audit_sample(other, 5) == ids
    with pytest.raises(ValueError):
        audit_sample(store, 6)
    with pytest.raises(ValueError):
        audit_sample(accepted_store(tmp_path / "small", n=3), 5)


def test_audit_fields_outcomes():
    before = {
        "status": "accepted",
        "question": "q?",
        "answer": "a",
        "too_easy": False,
        "relevant_chunk_ids": ["1-0"],
    }
    kept = audit_fields(before, before | {"too_easy": True, "relevant_chunk_ids": ["1-0", "2-0"]})
    assert kept["audited"] is True
    assert kept["audit"]["outcome"] == "kept" and kept["audit"]["too_easy"] is True
    assert kept["audit"]["extra_chunks"] == 1 and kept["audit"]["before"] == before
    edited = audit_fields(before, before | {"answer": "b"})
    assert edited["audit"]["outcome"] == "edited"
    rejected = audit_fields(before, before | {"status": "rejected"})
    assert rejected["audit"]["outcome"] == "rejected"
    # Re-auditing compares with the original snapshot, not the first audit's result.
    after_edit = before | {"answer": "b"} | edited
    again = audit_fields(after_edit, after_edit)
    assert again["audit"]["outcome"] == "edited" and again["audit"]["before"] == before


def test_audit_summary_with_wilson_intervals():
    records = [
        {"audited": True, "audit": {"outcome": o, "too_easy": e, "extra_chunks": x}}
        for o, e, x in [("kept", False, 0)] * 7 + [("edited", True, 1), ("rejected", False, 0)]
    ]
    records.append({"id": "not audited"})
    s = audit_summary(records, {"n": 30, "seed": 5})
    assert (s["planned"], s["seed"], s["audited"]) == (30, 5, 9)
    assert s["counts"]["kept"]["count"] == 7 and s["counts"]["too_easy"]["count"] == 1
    low, high = s["counts"]["rejected"]["wilson95"]
    assert 0 < low < 1 / 9 < high < 1
    empty = audit_summary([], None)
    assert empty["planned"] is None and empty["counts"]["kept"]["wilson95"] is None


def test_review_tool_in_audit_mode(tmp_path):
    store = accepted_store(tmp_path)
    ids = audit_sample(store, 3)
    untouched = {r["id"]: r for r in store.reviewed() if r["id"] not in ids}
    client = TestClient(create_app(store, rows, lambda q, k: [], audit_ids=ids))

    s = client.get("/api/summary").json()
    assert s["audit"] == {"n": 3, "done": 0, "seed": AUDIT_SEED}
    assert client.get("/api/next").json() == {"id": ids[0]}
    assert client.get(f"/api/next?after={ids[0]}").json() == {"id": ids[1]}  # skip
    item = client.get(f"/api/item/{ids[0]}").json()
    assert item["audit"] is True and item["record"]["status"] == "accepted"

    first = store.reviewed_by_id()[ids[0]]
    r = client.post(
        "/api/review",
        json={
            "id": ids[0],
            "status": "accepted",
            "question": first["question"] + " ደግሞ",
            "answer": first["answer"],
            "too_easy": True,
        },
    ).json()
    assert r["audited"] is True and r["audit"]["outcome"] == "edited"
    assert r["audit"]["before"]["question"] == first["question"] and r["split"] == first["split"]
    r = client.post(
        "/api/review", json={"id": ids[1], "status": "rejected", "question": "x", "answer": ""}
    ).json()
    assert r["audit"]["outcome"] == "rejected"
    assert client.get("/api/summary").json()["audit"]["done"] == 2
    assert client.get("/api/next").json() == {"id": ids[2]}

    # Records outside the audit are untouched.
    after = store.reviewed_by_id()
    assert all(after[i] == r for i, r in untouched.items())
    assert not any(after[i].get("audited") for i in untouched)


def test_audit_fields_survive_a_later_normal_save(tmp_path):
    store = accepted_store(tmp_path)
    ids = audit_sample(store, 2)
    audit_client = TestClient(create_app(store, rows, lambda q, k: [], audit_ids=ids))
    rec = store.reviewed_by_id()[ids[0]]
    audit_client.post(
        "/api/review",
        json={
            "id": ids[0],
            "status": "accepted",
            "question": rec["question"],
            "answer": rec["answer"],
        },
    )
    normal = TestClient(create_app(store, rows, lambda q, k: []))
    assert "audit" not in normal.get("/api/summary").json()
    r = normal.post(
        "/api/review",
        json={"id": ids[0], "status": "accepted", "question": rec["question"], "answer": "ሌላ"},
    ).json()
    assert r["audited"] is True and r["audit"]["outcome"] == "kept"  # the audit result stands
    assert json.loads(store.reviewed_path.read_text(encoding="utf-8").splitlines()[0])
