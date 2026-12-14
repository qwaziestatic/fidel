import pytest
from fastapi.testclient import TestClient

from fidel.evalset.review_app import create_app
from fidel.evalset.store import EvalStore, append_jsonl

CHUNKS = {
    "1-0": {
        "chunk_id": "1-0",
        "title": "ሀ",
        "url": "u1",
        "text": "ጎንደር የአፄ ፋሲል ከተማ ናት።",
        "topic": "geography",
        "n_words": 5,
    },
    "2-0": {
        "chunk_id": "2-0",
        "title": "ለ",
        "url": "u2",
        "text": "ፋሲል ግንብ በጎንደር ይገኛል።",
        "topic": "history",
        "n_words": 4,
    },
    "3-1": {
        "chunk_id": "3-1",
        "title": "ሐ",
        "url": "u3",
        "text": "ሌላ ጽሑፍ።",
        "topic": "other",
        "n_words": 2,
    },
}


def rows(ids):
    return {c: CHUNKS[c] for c in ids if c in CHUNKS}


def search(query, k):
    return [dict(CHUNKS[c], score=1.0) for c in ("2-0", "3-1")][:k]


@pytest.fixture
def app(tmp_path):
    store = EvalStore(tmp_path)
    for cid in ("1-0", "2-0"):
        append_jsonl(
            store.drafts_path,
            {
                "id": f"draft-{cid}",
                "chunk_id": cid,
                "topic": "x",
                "question": "ፋሲል ግንብ የት ነው?",
                "answer": "ጎንደር",
                "model": "m-1",
                "status": "draft",
            },
        )
    return TestClient(create_app(store, rows, search)), store


def test_page_and_next(app):
    client, _ = app
    assert "Fidel review" in client.get("/").text
    assert client.get("/api/next").json() == {"id": "draft-1-0"}
    item = client.get("/api/item/draft-1-0").json()
    assert item["chunk"]["text"] == CHUNKS["1-0"]["text"] and item["record"] is None
    assert item["draft"]["question"] == "ፋሲል ግንብ የት ነው?"
    assert client.get("/api/item/nope").status_code == 404


def test_accept_with_edit_and_extra_chunk(app):
    client, store = app
    r = client.post(
        "/api/review",
        json={
            "id": "draft-1-0",
            "status": "accepted",
            "question": "የፋሲል ግንብ የት ይገኛል?",
            "answer": "ጎንደር",
            "too_easy": True,
            "relevant_chunk_ids": ["2-0"],
            "chunk_id": "3-1",
        },
    ).json()  # a draft's gold chunk cannot be moved
    assert r["edited"] is True and r["too_easy"] is True and r["split"] in ("dev", "test")
    assert r["chunk_id"] == "1-0" and r["relevant_chunk_ids"] == ["1-0", "2-0"]
    assert r["draft_question"] == "ፋሲል ግንብ የት ነው?" and r["reviewed_at"]
    assert client.get("/api/next").json() == {"id": "draft-2-0"}
    item = client.get("/api/item/draft-1-0").json()
    assert [c["chunk_id"] for c in item["relevant"]] == ["2-0"]
    assert store.summary()["accepted"] == 1


def test_reject_and_validation(app):
    client, store = app
    ok = client.post(
        "/api/review", json={"id": "draft-2-0", "status": "rejected", "question": "x", "answer": ""}
    )
    assert ok.json()["status"] == "rejected" and "split" not in ok.json()
    bad = client.post("/api/review", json={"id": "draft-1-0", "status": "maybe", "question": "x"})
    assert bad.status_code == 422
    unknown = client.post(
        "/api/review",
        json={
            "id": "draft-1-0",
            "status": "accepted",
            "question": "x",
            "relevant_chunk_ids": ["9-9"],
        },
    )
    assert unknown.status_code == 404
    empty = client.post(
        "/api/review", json={"id": "draft-1-0", "status": "accepted", "question": " "}
    )
    assert empty.status_code == 422
    assert (
        client.post(
            "/api/review", json={"id": "own-9", "status": "accepted", "question": "x"}
        ).status_code
        == 404
    )
    assert len(store.reviewed()) == 1


def test_own_question_and_changing_its_gold(app):
    client, _ = app
    r = client.post(
        "/api/own", json={"question": "ፋሲል ግንብ የት ነው?", "answer": "ጎንደር", "chunk_id": "2-0"}
    ).json()
    assert r["id"] == "own-1" and r["origin"] == "user" and r["status"] == "accepted"
    assert r["overlap"] > 0
    r2 = client.post(
        "/api/review",
        json={
            "id": "own-1",
            "status": "accepted",
            "question": r["question"],
            "answer": "ጎንደር",
            "chunk_id": "1-0",
        },
    ).json()
    assert r2["chunk_id"] == "1-0" and r2["split"] == r["split"]
    assert client.post("/api/own", json={"question": "q", "chunk_id": "9-9"}).status_code == 404
    listing = client.get("/api/items").json()
    assert [i["id"] for i in listing] == ["draft-1-0", "draft-2-0", "own-1"]
    assert listing[2]["status"] == "accepted" and listing[0]["status"] == "draft"


def test_search_and_chunk(app):
    client, _ = app
    assert [r["chunk_id"] for r in client.get("/api/search?q=ፋሲል").json()] == ["2-0", "3-1"]
    assert client.get("/api/search?q=%20").json() == []
    assert client.get("/api/chunk/3-1").json()["title"] == "ሐ"
