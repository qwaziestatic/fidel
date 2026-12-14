import pytest

from fidel.evalset import drafting
from fidel.evalset.store import (
    SPLIT_SEED,
    EvalStore,
    append_jsonl,
    build_record,
    ensure_step4_items,
    group_of,
    overlap,
    overlap_band,
    page_of,
    split_for,
)
from fidel.llm import LLMClient, LLMError

TEXT = "አዲስ አበባ\nአዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት። በ1879 ተመሠረተች።"
INFO = {"title": "አዲስ አበባ", "url": "https://am.wikipedia.org/wiki/x", "topic": "geography"}
DRAFT = {
    "id": "draft-1547-0",
    "chunk_id": "1547-0",
    "question": "የኢትዮጵያ ዋና ከተማ ማን ናት?",
    "answer": "አዲስ አበባ",
    "model": "m-1",
}


def record(**kw):
    args = dict(
        item_id="draft-1547-0",
        origin="llm_draft",
        status="accepted",
        question=DRAFT["question"],
        answer=DRAFT["answer"],
        chunk_id="1547-0",
        chunk_text=TEXT,
        info=INFO,
        draft=DRAFT,
    )
    return build_record(**(args | kw))


def test_split_is_fixed_and_about_thirty_percent():
    assert split_for("own-1") == split_for("own-1")
    assert split_for("own-1", seed=SPLIT_SEED) in ("dev", "test")
    share = sum(split_for(f"q-{i}") == "dev" for i in range(4000)) / 4000
    assert 0.27 < share < 0.33
    assert any(split_for(f"q-{i}", seed=1) != split_for(f"q-{i}") for i in range(20))


def test_overlap_after_normalization():
    assert overlap("የኢትዮጵያ ዋና ከተማ", TEXT) == 1.0
    # ሐ and ሀ fold to one letter, so a spelling variant still counts as the same word
    assert overlap("ኢትዮጵያ ሐገር", "ኢትዮጵያ ሀገር") == 1.0
    assert overlap("ዋና ከተማ ማን ናት?", TEXT) == pytest.approx(3 / 4)
    assert overlap("", TEXT) == 0.0


@pytest.mark.parametrize(
    ("value", "band"),
    [(0.0, "0.00-0.25"), (0.25, "0.25-0.50"), (0.74, "0.50-0.75"), (1.0, "0.75-1.00")],
)
def test_overlap_bands(value, band):
    assert overlap_band(value) == band


def test_record_fields():
    r = record()
    assert r["edited"] is False and r["split"] == split_for("draft-1547-0")
    assert r["split_seed"] == SPLIT_SEED and r["page_id"] == 1547 and r["topic"] == "geography"
    assert r["relevant_chunk_ids"] == ["1547-0"] and r["draft_question"] == DRAFT["question"]
    assert group_of(r) == "unedited draft"


def test_edit_extra_chunks_and_reject():
    r = record(answer="አዲስ አበባ።", relevant_chunk_ids=["9-1", "1547-0", "9-1"])
    assert r["edited"] is True and group_of(r) == "edited draft"
    assert r["relevant_chunk_ids"] == ["1547-0", "9-1"]
    rejected = record(status="rejected")
    assert "split" not in rejected
    with pytest.raises(ValueError):
        record(question="  ")
    with pytest.raises(ValueError):
        record(status="draft")


def test_split_kept_from_previous_record():
    previous = {"split": "dev", "split_seed": 7}
    r = record(previous=previous)
    assert (r["split"], r["split_seed"]) == ("dev", 7)


def test_page_of():
    assert page_of("12569-10") == 12569


def test_store_round_trip(tmp_path):
    store = EvalStore(tmp_path)
    for i in range(3):
        append_jsonl(store.drafts_path, DRAFT | {"id": f"draft-{i}-0", "chunk_id": f"{i}-0"})
    assert store.next_draft()["id"] == "draft-0-0"
    store.save(record(item_id="draft-0-0"))
    store.save(record(item_id="draft-1-0", status="rejected"))
    assert store.next_draft()["id"] == "draft-2-0"
    store.save(record(item_id="draft-0-0", too_easy=True))  # replaces, does not duplicate
    assert len(store.reviewed()) == 2
    own = build_record(
        item_id=store.next_own_id(),
        origin="user",
        status="accepted",
        question="ጥያቄ?",
        answer="",
        chunk_id="5-0",
        chunk_text="ጥያቄ",
        info={},
    )
    store.save(own)
    assert own["id"] == "own-1" and store.next_own_id() == "own-2"
    assert group_of(own) == "written by reviewer"
    s = store.summary()
    assert (s["drafts"], s["drafts_left"], s["accepted"], s["rejected"]) == (3, 1, 2, 1)
    assert (s["own"], s["too_easy"], s["dev"] + s["test"]) == (1, 1, 2)


def test_step4_item_added_once(tmp_path):
    store = EvalStore(tmp_path)
    assert ensure_step4_items(store, lambda c: TEXT, lambda c: INFO) == ["step4-1"]
    assert ensure_step4_items(store, lambda c: TEXT, lambda c: INFO) == []
    [r] = store.reviewed()
    assert r["origin"] == "step4_check" and r["status"] == "accepted"
    assert r["chunk_id"] == "1547-0" and r["question"] == "የኢትዮጵያ ዋና ከተማ"
    assert group_of(r) == "step 4 check" and "Step 4" in r["note"]


def test_drafting_parses_and_caches(tmp_path):
    replies = ['{"question": " አዲስ አበባ መቼ ተመሠረተች? ", "answer": "በ1879"}']
    client = LLMClient("m-1", lambda m, p, c: replies.pop(0), cache_dir=tmp_path)
    assert not drafting.is_cached(client, "አዲስ አበባ", TEXT)
    out = drafting.draft(client, "አዲስ አበባ", TEXT)
    assert out == {"question": "አዲስ አበባ መቼ ተመሠረተች?", "answer": "በ1879"}
    assert drafting.is_cached(client, "አዲስ አበባ", TEXT)
    assert drafting.draft(client, "አዲስ አበባ", TEXT) == out  # no second reply needed


def test_drafting_rejects_incomplete_reply(tmp_path):
    client = LLMClient("m-1", lambda m, p, c: '{"question": "ምን?"}', cache_dir=None)
    with pytest.raises(LLMError):
        drafting.draft(client, "t", TEXT)
