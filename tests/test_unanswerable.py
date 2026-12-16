import json

import pytest

from fidel.evalset import unanswerable as U
from fidel.llm import LLMClient, LLMError


class Fake:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model, prompt, config):
        self.calls.append((prompt, config))
        return json.dumps(self.replies.pop(0))


def client(replies, tmp_path):
    fake = Fake(replies)
    return LLMClient("m", fake, cache_dir=tmp_path, sleep=lambda s: None), fake


def test_written_candidates_are_well_formed():
    assert U.validate(U.CANDIDATES) == []
    for kind in U.KINDS:
        assert sum(c["kind"] == kind for c in U.CANDIDATES) >= U.KEEP_PER_KIND


@pytest.mark.parametrize(
    ("candidate", "problem"),
    [
        ({"kind": "after_dump", "question": "ሀ?", "event_date": "2026-11"}, "not after"),
        ({"kind": "after_dump", "question": "ሀ?", "event_date": "2026-12"}, "not after"),
        ({"kind": "nonexistent", "question": "ሀ?"}, "invented name"),
        ({"kind": "near_miss", "question": "ሀ?", "page_id": 1}, "known_answer"),
        ({"kind": "other", "question": "ሀ?"}, "unknown kind"),
        ({"kind": "nonexistent", "question": "ሀ", "invented_name": "x"}, "missing '?'"),
    ],
)
def test_validate_catches_problems(candidate, problem):
    assert any(problem in p for p in U.validate([candidate]))


def test_check_reads_numbered_passages(tmp_path):
    c, fake = client([{"reason": "Not stated.", "answered": False, "passages": []}], tmp_path)
    out = U.check(c, "ጥያቄ?", [{"title": "ሀ", "text": "ጽሑፍ"}, {"title": "ለ", "text": "ሌላ"}])
    assert out == {"answered": False, "passages": [], "reason": "Not stated."}
    assert "[2] ለ\nሌላ" in fake.calls[0][0] and fake.calls[0][1]["temperature"] == 0


def test_check_needs_a_flag(tmp_path):
    c, _ = client([{"reason": "?"}], tmp_path)
    with pytest.raises(LLMError):
        U.check(c, "q", [])


def test_keep_first_unanswered_per_kind():
    cands = [
        {"kind": "after_dump", "check": {"answered": a}, "question": str(i)}
        for i, a in enumerate([False, True, False, False])
    ] + [{"kind": "nonexistent", "check": {"answered": False}, "question": "n"}]
    kept = U.keep_first(cands, per_kind=2)
    assert [c["question"] for c in kept] == ["0", "2", "n"]
