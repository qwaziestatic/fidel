import pytest

from fidel import answer as A
from fidel.llm import LLMClient, Reply
from fidel.retrieval.search import SearchResult


def results(n=3):
    return [
        SearchResult(
            f"{i}-0", f"ርዕስ {i}", f"https://am.wikipedia.org/wiki/{i}", f"ጽሑፍ {i}", 1.0 / i
        )
        for i in range(1, n + 1)
    ]


class Fake:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def __call__(self, model, prompt, config):
        self.calls.append((prompt, config))
        return Reply(self.reply, {"prompt_tokens": 50, "output_tokens": 7})


def client(reply, tmp_path):
    fake = Fake(reply)
    return LLMClient("writer-1", fake, cache_dir=tmp_path, sleep=lambda s: None), fake


def test_prompt_numbers_passages_and_keeps_rules(tmp_path):
    c, fake = client("ዓባይ ከጣና ይነሳል [1]።", tmp_path)
    ans = A.answer_from("ዓባይ የት ይጀምራል?", results(), c)
    prompt, config = fake.calls[0]
    assert "[1] ርዕስ 1\nጽሑፍ 1" in prompt and "[3] ርዕስ 3" in prompt
    assert prompt.endswith("ጥያቄ (question): ዓባይ የት ይጀምራል?")
    assert config["temperature"] == 0 and A.REFUSAL in config["system"]
    assert "ONLY" in config["system"] and "[1][2]" in config["system"]
    assert ans.kind == "answer" and ans.model == "writer-1" and ans.prompt_version == 1
    assert ans.citations == [
        {"n": 1, "chunk_id": "1-0", "title": "ርዕስ 1", "url": "https://am.wikipedia.org/wiki/1"}
    ]
    assert ans.tokens == {"prompt_tokens": 50, "output_tokens": 7}
    assert ans.latency["generation_s"] is not None and not ans.cached


def test_invalid_citations_removed_and_listed():
    check = A.check_citations("ሀ [1][7]። ለ [2, 9] ሐ [0]።", 3)
    assert check.text == "ሀ [1]። ለ [2] ሐ።"
    assert check.valid == [1, 2] and check.invalid == [7, 9, 0]
    assert check.n_markers == 5 and check.n_invalid_markers == 3


def test_citation_list_forms():
    check = A.check_citations("ሀ [1،2] ለ [3፣1] ሐ [ 2 ]", 3)
    assert check.text == "ሀ [1][2] ለ [3][1] ሐ [2]"
    assert check.valid == [1, 2, 3] and check.n_markers == 5 and not check.invalid


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        ("በምንጮቹ ውስጥ መልስ አላገኘሁም", "refusal"),
        ("በምንጮቹ  ውስጥ መልስ አላገኘሁም።", "refusal"),
        ("በምንጮቹ፡ውስጥ፡መልስ፡አላገኘሁም፡፡", "refusal"),  # wordspace and old full stop
        ("ይቅርታ፣ በምንጮቹ ውስጥ መልስ አላገኘሁም።", "refusal"),
        ("በምንጮቹ ውስጥ መልስ አላገኘሁም። ግን ዓባይ ከጣና ይነሳል [1]።", "refusal+answer"),
        ("በምንጮቹ ውስጥ መልስ አላገኘሁም። ይሁን እንጂ ወንዙ ከጣና ሐይቅ እንደሚነሳ ይታወቃል።", "refusal+answer"),
        ("በምንጮቹ ውስጥ መልስ አላገኘሁም [1].", "refusal"),  # a citation alone is no answer
        ("ዓባይ ከጣና ይነሳል [1]። በምንጮቹ ውስጥ መልስ አላገኘሁም።", "refusal+answer"),
        ("ዓባይ ከጣና ይነሳል [1]።", "answer"),
        ("ዓባይ ከጣና ይነሳል።", "answer"),
    ],
)
def test_refusal_detection(reply, kind):
    n_valid = len(A.check_citations(reply, 3).valid)
    assert A.classify(A.check_citations(reply, 3).text, n_valid) == kind


def test_refusal_found_after_homophone_folding():
    # ሐ/ሀ/ኀ and ሠ/ሰ variants fold together in BM25 normalization.
    assert A.classify("በምንጮቹ ውሥጥ መልሥ አላገኘሁም", 0) == "refusal"


def test_no_passages_refuses_without_a_request(tmp_path):
    c, fake = client("never", tmp_path)
    ans = A.answer_from("ጥያቄ?", [], c)
    assert ans.kind == "refusal" and ans.text == A.REFUSAL and not fake.calls


def test_second_ask_comes_from_cache(tmp_path):
    c, fake = client("መልስ [2]።", tmp_path)
    A.answer_from("ጥያቄ?", results(), c)
    again = A.answer_from("ጥያቄ?", results(), c)
    assert len(fake.calls) == 1 and again.cached and again.cited_chunk_ids == ["2-0"]


def test_to_dict_drops_passage_text(tmp_path):
    c, _ = client("መልስ [1]።", tmp_path)
    d = A.answer_from("ጥያቄ?", results(), c).to_dict()
    assert "text" not in d["passages"][0] and d["passages"][0]["chunk_id"] == "1-0"


def test_render_lists_sources_and_removed_citations(tmp_path):
    c, _ = client("መልስ [1][9]።", tmp_path)
    out = A.render(A.answer_from("ጥያቄ?", results(), c))
    assert "[1] ርዕስ 1: https://am.wikipedia.org/wiki/1" in out
    assert "Removed citations to passages that were not given: [9]" in out


def test_ask_uses_searcher_top_k(tmp_path):
    class Searcher:
        def search(self, query, k, mode):
            self.args = (query, k, mode)
            return results(k)

    s = Searcher()
    c, _ = client("መልስ [1]።", tmp_path)
    ans = A.ask("ጥያቄ?", searcher=s, client=c)
    assert s.args == ("ጥያቄ?", 5, "hybrid") and len(ans.passages) == 5
    assert ans.latency["retrieval_s"] is not None


def test_prompt_versions_differ_only_by_the_new_rules(tmp_path):
    assert set(A.PROMPTS) >= {1, 2} and A.DEFAULT_PROMPT_VERSION in A.PROMPTS
    v1, v2 = A.PROMPTS[1], A.PROMPTS[2]
    assert "End every sentence with at least one citation" in v2
    assert "Ethiopic script only" in v2 and "Ethiopic script only" not in v1
    for rule in ("ONLY the numbered passages", "one to three sentences", A.REFUSAL):
        assert rule in v1 and rule in v2
    c, fake = client("መልስ [1]።", tmp_path)
    ans = A.answer_from("ጥያቄ?", results(), c, prompt_version=2)
    assert fake.calls[0][1]["system"] == v2 and ans.prompt_version == 2
    A.answer_from("ጥያቄ?", results(), c, prompt_version=1)
    assert len(fake.calls) == 2  # each version is its own cached request


@pytest.mark.parametrize(
    ("text", "foreign"),
    [
        ("ዓባይ ከጣና ይነሳል [1]።", []),
        ("BBC በ2007 «ሽልማት» ሰጠ – ዶ/ር ሀ (Paris) 50% … [2]።", []),
        ("ጉዳዩ በማवाल ይፈጸማል።", ["व", "ा", "ल"]),
        ("ሀገሩ 芬 ነው。", ["芬", "。"]),
        ("ÞÞ ሀ", ["Þ"]),
    ],
)
def test_foreign_script_flagged_not_removed(tmp_path, text, foreign):
    assert A.foreign_characters(text) == foreign
    c, _ = client(text, tmp_path)
    ans = A.answer_from("ጥያቄ?", results(), c)
    assert ans.foreign_chars == foreign and ans.text == text.strip()
