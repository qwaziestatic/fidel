import json

from fidel.evalset import topics
from fidel.evalset.sample import stratified_sample
from fidel.evalset.topics import category_topic, topic_of
from fidel.ingest.wiki import categories


def test_categories_from_wikitext():
    text = (
        "ጽሑፍ [[መደብ:የኢትዮጵያ ከተሞች]] [[Category:Cities|sort]]\n"
        "[[መደብ: የኢትዮጵያ_ከተሞች ]] [[መደብ:{{PAGENAME}}]] [[ስዕል:x.jpg]]"
    )
    assert categories(text) == ["የኢትዮጵያ ከተሞች", "Cities"]


def test_category_topics():
    assert category_topic("የኢትዮጵያ ከተሞች") == "geography"
    assert category_topic("የሁለተኛው ጨለማ ዘመን ፈርዖኖች") == "history"  # fused plural stem
    assert category_topic("የአሜሪካ ፊልሞች") == "culture"
    assert category_topic("ኡራጓያዊ እግር ኳስ ተጫዋቾች") == "sport"  # sport before people
    assert category_topic("የኢትዮጵያ ዘፋኞች") == "people"
    assert category_topic("ዕለታት") is None


def test_topic_votes_and_ties():
    assert topic_of([]) == "other"
    assert topic_of(["ዕለታት"]) == "other"
    assert topic_of(["የኢትዮጵያ ከተሞች", "ኦሮሚያ ክልል", "የኢትዮጵያ ታሪክ"]) == "geography"
    # one vote each: the earlier topic in TOPICS wins
    assert topic_of(["የኢትዮጵያ ታሪክ", "ክርስትና"]) == "religion"


def test_categories_cache(tmp_path, monkeypatch):
    calls = []

    def fake(dump, ids):
        calls.append(ids)
        return {1: ["ክርስትና"]}

    monkeypatch.setattr(topics, "page_categories", fake)
    cache = tmp_path / "categories.json"
    data = topics.load_or_build_categories(cache, tmp_path / "dump", {1, 2})
    assert data == {1: ["ክርስትና"], 2: []}
    assert topics.load_or_build_categories(cache, tmp_path / "dump", {1, 2}) == data
    assert len(calls) == 1
    assert topics.topic_map(cache) == {1: "religion", 2: "other"}
    assert json.loads(cache.read_text(encoding="utf-8"))["2"] == []
    assert topics.topic_map(tmp_path / "missing.json") == {}


def _chunks(spec):
    """spec: {topic: number of articles}, two chunks per article."""
    chunks, topic_of_page, page = [], {}, 0
    for topic, n in spec.items():
        for _ in range(n):
            page += 1
            topic_of_page[page] = topic
            chunks += [(f"{page}-0", page), (f"{page}-1", page)]
    return chunks, topic_of_page


def test_sample_is_seeded_balanced_and_one_per_article():
    chunks, t = _chunks({topic: 30 for topic in topics.TOPICS})
    a = stratified_sample(chunks, t, n=40, seed=1)
    assert a == stratified_sample(chunks, t, n=40, seed=1)
    assert a != stratified_sample(chunks, t, n=40, seed=2)
    assert len(a) == 40 and len({p["page_id"] for p in a}) == 40
    counts = {topic: sum(p["topic"] == topic for p in a) for topic in topics.TOPICS}
    assert set(counts.values()) == {5}
    assert all(p["chunk_id"].startswith(f"{p['page_id']}-") for p in a)


def test_small_topic_leaves_its_share_to_others():
    chunks, t = _chunks({"sport": 2, "history": 50, "science": 50})
    picks = stratified_sample(chunks, t, n=20, seed=0)
    counts = {
        topic: sum(p["topic"] == topic for p in picks) for topic in ("sport", "history", "science")
    }
    assert counts == {"sport": 2, "history": 9, "science": 9}


def test_sample_smaller_than_requested_when_articles_run_out():
    chunks, t = _chunks({"sport": 3})
    assert len(stratified_sample(chunks, t, n=10)) == 3
