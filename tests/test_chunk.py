"""Chunking articles into passages (src/fidel/ingest/chunk.py)."""

from fidel.ingest.chunk import (
    MAX_WORDS,
    MIN_WORDS,
    chunk_article,
    clean,
    count_words,
    sentences,
    split_passages,
)


def sentence(n: int, word: str = "ቃል") -> str:
    return " ".join([word] * (n - 1) + [word + "።"])


def test_count_words_uses_space_and_ethiopic_wordspace():
    assert count_words("ሀ ለ መ") == 3
    assert count_words("ኢየሱስም፡እነዚህን፡ቃሎች፡ዅሉ፡በፈጸመ፡ጊዜ፥") == 6
    assert count_words("  ") == 0


def test_sentences_split_on_double_wordspace_without_changing_text():
    assert sentences("ሀ ለ፡፡ መ ሰ። ቀ?") == ["ሀ ለ፡፡", "መ ሰ።", "ቀ?"]
    assert sentences("ሀ ለ:: መ") == ["ሀ ለ::", "መ"]


def test_clean_is_nfc_and_whitespace_only():
    assert clean("ሐ  ኀ\n ሠ ፡ ዐ") == "ሐ ኀ ሠ ፡ ዐ"  # no folding, ፡ kept


def test_passages_stay_within_limits_on_sentence_boundaries():
    text = "\n\n".join(" ".join(sentence(40) for _ in range(3)) for _ in range(10))
    passages = split_passages(text)
    assert len(passages) > 1
    for p in passages:
        assert MIN_WORDS <= count_words(p) <= MAX_WORDS
        assert p.endswith("።")


def test_short_article_is_one_passage():
    assert split_passages("ሀ ለ። መ ሰ።") == ["ሀ ለ። መ ሰ።"]


def test_long_sentence_is_cut_into_word_windows():
    passages = split_passages(sentence(700))
    assert [count_words(p) for p in passages] == [300, 300, 100]


def test_short_last_passage_is_merged_when_it_fits():
    text = sentence(200) + "\n\n" + sentence(60)
    assert [count_words(p) for p in split_passages(text)] == [260]
    text = sentence(280) + "\n\n" + sentence(60)
    assert [count_words(p) for p in split_passages(text)] == [280, 60]


def test_wordspace_text_is_not_one_giant_word():
    verse = "፡".join(["ቃል"] * 50) + "።"
    passages = split_passages(" ".join([verse] * 20))
    assert all(count_words(p) <= MAX_WORDS for p in passages)
    assert len(passages) >= 4


def test_chunks_have_stable_ids_title_and_url():
    text = "\n\n".join(sentence(160) for _ in range(3))
    chunks = chunk_article(42, "አዲስ  አበባ", "https://am.wikipedia.org/wiki/x", text)
    assert [c.chunk_id for c in chunks] == ["42-0", "42-1", "42-2"]
    assert all(c.text.startswith("አዲስ አበባ\n") for c in chunks)
    assert all(c.url == "https://am.wikipedia.org/wiki/x" for c in chunks)
    assert chunks[0].n_words == count_words(chunks[0].text)
    assert chunk_article(42, "አዲስ አበባ", "u", text)[1].text == chunks[1].text


def test_chunk_text_is_not_homophone_folded():
    (chunk,) = chunk_article(1, "ሐረር", "u", "ሐረር በሐረሪ ክልል ትገኛለች።")
    assert chunk.text == "ሐረር\nሐረር በሐረሪ ክልል ትገኛለች።"


# A stand-in tokenizer: 2 special tokens plus 2 tokens per word (whitespace or ፡ separated).
def fake_tokens(text: str) -> int:
    return 2 + 2 * count_words(text)


def test_token_cap_ends_passages_before_the_word_limit():
    text = "\n\n".join(" ".join(sentence(40) for _ in range(3)) for _ in range(10))
    chunks = chunk_article(7, "ርዕስ", "u", text, count_tokens=fake_tokens, max_tokens=200)
    assert len(chunks) > len(chunk_article(7, "ርዕስ", "u", text))  # the cap binds
    for c in chunks:
        assert fake_tokens(c.text) <= 200  # title included
        assert c.text.endswith("።")  # still on sentence boundaries


def test_sentence_longer_than_the_cap_is_cut_into_token_bounded_pieces():
    chunks = chunk_article(7, "ርዕስ", "u", sentence(250), count_tokens=fake_tokens, max_tokens=101)
    # title (1 word) + 48 words = 2 + 2 * 49 = 100 tokens per chunk; 250 words -> 6 chunks
    assert [count_words(c.text) - 1 for c in chunks] == [48, 48, 48, 48, 48, 10]
    assert all(fake_tokens(c.text) <= 101 for c in chunks)
    assert " ".join(c.text.split("\n", 1)[1] for c in chunks) == sentence(250)


def test_token_cap_with_wordspace_text_keeps_separators():
    verse = "፡".join(["ቃል"] * 120) + "።"
    chunks = chunk_article(7, "ወንጌል", "u", verse, count_tokens=fake_tokens, max_tokens=100)
    assert all(fake_tokens(c.text) <= 100 for c in chunks)
    assert "".join(c.text.split("\n", 1)[1] for c in chunks).replace(" ", "") == verse


def test_short_last_passage_is_not_merged_past_the_cap():
    text = sentence(60) + "\n\n" + sentence(20)
    assert len(chunk_article(1, "ሀ", "u", text)) == 1
    chunks = chunk_article(1, "ሀ", "u", text, count_tokens=fake_tokens, max_tokens=150)
    assert [count_words(c.text) for c in chunks] == [61, 21]


def test_no_counter_means_no_token_cap():
    long = sentence(300)
    assert len(chunk_article(1, "ሀ", "u", long)) == 1
