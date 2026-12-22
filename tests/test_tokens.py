"""Token-cost aggregation with fake tokenizers and a fake API: no network."""

from __future__ import annotations

import json

import pytest

from fidel.eval import tokens as tk

# Two Ethiopic letters per Amharic "word", so byte and char counts are easy to check by hand.
AMH = ["ሰላም ነው", "ቤት", "ሀገር ትልቅ ናት"]
ENG = ["hello there", "house", "the country is big"]


def rows(texts, ids=None):
    return [{"id": i, "text": t} for i, t in zip(ids or range(len(texts)), texts, strict=True)]


def pairs():
    return tk.align_pairs(rows(AMH), rows(ENG))


def words(text: str) -> int:  # fake tokenizer 1: one token per word
    return len(text.split())


def chars(text: str) -> int:  # fake tokenizer 2: one token per non-space character
    return len(text.replace(" ", ""))


# --------------------------------------------------------------------------- alignment


def test_align_joins_on_id_not_position():
    amh = rows(AMH, ids=[2, 0, 1])
    eng = rows(ENG, ids=[1, 2, 0])
    got = tk.align_pairs(amh, eng)
    assert [p.id for p in got] == [0, 1, 2]
    assert got[0] == tk.Pair(0, AMH[1], ENG[2])


def test_align_rejects_missing_ids():
    with pytest.raises(ValueError, match="1 only in Amharic, 0 only in English"):
        tk.align_pairs(rows(AMH), rows(ENG[:2]))


def test_align_rejects_duplicates_and_empty_text():
    with pytest.raises(ValueError, match="more than once"):
        tk.align_pairs(rows(AMH, ids=[0, 0, 1]), rows(ENG))
    with pytest.raises(ValueError, match="no text"):
        tk.align_pairs(rows(["ሰላም", " ", "ቤት"]), rows(ENG))


# --------------------------------------------------------------------------- statistics


def test_percentile_matches_linear_interpolation():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert tk.percentile(values, 50) == 5.5
    assert tk.percentile(values, 90) == pytest.approx(9.1)
    assert tk.percentile(values, 0) == 1 and tk.percentile(values, 100) == 10
    assert tk.percentile([7], 90) == 7
    with pytest.raises(ValueError):
        tk.percentile([], 50)


def test_summarize_ratios_with_fake_tokenizers():
    ps = pairs()
    amh = [words(p.amh) for p in ps]  # 2, 1, 3
    eng = [chars(p.eng) for p in ps]  # 10, 5, 15
    s = tk.summarize(ps, amh, eng)
    assert s["amh_tokens"] == 6 and s["eng_tokens"] == 30
    assert s["ratio_corpus"] == pytest.approx(0.2)  # total / total
    assert s["ratio_median"] == pytest.approx(0.2)  # each sentence is 0.2
    assert s["chars_per_token"]["amh"] == pytest.approx(sum(map(len, AMH)) / 6)
    assert s["chars_per_token"]["eng"] == pytest.approx(sum(map(len, ENG)) / 30)


def test_corpus_ratio_differs_from_median_of_ratios():
    ps = pairs()
    s = tk.summarize(ps, [1, 1, 10], [1, 2, 2])  # per sentence: 1.0, 0.5, 5.0
    assert s["ratio_median"] == 1.0
    assert s["ratio_corpus"] == pytest.approx(12 / 5)
    assert s["ratio_p90"] == pytest.approx(1.0 + (5.0 - 1.0) * 0.8)


def test_summarize_rejects_bad_counts():
    ps = pairs()
    with pytest.raises(ValueError):
        tk.summarize(ps, [1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="at least one token"):
        tk.summarize(ps, [1, 2, 3], [1, 0, 3])


def test_text_stats_counts_three_bytes_per_ethiopic_letter():
    am = tk.text_stats(["ሰላም"])
    assert am == {
        "sentences": 1,
        "chars": 3,
        "utf8_bytes": 9,
        "bytes_per_char": 3.0,
        "ethiopic_char_share": 1.0,
    }
    mixed = tk.text_stats(["ሰላም 1"])  # 3 letters, a space and a digit
    assert mixed["utf8_bytes"] == 11 and mixed["ethiopic_char_share"] == pytest.approx(3 / 5)
    assert tk.text_stats(["abc"])["bytes_per_char"] == 1.0


# --------------------------------------------------------------------------- API counter


class FakeApi:
    """Counts words plus a fixed overhead of 1, like Gemini's countTokens."""

    def __init__(self, fail_first: int = 0):
        self.calls: list[str] = []
        self.fail_first = fail_first

    def __call__(self, text: str) -> int:
        self.calls.append(text)
        if len(self.calls) <= self.fail_first:
            raise ConnectionError("dropped")
        return words(text) + 1


class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_counter_subtracts_overhead_and_caches_on_disk(tmp_path):
    api = FakeApi()
    counter = tk.CachedRemoteCounter("fake:model", api, tmp_path)
    assert counter.measure_overhead("") == 1
    assert counter("one two three") == 3
    assert counter("one two three") == 3
    assert api.calls == ["", "one two three"]
    assert counter.requests == 2 and counter.cache_hits == 1

    again = tk.CachedRemoteCounter("fake:model", FakeApi(), tmp_path)
    again.measure_overhead("")
    assert again("one two three") == 3
    assert again.requests == 0  # a re-run costs nothing


def test_counter_cache_is_per_model(tmp_path):
    tk.CachedRemoteCounter("fake:a", FakeApi(), tmp_path).raw("x")
    other = FakeApi()
    tk.CachedRemoteCounter("fake:b", other, tmp_path).raw("x")
    assert other.calls == ["x"]


def test_counter_overhead_with_known_probe(tmp_path):
    counter = tk.CachedRemoteCounter("fake:model", FakeApi(), tmp_path)
    assert counter.measure_overhead("a", probe_tokens=1) == 1


def test_counter_paces_requests(tmp_path):
    t = FakeTime()
    counter = tk.CachedRemoteCounter(
        "fake:model", FakeApi(), tmp_path, min_interval=0.5, sleep=t.sleep, clock=t.clock
    )
    for text in ("a", "b", "c"):
        counter.raw(text)
    assert t.slept == [0.5, 0.5]
    counter.raw("a")  # cached: no wait
    assert t.slept == [0.5, 0.5]


def test_counter_retries_then_gives_up(tmp_path):
    t = FakeTime()
    api = FakeApi(fail_first=2)
    counter = tk.CachedRemoteCounter(
        "fake:model",
        api,
        tmp_path,
        retry_delay=lambda exc, attempt: 1.0 if attempt < 5 else None,
        sleep=t.sleep,
        clock=t.clock,
    )
    assert counter.raw("one two") == 3
    assert counter.requests == 3 and t.slept == [1.0, 1.0]

    never = tk.CachedRemoteCounter("fake:other", FakeApi(fail_first=99), tmp_path)
    with pytest.raises(ConnectionError):
        never.raw("x")
    assert not list((tmp_path).rglob("*.tmp"))


def test_counter_cache_file_holds_no_text(tmp_path):
    tk.CachedRemoteCounter("fake:model", FakeApi(), tmp_path).raw("ሰላም ነው")
    (path,) = tmp_path.rglob("*.json")
    assert json.loads(path.read_text(encoding="utf-8")) == {"tokens": 3}


# --------------------------------------------------------------------------- /ask cost


PRICES = {"input_usd_per_1m": 0.30, "output_usd_per_1m": 2.50}


def test_ask_cost_uses_medians_and_keeps_english_part_fixed():
    cost = tk.ask_cost([1000, 2000, 3000], [10, 40, 20], ratio=2.0, english_fixed_tokens=400)
    assert cost["amharic"] == {"prompt_tokens": 2000, "output_tokens": 20}
    assert cost["english_estimate"] == {"prompt_tokens": 400 + 1600 / 2, "output_tokens": 10}
    assert "usd_per_ask" not in cost["amharic"]  # no price, tokens only


def test_ask_cost_money_only_with_a_price():
    cost = tk.ask_cost([2000], [20], ratio=2.0, english_fixed_tokens=0, prices=PRICES)
    assert cost["amharic"]["usd_per_ask"] == pytest.approx((2000 * 0.30 + 20 * 2.50) / 1e6)
    assert cost["english_estimate"]["usd_per_1000_asks"] == pytest.approx(
        (1000 * 0.30 + 10 * 2.50) / 1e3
    )


def test_ask_cost_rejects_bad_input():
    with pytest.raises(ValueError):
        tk.ask_cost([], [], 2.0, 0)
    with pytest.raises(ValueError, match="larger than the median"):
        tk.ask_cost([100], [1], 2.0, 500)


# --------------------------------------------------------------------------- pricing page

PAGE = """<html><body>
<h2>Gemini 9 Flash {#gemini-9-flash}</h2>
Standard &lt;table&gt;&lt;tr&gt;&lt;th&gt; Input price &lt;/th&gt;&lt;th&gt; Free of charge
&lt;/th&gt;&lt;th&gt; $9.00 (text) &lt;/th&gt;&lt;/tr&gt;
&lt;tr&gt;&lt;td&gt; Output price (including thinking tokens) &lt;/td&gt;&lt;td&gt; Free of
charge &lt;/td&gt;&lt;td&gt; $90.00 &lt;/td&gt;&lt;/tr&gt;&lt;/table&gt;
<h2>Gemini 3.5 Flash-Lite {#gemini-3.5-flash-lite}</h2>
<p>A cost-efficient model.</p> Standard &lt;table&gt; &lt;thead&gt; &lt;tr&gt; &lt;th&gt;
Feature &lt;/th&gt; &lt;th&gt; Free Tier &lt;/th&gt; &lt;th&gt; Paid Tier, per 1M tokens in USD
&lt;/th&gt; &lt;/tr&gt; &lt;/thead&gt; &lt;tbody&gt; &lt;tr&gt; &lt;th&gt; Input price &lt;/th&gt;
&lt;th&gt; Free of charge &lt;/th&gt; &lt;th&gt; $0.30 (text / image / video / audio) &lt;/th&gt;
&lt;/tr&gt; &lt;tr&gt; &lt;td&gt; Output price (including thinking tokens) &lt;/td&gt;
&lt;td&gt; Free of charge &lt;/td&gt; &lt;td&gt; $2.50 &lt;/td&gt; &lt;/tr&gt;
Batch &lt;tr&gt;&lt;th&gt; Input price &lt;/th&gt;&lt;th&gt; Not available &lt;/th&gt;
&lt;th&gt; $0.15 &lt;/th&gt;&lt;/tr&gt;
</body></html>"""


def test_parse_pricing_reads_the_right_models_standard_table():
    price = tk.parse_pricing(PAGE, "gemini-3.5-flash-lite")
    assert price["input_usd_per_1m"] == 0.30
    assert price["output_usd_per_1m"] == 2.50
    assert price["free_tier_input"] == "Free of charge"
    assert price["quoted"][0].startswith("Input price Free of charge $0.30")


def test_parse_pricing_missing_model_is_none():
    assert tk.parse_pricing(PAGE, "gemini-0-nano") is None
    assert tk.parse_pricing("<p>no tables</p>", "gemini-3.5-flash-lite") is None


# --------------------------------------------------------------------------- rendering


def fake_result(with_price: bool = True) -> dict:
    ps = pairs()

    def row(name, kind, amh_fn, eng_fn, **extra):
        return {
            "name": name,
            "kind": kind,
            "revision_short": "abc1234",
            "summary": tk.summarize(ps, [amh_fn(p.amh) for p in ps], [eng_fn(p.eng) for p in ps]),
            **extra,
        }

    tokenizers = [
        row("Chars", "huggingface", chars, words, unk={"amh": 0, "eng": 2}),
        row("Words", "gemini", words, words),
    ]
    cost = tk.ask_cost([2000], [20], 2.0, 400, PRICES if with_price else None)
    cost["source"] = {"file": "results/answers.json", "model": "m", "prompt_version": 1}
    if with_price:
        cost["price"] = {
            **PRICES,
            "model": "m",
            "url": "https://example.test/pricing",
            "final_url": "https://example.test/pricing",
            "fetched": "2026-12-22",
            "free_tier_input": "Free of charge",
            "free_tier_output": "Free of charge",
        }
    else:
        cost["price_missing"] = "not fetched"
    return {
        "meta": {
            "created": "2026-12-22",
            "commit": "abc1234",
            "dataset": {
                "repo": "openlanguagedata/flores_plus",
                "revision": "678db6d442be",
                "configs": ["amh_Ethi", "eng_Latn"],
                "split": "dev",
                "pairs": len(ps),
                "alignment": "ok",
            },
        },
        "languages": {
            "amh": tk.text_stats([p.amh for p in ps]),
            "eng": tk.text_stats([p.eng for p in ps]),
        },
        "tokenizers": tokenizers,
        "skipped": [{"name": "Claude count_tokens", "reason": "ANTHROPIC_API_KEY is not set"}],
        "ask_cost": cost,
        "notes": ["a note"],
    }


def test_render_markdown_has_table_paragraph_and_no_sentences():
    md = tk.render_markdown(fake_result())
    assert "| Tokenizer | Revision | Ratio median |" in md
    assert md.index("| Chars |") < md.index("| Words |")  # highest ratio first
    assert "## What this means" in md and "tokens.png" in md
    assert "Skipped Claude count_tokens: ANTHROPIC_API_KEY is not set." in md
    assert "$0.30 per 1M input" in md and "free tier" in md
    for sentence in AMH + ENG:
        assert sentence not in md


def test_paragraph_numbers_come_from_the_result():
    result = fake_result()
    text = tk.what_this_means(result)
    chars_ratio = result["tokenizers"][0]["summary"]["ratio_corpus"]
    assert f"{chars_ratio:.2f}x" in text
    assert "1.00x" in text  # the words tokenizer: same count on both sides
    assert "2,000 prompt + 20 output tokens" in text and "1,200 + 10 tokens" in text


def test_paragraph_makes_no_claim_beyond_the_tables():
    text = tk.what_this_means(fake_result())
    assert "the one /ask uses" in text and "billed" not in text
    assert "UTF-8 bytes on average here, against 1.00 for English." in text
    assert "falls back" not in text and "three tokens" not in text


def test_assumption_names_the_amharic_refusal_in_the_system_prompt():
    result = fake_result()
    result["ask_cost"]["system_prompt_amharic_tokens"] = 12
    md = tk.render_markdown(result)
    assert "already English" not in md
    assert "English apart from one Amharic sentence, the refusal (12 tokens)" in md


def test_paragraph_explains_a_ratio_below_one_from_the_table():
    result = fake_result()
    # "Words" is under 1 (6 vs 7 tokens) but cuts English no finer than "Chars": no "because".
    assert "Words is under 1: it packs" in tk.what_this_means(result)
    ps = pairs()
    result["tokenizers"].append(
        {
            "name": "Amharic-only",
            "kind": "huggingface",
            "revision_short": "x",
            "summary": tk.summarize(ps, [1] * 3, [chars(p.eng) for p in ps]),
        }
    )
    text = tk.what_this_means(result)
    s = result["tokenizers"][-1]["summary"]
    assert "Amharic-only is under 1: it cuts English into shorter pieces" in text
    assert f"({s['chars_per_token']['eng']:.2f} characters per token, against" in text


def test_render_without_price_reports_tokens_only():
    md = tk.render_markdown(fake_result(with_price=False))
    assert "No price: not fetched. Tokens only." in md
    assert "USD per ask" not in md and "$" not in tk.what_this_means(fake_result(False))


def test_plot_writes_a_png(tmp_path):
    out = tmp_path / "tokens.png"
    tk.plot_ratios(fake_result(), out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
