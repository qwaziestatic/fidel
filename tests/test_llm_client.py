import json
import random
from datetime import UTC, datetime

import httpx2
import pytest
from google.genai import errors

from fidel import settings
from fidel.llm import client as llm
from fidel.llm import providers
from fidel.llm.client import (
    LLMClient,
    LLMError,
    QuotaExhausted,
    Reply,
    UsageLedger,
    backoff_delay,
    is_daily_quota_error,
    next_reset,
    quota_day,
    server_retry_delay,
)

SECRET = "sk-test-not-a-real-key-123456"


def rate_limited(delay="7s"):
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]
    body = {
        "error": {
            "code": 429,
            "message": "quota",
            "status": "RESOURCE_EXHAUSTED",
            "details": details,
        }
    }
    return errors.ClientError(429, body)


def daily_quota_error():
    violation = {
        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        "quotaValue": "500",
    }
    body = {
        "error": {
            "code": 429,
            "message": "quota",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [violation]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "30s"},
            ],
        }
    }
    return errors.ClientError(429, body)


def cache_records(directory):
    return [f for f in directory.iterdir() if f.name != llm.USAGE_FILE]


class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model, prompt, config):
        self.calls.append((model, prompt, config))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make(transport, tmp_path, **kw):
    sleeps = []
    c = LLMClient("m-1", transport, cache_dir=tmp_path, sleep=sleeps.append, **kw)
    return c, sleeps


def test_cache_means_one_api_call_per_request(tmp_path):
    t = FakeTransport(['{"a": 1}'])
    c, _ = make(t, tmp_path)
    assert c.generate_json("p", system="s", schema={"type": "object"}) == {"a": 1}
    assert c.generate_json("p", system="s", schema={"type": "object"}) == {"a": 1}
    assert len(t.calls) == 1 and c.calls == 1 and c.cache_hits == 1
    # A fresh client over the same cache directory makes no call either.
    c2, _ = make(FakeTransport([]), tmp_path)
    assert c2.generate("p", system="s", schema={"type": "object"}) == '{"a": 1}'
    assert c2.calls == 0


def test_cache_key_covers_prompt_and_settings(tmp_path):
    t = FakeTransport(["one", "two", "three"])
    c, _ = make(t, tmp_path)
    c.generate("p")
    c.generate("p", temperature=0.1)
    c.generate("q")
    assert len(t.calls) == 3


def test_rate_limit_retried_with_server_delay(tmp_path):
    t = FakeTransport([rate_limited("7s"), "ok"])
    c, sleeps = make(t, tmp_path)
    assert c.generate("p") == "ok"
    assert sleeps == [7.5]


def test_dropped_connection_and_server_error_retried_with_backoff(tmp_path):
    t = FakeTransport([httpx2.RemoteProtocolError("closed"), errors.ServerError(503, {}), "ok"])
    c, sleeps = make(t, tmp_path, base_delay=2.0)
    assert c.generate("p") == "ok"
    assert len(sleeps) == 2 and 2.5 <= sleeps[0] <= 3.0 and 4.5 <= sleeps[1] <= 5.5


def test_bad_model_or_key_fails_at_once(tmp_path):
    t = FakeTransport(
        [errors.ClientError(404, {"error": {"message": "no model", "status": "NOT_FOUND"}})]
    )
    c, sleeps = make(t, tmp_path)
    with pytest.raises(LLMError) as info:
        c.generate("p")
    assert info.value.code == 404 and "NOT_FOUND" in str(info.value)
    assert sleeps == [] and not cache_records(tmp_path)


def test_retries_run_out(tmp_path):
    t = FakeTransport([rate_limited()] * 3)
    c, sleeps = make(t, tmp_path, max_retries=2)
    with pytest.raises(LLMError) as info:
        c.generate("p")
    assert info.value.code == 429 and len(sleeps) == 2


def test_non_json_reply(tmp_path):
    c, _ = make(FakeTransport(["not json"]), tmp_path)
    with pytest.raises(LLMError, match="JSON"):
        c.generate_json("p")


def test_retry_delay_parsing_and_backoff():
    assert server_retry_delay(rate_limited("1.5s")) == 1.5
    assert server_retry_delay(ValueError()) is None
    rng = random.Random(0)
    assert all(60 <= backoff_delay(10, 2.0, 60, rng) <= 75 for _ in range(20))


def test_key_never_in_repr_or_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "m-1")
    monkeypatch.setenv("LLM_API_KEY", SECRET)
    seen = {}

    def fake_transport(api_key):
        seen["key"] = api_key
        return FakeTransport(['{"x": 1}'])

    monkeypatch.setattr(providers, "gemini_transport", fake_transport)
    c = providers.default_client(cache_dir=tmp_path)
    assert seen["key"] == SECRET  # handed to the SDK only
    c.generate_json("p")
    assert SECRET not in repr(c) and SECRET not in str(vars(c))
    for f in tmp_path.iterdir():
        assert SECRET not in f.read_text(encoding="utf-8")
    for f in cache_records(tmp_path):
        assert json.loads(f.read_text(encoding="utf-8"))["model"] == "m-1"


@pytest.mark.parametrize("value", ["", "your-model-name"])
def test_model_name_never_guessed(monkeypatch, value):
    monkeypatch.setenv("LLM_MODEL", value)
    with pytest.raises(SystemExit):
        settings.llm_model()


def test_placeholder_key_refused(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "your-api-key")
    with pytest.raises(SystemExit) as info:
        settings.llm_api_key()
    assert "your-api-key" not in str(info.value)


def test_unsupported_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(SystemExit):
        providers.default_client(cache_dir=None)


def test_ollama_is_a_stub(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "m-1")
    with pytest.raises(NotImplementedError):
        providers.default_client(cache_dir=None)


@pytest.mark.parametrize("value", ["", "your-judge-model-name"])
def test_judge_model_never_guessed(monkeypatch, value):
    monkeypatch.setenv("JUDGE_MODEL", value)
    with pytest.raises(SystemExit):
        settings.judge_model()


def test_roles_pick_their_own_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "writer-1")
    monkeypatch.setenv("JUDGE_MODEL", "judge-1")
    monkeypatch.setenv("LLM_API_KEY", SECRET)
    monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "15")
    monkeypatch.setenv("LLM_REQUESTS_PER_DAY", "500")
    monkeypatch.setattr(providers, "gemini_transport", lambda key: FakeTransport([]))
    answer = providers.make_client("answer", cache_dir=tmp_path)
    judge = providers.make_client("judge", cache_dir=tmp_path)
    assert (answer.model, judge.model) == ("writer-1", "judge-1")
    assert answer.min_interval == pytest.approx(4.5) and answer.daily_limit == 500
    unpaced = providers.make_client("judge", cache_dir=tmp_path, paced=False)
    assert unpaced.min_interval == 0 and unpaced.daily_limit is None
    with pytest.raises(ValueError):
        providers.make_client("grader", cache_dir=tmp_path)


def test_llm_cache_dir_moves_replies_not_the_usage_count(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "writer-1")
    monkeypatch.setenv("LLM_API_KEY", SECRET)
    monkeypatch.setattr(providers, "gemini_transport", lambda key: FakeTransport([]))
    shared = tmp_path / "llm_cache"
    monkeypatch.setattr(providers, "CACHE_DIR", shared)
    monkeypatch.delenv("LLM_CACHE_DIR", raising=False)
    plain = providers.make_client("answer", cache_dir=shared)
    assert plain.cache_dir == shared and plain.ledger.path == shared / "usage.json"
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "fresh"))
    moved = providers.make_client("answer", cache_dir=shared)
    assert moved.cache_dir == tmp_path / "fresh"
    assert moved.ledger.path == shared / "usage.json"
    explicit = providers.make_client("answer", cache_dir=tmp_path / "mine")
    assert explicit.cache_dir == tmp_path / "mine"


def test_usage_and_latency_cached(tmp_path):
    usage = {"prompt_tokens": 10, "output_tokens": 3, "total_tokens": 13}
    c, _ = make(FakeTransport([Reply("hi", usage)]), tmp_path)
    first = c.complete("p", temperature=0)
    assert first.text == "hi" and first.usage == usage and not first.cached
    assert first.latency_s is not None and first.latency_s >= 0
    again = c.complete("p", temperature=0)
    assert again.cached and again.usage == usage and again.latency_s == first.latency_s
    assert c.is_cached("p", temperature=0) and not c.is_cached("p", temperature=0.5)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def test_pacing_waits_between_requests_not_cache_hits(tmp_path):
    clock = Clock()
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock.sleep(s)

    c = LLMClient(
        "m-1",
        FakeTransport(["a", "b"]),
        cache_dir=tmp_path,
        sleep=sleep,
        clock=clock,
        min_interval=4.5,
    )
    c.generate("p1")
    c.generate("p1")  # cache hit: no wait
    clock.t += 1.0
    c.generate("p2")
    assert sleeps == [pytest.approx(3.5)]


def fixed_now(text):
    return lambda: datetime.fromisoformat(text)


def test_daily_budget_stops_before_sending(tmp_path):
    ledger = UsageLedger(tmp_path / "usage.json", now=fixed_now("2026-12-16T20:00:00+00:00"))
    t = FakeTransport(["a", "b", "c"])
    c = LLMClient("m-1", t, cache_dir=tmp_path, sleep=lambda s: None, daily_limit=2, ledger=ledger)
    c.generate("p1")
    c.generate("p2")
    assert c.remaining_today() == 0
    with pytest.raises(QuotaExhausted) as info:
        c.generate("p3")
    assert len(t.calls) == 2 and info.value.limit == 2
    assert c.generate("p1") == "a"  # the cache still answers
    # The budget is per model and per Pacific day; another script sees the same count.
    other = UsageLedger(tmp_path / "usage.json", now=fixed_now("2026-12-16T20:00:00+00:00"))
    assert other.used("m-1") == 2 and other.used("m-2") == 0
    tomorrow = UsageLedger(tmp_path / "usage.json", now=fixed_now("2026-12-17T09:00:00+00:00"))
    assert tomorrow.used("m-1") == 0
    assert other.today_counts() == {"m-1": 2} and tomorrow.today_counts() == {}


def test_server_daily_quota_error_stops_without_retry(tmp_path):
    t = FakeTransport([daily_quota_error(), "never"])
    c, sleeps = make(t, tmp_path, daily_limit=500)
    with pytest.raises(QuotaExhausted):
        c.generate("p")
    assert sleeps == [] and len(t.calls) == 1
    with pytest.raises(QuotaExhausted):  # marked exhausted: no second request today
        c.generate("q")
    assert len(t.calls) == 1


def test_quota_day_is_pacific():
    # 2026-12-17 07:59 UTC is still 2026-12-16 in Los Angeles (UTC-8).
    assert quota_day(datetime(2026, 12, 17, 7, 59, tzinfo=UTC)) == "2026-12-16"
    assert quota_day(datetime(2026, 12, 17, 8, 1, tzinfo=UTC)) == "2026-12-17"
    reset = next_reset(datetime(2026, 12, 16, 20, 0, tzinfo=UTC))
    assert reset.astimezone(UTC) == datetime(2026, 12, 17, 8, 0, tzinfo=UTC)


def test_per_minute_429_is_not_a_daily_error():
    assert not is_daily_quota_error(rate_limited())
    assert is_daily_quota_error(daily_quota_error())
