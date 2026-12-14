import json
import random

import httpx2
import pytest
from google.genai import errors

from fidel import settings
from fidel.llm import client as llm
from fidel.llm.client import LLMClient, LLMError, backoff_delay, server_retry_delay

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
    assert sleeps == [] and not list(tmp_path.iterdir())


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

    monkeypatch.setattr(llm, "gemini_transport", fake_transport)
    c = llm.default_client(cache_dir=tmp_path)
    assert seen["key"] == SECRET  # handed to the SDK only
    c.generate_json("p")
    assert SECRET not in repr(c) and SECRET not in str(vars(c))
    for f in tmp_path.iterdir():
        assert SECRET not in f.read_text(encoding="utf-8")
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
        llm.default_client(cache_dir=None)
