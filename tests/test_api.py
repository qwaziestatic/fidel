"""Integration tests for the API: a tiny BM25 index, a fake dense retriever, a fake LLM."""

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from fidel.answer import REFUSAL
from fidel.api.app import UNAVAILABLE, create_app
from fidel.api.limits import (
    QuestionCache,
    RateLimiter,
    client_ip,
    normalize_question,
    parse_networks,
)
from fidel.api.service import ApiConfig, Services
from fidel.llm import LLMClient, Reply
from fidel.llm.client import QuotaExhausted, next_reset
from fidel.retrieval.bm25 import NO_HIT, BM25Index
from fidel.retrieval.search import Searcher

DOCS = {
    "1-0": ("ዓባይ ወንዝ", "ዓባይ ወንዝ ከጣና ሐይቅ ይነሳል። ወንዙ ወደ ሱዳን ይፈስሳል።"),
    "2-0": ("ጣና ሐይቅ", "ጣና ሐይቅ በኢትዮጵያ ትልቁ ሐይቅ ነው። ባሕር ዳር በዳርቻው ትገኛለች።"),
    "3-0": ("አዲስ አበባ", "አዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት።"),
    "4-0": ("ላሊበላ", "ላሊበላ በውቅር አብያተ ክርስቲያናት ትታወቃለች።"),
    "5-0": ("ሐረር", "ሐረር ጥንታዊ የቅጥር ከተማ ናት።"),
    "6-0": ("አክሱም", "አክሱም የጥንት መንግሥት መቀመጫ ነበረች።"),
}
IDS = list(DOCS)


class FakeLLM:
    """A transport: replies in order; an Exception is raised; a float sleeps that long."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, model, prompt, config):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else "ዓባይ ከጣና ሐይቅ ይነሳል [1]።"
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, float):
            time.sleep(reply)
            return "ዘግይቶ የመጣ መልስ [1]።"
        return Reply(reply, {"prompt_tokens": 100, "output_tokens": 9})


def searcher(searches=None):
    index = BM25Index.build([f"{t} {x}" for t, x in DOCS.values()])

    def bm25(query, n):
        idx, scores = index.search([query], min(n, len(IDS)))
        return [(IDS[i], float(s)) for i, s in zip(idx[0], scores[0], strict=True) if i != NO_HIT]

    def dense(query, n):  # a fixed order, so hybrid always has five candidates
        if searches is not None:
            searches.append(query)
        return [(cid, 1.0 - 0.1 * i) for i, cid in enumerate(IDS[:n])]

    def fetch(ids):
        return {
            cid: {
                "title": DOCS[cid][0],
                "url": f"https://am.wikipedia.org/wiki/{cid}",
                "text": f"{DOCS[cid][0]} {DOCS[cid][1]}",
            }
            for cid in ids
            if cid in DOCS
        }

    return Searcher(bm25=bm25, dense=dense, fetch=fetch)


def make(tmp_path, llm=None, config=None, checks=None, searches=None, no_llm=False):
    transport = llm or FakeLLM()
    client = (
        None
        if no_llm
        else LLMClient(
            "fake-writer", transport, cache_dir=tmp_path, sleep=lambda s: None, max_retries=0
        )
    )
    services = Services(
        searcher=searcher(searches),
        llm=client,
        checks=checks
        or {"database": lambda: "ok", "bm25_index": lambda: "6 chunks", "model": lambda: "fake@0"},
    )
    cfg = config or ApiConfig(ask_per_minute=100, ask_per_hour=1000)
    return TestClient(create_app(services, cfg)), transport


def test_health_checks_components_and_never_calls_llm(tmp_path):
    with make(tmp_path)[0] as app:
        r = app.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert set(r.json()["checks"]) == {"database", "bm25_index", "model"}


def test_health_degraded_when_a_component_fails(tmp_path):
    def broken():
        raise ConnectionError("db down")

    llm = FakeLLM()
    client, _ = make(tmp_path, llm=llm, checks={"database": broken, "model": lambda: "x"})
    with client as app:
        r = app.get("/health")
    assert r.status_code == 503
    assert r.json()["checks"]["database"] == {"ok": False, "detail": "ConnectionError"}
    assert llm.calls == 0


def test_head_on_page_and_health_for_uptime_monitors(tmp_path):
    with make(tmp_path)[0] as app:
        page = app.head("/")
        health = app.head("/health")
        schema = app.get("/openapi.json").json()
    assert page.status_code == 200 and page.content == b""
    assert page.headers["content-type"].startswith("text/html")
    assert health.status_code == 200 and health.content == b""
    assert health.headers["content-type"] == "application/json"
    assert set(schema["paths"]["/health"]) == {"get"}  # HEAD stays out of the schema


def test_head_health_degraded_is_503(tmp_path):
    def broken():
        raise ConnectionError("db down")

    client, _ = make(tmp_path, checks={"database": broken, "model": lambda: "x"})
    with client as app:
        r = app.head("/health")
    assert r.status_code == 503 and r.content == b""


def test_head_elsewhere_still_405(tmp_path):
    with make(tmp_path)[0] as app:
        assert app.head("/search?q=x").status_code == 405


def test_search_returns_sources(tmp_path):
    with make(tmp_path)[0] as app:
        r = app.get("/search", params={"q": "ጣና ሐይቅ", "k": 3, "mode": "bm25"})
    body = r.json()
    assert r.status_code == 200 and body["results"][0]["chunk_id"] == "2-0"
    assert body["results"][0]["url"].startswith("https://am.wikipedia.org/wiki/")
    assert "retrieve" in body["latency_ms"] and r.headers["X-Request-ID"] == body["request_id"]


def test_search_validates_parameters(tmp_path):
    with make(tmp_path)[0] as app:
        assert app.get("/search", params={"q": "ሀ", "mode": "other"}).status_code == 422
        assert app.get("/search", params={"q": "ሀ" * 301}).status_code == 422
        assert app.get("/search", params={"q": "ሀ", "k": 0}).status_code == 422


def test_ask_returns_answer_citations_and_all_passages(tmp_path):
    with make(tmp_path)[0] as app:
        r = app.post("/ask", json={"question": "ዓባይ ወንዝ የት ይነሳል?"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok" and body["kind"] == "answer"
    assert body["answer"] == "ዓባይ ከጣና ሐይቅ ይነሳል [1]።"
    assert body["citations"][0]["n"] == 1 and body["citations"][0]["url"]
    assert len(body["passages"]) == 5
    assert [p["cited"] for p in body["passages"]] == [True, False, False, False, False]
    assert body["foreign_chars"] == [] and body["cached"] is False
    assert body["model"] == "fake-writer" and body["tokens"]["prompt_tokens"] == 100
    assert set(body["latency_ms"]) == {"retrieve", "generate", "total"}


def test_ask_flags_foreign_script_and_strips_invalid_citations(tmp_path):
    llm = FakeLLM("ጉዳዩ በማवाल ይፈጸማል [1][9]።")
    with make(tmp_path, llm=llm)[0] as app:
        body = app.post("/ask", json={"question": "ጥያቄ?"}).json()
    assert body["foreign_chars"] == ["व", "ा", "ल"] and body["invalid_citations"] == [9]
    assert body["answer"] == "ጉዳዩ በማवाल ይፈጸማል [1]።"


def test_ask_refusal_still_lists_passages(tmp_path):
    with make(tmp_path, llm=FakeLLM(REFUSAL))[0] as app:
        body = app.post("/ask", json={"question": "የ2030 ዋንጫ ማን አሸነፈ?"}).json()
    assert body["kind"] == "refusal" and body["citations"] == [] and len(body["passages"]) == 5


def quota_error():
    return QuotaExhausted("fake-writer", 500, 500, next_reset())


@pytest.mark.parametrize(
    ("reply", "reason"),
    [(quota_error(), "quota"), (RuntimeError("boom"), "error"), (0.5, "timeout")],
)
def test_llm_trouble_still_returns_passages(tmp_path, reply, reason):
    # A short timeout only where the timeout is the point: elsewhere a slow worker thread under
    # load would turn the expected quota or error reason into "timeout".
    timeout = {"llm_timeout_s": 0.1} if reason == "timeout" else {}
    cfg = ApiConfig(ask_per_minute=100, ask_per_hour=1000, **timeout)
    with make(tmp_path, llm=FakeLLM(reply), config=cfg)[0] as app:
        r = app.post("/ask", json={"question": "ዓባይ ወንዝ የት ይነሳል?"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "unavailable"
    assert body["unavailable_reason"] == reason and body["message"] == UNAVAILABLE
    assert body["answer"] is None and len(body["passages"]) == 5
    assert all(p["url"] for p in body["passages"])


def test_unavailable_answers_are_not_cached(tmp_path):
    llm = FakeLLM(RuntimeError("boom"), "መልስ [1]።")
    with make(tmp_path, llm=llm)[0] as app:
        first = app.post("/ask", json={"question": "ጥያቄ?"}).json()
        second = app.post("/ask", json={"question": "ጥያቄ?"}).json()
    assert first["status"] == "unavailable" and second["status"] == "ok"


def test_no_llm_configured_still_searches(tmp_path):
    with make(tmp_path, no_llm=True)[0] as app:
        body = app.post("/ask", json={"question": "ጥያቄ?"}).json()
    assert body["status"] == "unavailable" and len(body["passages"]) == 5


def test_repeated_question_skips_search_and_llm(tmp_path):
    searches = []
    client, llm = make(tmp_path, searches=searches)
    with client as app:
        first = app.post("/ask", json={"question": "ዓባይ ወንዝ የት ይነሳል?"}).json()
        # Same question after NFC + whitespace cleanup: a cache hit.
        again = app.post("/ask", json={"question": "  ዓባይ   ወንዝ\nየት ይነሳል? "}).json()
    assert llm.calls == 1 and len(searches) == 1
    assert again["cached"] is True and again["answer"] == first["answer"]
    assert again["request_id"] != first["request_id"]


def test_question_length_and_empty(tmp_path):
    with make(tmp_path)[0] as app:
        long = app.post("/ask", json={"question": "ሀ" * 301})
        blank = app.post("/ask", json={"question": "   "})
        ok = app.post("/ask", json={"question": "ሀ" * 300})
    assert long.status_code == 422 and "300" in long.json()["message"]
    assert blank.status_code == 422 and ok.status_code == 200


def test_rate_limit_per_ip(tmp_path):
    cfg = ApiConfig(ask_per_minute=2, ask_per_hour=100)
    with make(tmp_path, config=cfg)[0] as app:
        codes = [app.post("/ask", json={"question": f"ጥያቄ {i}?"}).status_code for i in range(3)]
        limited = app.post("/ask", json={"question": "ጥያቄ?"})
    assert codes == [200, 200, 429]
    assert int(limited.headers["Retry-After"]) >= 1 and limited.json()["error"] == "rate_limited"


def test_forwarded_for_only_from_trusted_proxy(tmp_path):
    # TestClient's peer is "testclient": not an IP, never trusted, so X-Forwarded-For is
    # ignored and every request counts against the same client.
    cfg = ApiConfig(
        ask_per_minute=1, ask_per_hour=100, trusted_proxies=parse_networks("10.0.0.0/8")
    )
    with make(tmp_path, config=cfg)[0] as app:
        a = app.post("/ask", json={"question": "ሀ?"}, headers={"X-Forwarded-For": "1.1.1.1"})
        b = app.post("/ask", json={"question": "ለ?"}, headers={"X-Forwarded-For": "2.2.2.2"})
    assert (a.status_code, b.status_code) == (200, 429)


def test_client_ip_rules():
    trusted = parse_networks("172.18.0.0/16, 127.0.0.1")
    assert client_ip("203.0.113.9", "1.2.3.4", trusted) == "203.0.113.9"  # untrusted peer
    assert client_ip("172.18.0.5", "1.2.3.4", trusted) == "1.2.3.4"
    assert client_ip("172.18.0.5", "6.6.6.6, 1.2.3.4", trusted) == "1.2.3.4"  # spoofed left
    assert client_ip("172.18.0.5", "1.2.3.4, 127.0.0.1", trusted) == "1.2.3.4"  # proxy chain
    assert client_ip("172.18.0.5", None, trusted) == "172.18.0.5"
    assert client_ip("172.18.0.5", "junk", trusted) == "172.18.0.5"
    with pytest.raises(ValueError):
        parse_networks("not-an-ip")


def test_rate_limiter_windows():
    now = [0.0]
    limiter = RateLimiter([(2, 60.0), (3, 3600.0)], clock=lambda: now[0])
    assert limiter.hit("a") == 0 and limiter.hit("a") == 0
    assert limiter.hit("a") == pytest.approx(60.0)
    assert limiter.hit("b") == 0  # per client
    now[0] = 61.0
    assert limiter.hit("a") == 0
    assert limiter.hit("a") == pytest.approx(3600.0 - 61.0)  # hourly cap of 3
    assert RateLimiter([(0, 60.0)]).hit("x") == 0  # 0 disables a rule


def test_question_cache_and_normalization():
    assert normalize_question(" ዓባይ  ወንዝ\n?") == "ዓባይ ወንዝ ?"
    assert normalize_question("é") == "é"  # NFC
    cache = QuestionCache(size=2)
    cache.put(("a",), 1)
    cache.put(("b",), 2)
    cache.get(("a",))
    cache.put(("c",), 3)  # evicts b, the least recently used
    assert cache.get(("b",)) is None and cache.get(("a",)) == 1 and len(cache) == 2


def test_page_and_docs(tmp_path):
    with make(tmp_path)[0] as app:
        page = app.get("/")
        docs = app.get("/docs")
        schema = app.get("/openapi.json").json()
    assert page.status_code == 200 and "Noto Sans Ethiopic" in page.text
    assert 'name="viewport"' in page.text and "/ask" in page.text
    assert docs.status_code == 200 and {"/ask", "/search", "/health"} <= set(schema["paths"])


def test_unhandled_error_is_json_not_bare_500(tmp_path):
    client, _ = make(tmp_path)
    with client as app:
        app.app.state.services.checks = None  # /health will fail inside the handler
        r = TestClient(app.app, raise_server_exceptions=False).get("/health")
    assert r.status_code == 500 and r.json()["error"] == "internal" and r.json()["message"]


def test_search_failure_on_ask_is_503_json(tmp_path):
    client, _ = make(tmp_path)
    with client as app:
        app.app.state.services.searcher.fetch = None  # breaks retrieval
        r = app.post("/ask", json={"question": "ጥያቄ?"})
    assert r.status_code == 503 and r.json()["error"] == "search_failed"


def test_logs_are_json_without_question_or_key(tmp_path, capsys, monkeypatch):
    import logging

    from fidel.api.logs import setup_logging

    monkeypatch.setenv("LLM_API_KEY", "sk-not-a-real-key")
    setup_logging()
    try:
        with make(tmp_path)[0] as app:
            app.post("/ask", json={"question": "ዓባይ ወንዝ የት ይነሳል?"})
        lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    finally:
        for name in ("fidel", "uvicorn.error", "mcp"):
            logging.getLogger(name).handlers = []
            logging.getLogger(name).propagate = True
    ask = next(x for x in lines if x["event"] == "ask")
    assert {"request_id", "retrieve_ms", "generate_ms", "tokens", "question_chars"} <= set(ask)
    text = json.dumps(lines, ensure_ascii=False)
    assert "ዓባይ" not in text and "sk-not-a-real-key" not in text


def test_concurrent_asks_share_one_client_safely(tmp_path):
    client, llm = make(tmp_path)
    errors = []
    with client as app:

        def worker(i):
            r = app.post("/ask", json={"question": f"ጥያቄ ቁጥር {i}?"})
            if r.status_code != 200:
                errors.append(r.status_code)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors and llm.calls == 6


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("ANSWER_PROMPT_VERSION", "")
    monkeypatch.setenv("LLM_TIMEOUT_S", "")
    monkeypatch.setenv("ASK_RATE_PER_MINUTE", "3")
    monkeypatch.setenv("TRUSTED_PROXIES", "172.18.0.0/16")
    cfg = ApiConfig.from_env()
    assert cfg.prompt_version == 1 and cfg.llm_timeout_s == 20.0 and cfg.ask_per_minute == 3
    assert len(cfg.trusted_proxies) == 1
    monkeypatch.setenv("ANSWER_PROMPT_VERSION", "9")
    with pytest.raises(SystemExit):
        ApiConfig.from_env()


BOT_KEY = "bot-key-0123456789abcdef"


def test_bot_key_skips_the_per_ip_limit(tmp_path):
    cfg = ApiConfig(ask_per_minute=1, ask_per_hour=100, bot_api_key=BOT_KEY)
    with make(tmp_path, config=cfg)[0] as app:
        bot = [
            app.post("/ask", json={"question": f"ጥያቄ {i}?"}, headers={"X-Bot-Api-Key": BOT_KEY})
            for i in range(4)
        ]
        web = [app.post("/ask", json={"question": f"ድር {i}?"}) for i in range(2)]
    assert [r.status_code for r in bot] == [200] * 4
    assert [r.status_code for r in web] == [200, 429]  # the bot's requests did not count


@pytest.mark.parametrize("configured", [BOT_KEY, None])
def test_wrong_bot_key_is_refused(tmp_path, configured, capsys):
    cfg = ApiConfig(ask_per_minute=100, ask_per_hour=100, bot_api_key=configured)
    with make(tmp_path, config=cfg)[0] as app:
        r = app.post("/ask", json={"question": "ጥያቄ?"}, headers={"X-Bot-Api-Key": "wrong-key"})
        empty = app.post("/ask", json={"question": " "}, headers={"X-Bot-Api-Key": "wrong-key"})
    assert r.status_code == 401 and r.json()["error"] == "invalid_bot_key"
    assert empty.status_code == 401  # the key is checked before anything else


def test_bot_key_is_compared_in_constant_time(monkeypatch):
    from fidel.api import limits

    calls = []
    real = limits.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(limits.hmac, "compare_digest", spy)
    assert limits.bot_key_matches(BOT_KEY, BOT_KEY)
    assert not limits.bot_key_matches("ሀ" + BOT_KEY, BOT_KEY)  # non-ASCII does not raise
    assert not limits.bot_key_matches("", BOT_KEY) and not limits.bot_key_matches(BOT_KEY, None)
    assert calls == [
        (BOT_KEY.encode(), BOT_KEY.encode()),
        (("ሀ" + BOT_KEY).encode(), BOT_KEY.encode()),
    ]


def test_bot_key_from_env_and_kept_out_of_repr(monkeypatch):
    monkeypatch.setenv("BOT_API_KEY", BOT_KEY)
    cfg = ApiConfig.from_env()
    assert cfg.bot_api_key == BOT_KEY and BOT_KEY not in repr(cfg)
    monkeypatch.setenv("BOT_API_KEY", "your-bot-api-key")
    assert ApiConfig.from_env().bot_api_key is None
