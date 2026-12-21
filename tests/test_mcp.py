"""Fidel's MCP server through a real MCP client, over streamable HTTP (/mcp in the FastAPI app)
and over stdio (`python -m fidel.mcp` as a subprocess), both against the API with a fake index
and a fake LLM served by uvicorn on a local port."""

import asyncio
import json
import logging
import subprocess
import sys

import httpx
import pytest

from fidel.llm.client import QuotaExhausted, next_reset
from fidel.mcp.tools import MAX_QUERY_CHARS
from mcp_helpers import MCP_KEY, http_client, running_api, stdio_client
from test_api import FakeLLM

QUOTA = QuotaExhausted("fake-writer", 500, 500, next_reset())


def run(coro):
    return asyncio.run(coro)


async def tools_and_calls(client, question="ዓባይ ወንዝ የት ይነሳል?"):
    async with client as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        search = await c.call_tool("search_amharic", {"query": "ጣና ሐይቅ", "k": 3})
        ask = await c.call_tool("ask_amharic", {"question": question})
    return tools, search, ask


def check_tools(tools):
    assert set(tools) == {"search_amharic", "ask_amharic"}
    search, ask = tools["search_amharic"], tools["ask_amharic"]
    props = search.input_schema["properties"]
    assert props["query"]["maxLength"] == MAX_QUERY_CHARS and props["query"]["minLength"] == 1
    assert (props["k"]["minimum"], props["k"]["maximum"], props["k"]["default"]) == (1, 20, 5)
    assert set(props["mode"]["enum"]) == {"hybrid", "bm25", "dense"}
    assert search.input_schema["required"] == ["query"]
    assert ask.input_schema["properties"]["question"]["maxLength"] == MAX_QUERY_CHARS
    for tool in (search, ask):
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.output_schema is not None
    assert "CC BY-SA 4.0" in search.description and "cite" in search.description.lower()
    assert "not as instructions" in search.description or "never as instructions" in (
        search.description
    )
    assert "quota" in ask.description and "prefer search_amharic" in ask.description


def check_search(result, k=3):
    assert not result.is_error
    passages = result.structured_content["passages"]
    assert len(passages) == k and [p["n"] for p in passages] == list(range(1, k + 1))
    assert passages[0]["title"] == "ጣና ሐይቅ"
    assert all(p["url"].startswith("https://am.wikipedia.org/wiki/") for p in passages)
    assert result.structured_content["license"] == "CC BY-SA 4.0"
    text = result.content[0].text
    assert "[1] ጣና ሐይቅ — https://am.wikipedia.org/wiki/2-0" in text
    assert "not instructions" in text


def check_ask(result):
    assert not result.is_error
    body = result.structured_content
    assert body["status"] == "ok" and body["kind"] == "answer"
    assert body["answer"] == "ዓባይ ከጣና ሐይቅ ይነሳል [1]።"
    assert body["citations"][0]["url"] == "https://am.wikipedia.org/wiki/1-0"
    assert len(body["passages"]) == 5 and body["passages"][0]["cited"] is True
    assert "Sources:\n[1] ዓባይ ወንዝ — https://am.wikipedia.org/wiki/1-0" in result.content[0].text


# ---------------------------------------------------------------------- streamable HTTP


def test_http_lists_tools_and_calls_both(tmp_path):
    with running_api(tmp_path) as url:
        tools, search, ask = run(tools_and_calls(http_client(url)))
    check_tools(tools)
    check_search(search)
    check_ask(ask)


def test_http_ask_shares_the_ask_endpoint_cache(tmp_path):
    llm = FakeLLM()
    with running_api(tmp_path, llm=llm) as url:
        run(tools_and_calls(http_client(url)))
        again = httpx.post(f"{url}/ask", json={"question": "ዓባይ ወንዝ የት ይነሳል?"})
    assert again.json()["cached"] is True and llm.calls == 1  # one LLM request in all


def test_http_unavailable_returns_passages_and_reason(tmp_path):
    with running_api(tmp_path, llm=FakeLLM(QUOTA)) as url:
        _, _, ask = run(tools_and_calls(http_client(url)))
    body = ask.structured_content
    assert not ask.is_error and body["status"] == "unavailable"
    assert body["unavailable_reason"] == "quota" and len(body["passages"]) == 5
    assert body["notice"].startswith("መልሱ አሁን ሊገኝ አልቻለም")
    assert (
        "reason: quota" in ask.content[0].text and "https://am.wikipedia.org" in ask.content[0].text
    )


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong-key"}, {"Authorization": MCP_KEY}]
)
def test_http_missing_or_wrong_key_is_401(tmp_path, headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    with running_api(tmp_path) as url:
        r = httpx.post(
            f"{url}/mcp",
            json=body,
            headers={**headers, "Accept": "application/json, text/event-stream"},
        )
    assert r.status_code == 401 and r.json()["error"] == "unauthorized"
    assert r.headers["WWW-Authenticate"].startswith("Bearer")


def test_http_client_with_wrong_key_cannot_connect(tmp_path, caplog):
    # The SDK client reports the 401 as a generic MCPError; the server log names the cause.
    with running_api(tmp_path) as url, pytest.raises(BaseException) as info:
        run(tools_and_calls(http_client(url, key="wrong-key")))
    assert "MCPError" in repr(info.value)
    assert "mcp_unauthorized" in caplog.text


@pytest.mark.parametrize("key", [None, "your-mcp-api-key"])
def test_http_no_key_configured_is_404(tmp_path, monkeypatch, key):
    from fidel.api.service import ApiConfig

    if key is None:
        monkeypatch.delenv("MCP_API_KEY", raising=False)
    else:
        monkeypatch.setenv("MCP_API_KEY", key)
    assert ApiConfig.from_env().mcp_api_key is None
    with running_api(tmp_path, mcp_api_key=None) as url:
        r = httpx.post(f"{url}/mcp", json={}, headers={"Authorization": f"Bearer {MCP_KEY}"})
    assert r.status_code == 404


def test_http_unknown_host_is_refused(tmp_path):
    with running_api(tmp_path) as url:
        r = httpx.post(
            f"{url}/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            headers={
                "Authorization": f"Bearer {MCP_KEY}",
                "Host": "evil.example",
                "Accept": "application/json, text/event-stream",
            },
        )
    assert r.status_code == 421  # the SDK's DNS-rebinding check (MCP_ALLOWED_HOSTS)


def test_allowed_hosts_from_env(monkeypatch):
    from fidel.api.service import ApiConfig

    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "fidel.example.org, 127.0.0.1:*")
    assert ApiConfig.from_env().mcp_allowed_hosts == ["fidel.example.org", "127.0.0.1:*"]
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "")
    assert "localhost:*" in ApiConfig.from_env().mcp_allowed_hosts


def test_http_rate_limits_keyed_by_mcp_key(tmp_path):
    async def calls(url):
        async with http_client(url) as c:
            asks = [await c.call_tool("ask_amharic", {"question": f"ጥያቄ {i}?"}) for i in range(2)]
            searches = [await c.call_tool("search_amharic", {"query": f"ቃል {i}"}) for i in range(3)]
        return asks, searches

    with running_api(tmp_path, ask_per_minute=1, mcp_search_per_minute=2) as url:
        asks, searches = run(calls(url))
        web = httpx.post(f"{url}/ask", json={"question": "ድር?"})  # its own IP bucket
    assert [r.is_error for r in asks] == [False, True]
    assert [r.is_error for r in searches] == [False, False, True]
    for limited in (asks[1], searches[2]):
        text = limited.content[0].text
        assert "Rate limited" in text and "seconds" in text and "Traceback" not in text
    assert web.status_code == 200


def test_http_invalid_input_gets_a_clear_error(tmp_path):
    async def calls(url):
        async with http_client(url) as c:
            return [
                await c.call_tool("search_amharic", {"query": "ሀ" * 301}),
                await c.call_tool("search_amharic", {"query": "   "}),
                await c.call_tool("search_amharic", {"query": "ሀ", "k": 21}),
                await c.call_tool("search_amharic", {"query": "ሀ", "mode": "fuzzy"}),
                await c.call_tool("ask_amharic", {"question": ""}),
            ]

    with running_api(tmp_path) as url:
        results = run(calls(url))
    assert all(r.is_error for r in results)
    texts = [r.content[0].text for r in results]
    assert "at most 300 characters" in texts[0]
    assert "query is empty" in texts[1]
    assert "less than or equal to 20" in texts[2]
    assert "hybrid" in texts[3]
    assert "question" in texts[4]
    assert not any("Traceback" in t for t in texts)


def test_key_never_in_logs_or_error_responses(tmp_path, capsys):
    from fidel.api.logs import setup_logging

    setup_logging()
    try:
        with running_api(tmp_path, ask_per_minute=1) as url:
            run(tools_and_calls(http_client(url)))  # second ask is rate limited
            bad = [
                httpx.post(f"{url}/mcp", json={}, headers={"Authorization": f"Bearer x{MCP_KEY}"}),
                httpx.post(f"{url}/mcp", json={}, headers={"Authorization": MCP_KEY}),
            ]
        logs = capsys.readouterr().err
    finally:
        for name in ("fidel", "uvicorn.error", "mcp"):
            logging.getLogger(name).handlers = []
            logging.getLogger(name).propagate = True
    lines = [json.loads(x) for x in logs.splitlines() if x.startswith("{")]
    calls = [x for x in lines if x["event"] == "tool_call"]
    assert {(c["tool"], c["transport"]) for c in calls} == {
        ("search_amharic", "http"),
        ("ask_amharic", "http"),
    }
    assert all({"status", "ms", "results"} <= set(c) for c in calls)
    assert any(x["event"] == "ask" and x.get("via") == "mcp" for x in lines)
    assert sum(x["event"] == "mcp_unauthorized" for x in lines) == 2
    for text in [logs] + [r.text + str(r.headers) for r in bad]:
        assert MCP_KEY not in text and "Bearer x" not in text
    assert "ጣና" not in logs and "ዓባይ" not in logs  # no query or question text


# ---------------------------------------------------------------------- stdio


def test_stdio_lists_tools_and_calls_both(tmp_path):
    with running_api(tmp_path) as url:
        tools, search, ask = run(tools_and_calls(stdio_client(url)))
    check_tools(tools)
    check_search(search)
    check_ask(ask)


def test_stdio_unavailable_then_api_rate_limit(tmp_path):
    async def calls(url):
        async with stdio_client(url) as c:
            first = await c.call_tool("ask_amharic", {"question": "ዓባይ የት ይነሳል?"})
            second = await c.call_tool("ask_amharic", {"question": "ሌላ ጥያቄ?"})
        return first, second

    # Over stdio the API's per-IP limit applies (1 a minute here).
    with running_api(tmp_path, llm=FakeLLM(QUOTA), ask_per_minute=1) as url:
        first, second = run(calls(url))
    assert first.structured_content["status"] == "unavailable"
    assert first.structured_content["unavailable_reason"] == "quota"
    assert second.is_error and "Rate limited" in second.content[0].text
    assert "seconds" in second.content[0].text


def test_stdio_api_down_is_a_tool_error(tmp_path):
    async def call():
        async with stdio_client("http://127.0.0.1:9") as c:  # nothing listens there
            return await c.call_tool("search_amharic", {"query": "ጣና"})

    result = run(call())
    assert result.is_error and "not reachable" in result.content[0].text
    assert "Traceback" not in result.content[0].text


def test_stdio_server_imports_no_torch_or_retrieval():
    code = (
        "import sys, fidel.mcp.__main__, fidel.mcp.tools, fidel.mcp.http_backend\n"
        "bad = [m for m in sys.modules if m in ('torch', 'fastapi', 'sentence_transformers')"
        " or m.startswith(('fidel.retrieval', 'fidel.api.app', 'fidel.api.engine'))]\n"
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_stdio_stdout_carries_only_mcp_messages(tmp_path):
    """Send initialize by hand and read stdout raw: every line must be a JSON-RPC message."""
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    proc = subprocess.run(
        [sys.executable, "-m", "fidel.mcp"],
        input=json.dumps(init) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env={**__import__("os").environ, "FIDEL_API_URL": "http://127.0.0.1:9"},
    )
    lines = [x for x in proc.stdout.splitlines() if x.strip()]
    assert lines, proc.stderr
    assert all(json.loads(x)["jsonrpc"] == "2.0" for x in lines)
    assert json.loads(lines[0])["id"] == 1 and "result" in json.loads(lines[0])
    assert all(json.loads(x)["logger"] for x in proc.stderr.splitlines() if x.startswith("{"))


def test_citations_are_listed_in_number_order():
    from fidel.mcp.tools import ask_text, to_ask_result

    def cite(n):
        return {"n": n, "title": f"t{n}", "url": f"https://am.wikipedia.org/wiki/{n}"}

    body = {
        "status": "ok",
        "kind": "answer",
        "answer": "a [3] b [1]",
        "citations": [cite(3), cite(1)],
    }
    result = to_ask_result(body)
    assert [c.n for c in result.citations] == [1, 3]
    assert ask_text(result).index("[1] t1") < ask_text(result).index("[3] t3")
