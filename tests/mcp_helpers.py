"""Helpers for the MCP tests: the real FastAPI app with fake services, served by uvicorn on a
free local port in a thread, and MCP clients over streamable HTTP and stdio."""

from __future__ import annotations

import socket
import sys
import threading
import time
from contextlib import contextmanager

import httpx2
import uvicorn
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from fidel.api.app import create_app
from fidel.api.service import ApiConfig, Services
from fidel.llm import LLMClient
from fidel.settings import ROOT
from test_api import FakeLLM, searcher

MCP_KEY = "mcp-key-for-tests-0123456789abcdef"


def services(tmp_path, llm=None) -> Services:
    client = LLMClient(
        "fake-writer", llm or FakeLLM(), cache_dir=tmp_path, sleep=lambda s: None, max_retries=0
    )
    return Services(
        searcher=searcher(),
        llm=client,
        checks={"database": lambda: "ok", "bm25_index": lambda: "6 chunks", "model": lambda: "x"},
    )


def config(**kwargs) -> ApiConfig:
    values = {"ask_per_minute": 100, "ask_per_hour": 1000, "mcp_api_key": MCP_KEY}
    values.update(kwargs)
    return ApiConfig(**values)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def running_api(tmp_path, llm=None, **config_kwargs):
    """The API (fake index and LLM) on http://127.0.0.1:<port>; yields the base URL."""
    app = create_app(services(tmp_path, llm), config(**config_kwargs))
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, log_config=None, access_log=False, lifespan="on"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("the test API did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def http_client(base_url: str, key: str | None = MCP_KEY) -> Client:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    transport = streamable_http_client(
        f"{base_url}/mcp", http_client=httpx2.AsyncClient(headers=headers, timeout=30)
    )
    return Client(transport)


def stdio_client(base_url: str) -> Client:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "fidel.mcp"],
        env={"FIDEL_API_URL": base_url, "PYTHONUNBUFFERED": "1"},
        cwd=str(ROOT),
    )
    return Client(params)
