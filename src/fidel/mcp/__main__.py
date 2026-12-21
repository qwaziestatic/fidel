"""Run Fidel's MCP server over stdio: python -m fidel.mcp

A thin client of the running API (FIDEL_API_URL, default http://127.0.0.1:8000). stdout carries
MCP messages only; logs go to stderr as JSON lines. No torch, no retrieval code, so a client
such as Claude Desktop starts it in about a second.
"""

from __future__ import annotations

import logging
import os
import sys

import anyio


def setup_logging(level: int = logging.INFO) -> None:
    """JSON lines on stderr for fidel.* and the MCP SDK; nothing ever on stdout."""
    from fidel.api.logs import JsonFormatter

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.WARNING)
    for name in ("fidel", "mcp"):
        logging.getLogger(name).setLevel(level)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.captureWarnings(True)


async def serve() -> None:
    from fidel import settings  # noqa: F401  (loads .env for FIDEL_API_URL)
    from fidel.mcp.http_backend import DEFAULT_API_URL, HttpBackend
    from fidel.mcp.tools import build_server

    api_url = os.environ.get("FIDEL_API_URL", "").strip() or DEFAULT_API_URL
    backend = HttpBackend(api_url)
    logging.getLogger("fidel.mcp").info(
        "starting", extra={"fields": {"transport": "stdio", "api": api_url}}
    )
    try:
        await build_server(backend, "stdio").run_stdio_async()
    finally:
        await backend.aclose()


def main() -> int:
    setup_logging()
    anyio.run(serve)
    return 0


if __name__ == "__main__":
    sys.exit(main())
