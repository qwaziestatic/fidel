"""The MCP server over streamable HTTP at /mcp, inside the FastAPI app.

- Mounted only when MCP_API_KEY is set (else /mcp is a plain 404).
- Every request needs `Authorization: Bearer <MCP_API_KEY>`, compared in constant time. A
  missing or wrong key gets 401 before the MCP SDK sees the request.
- The SDK's DNS-rebinding protection checks the Host header against MCP_ALLOWED_HOSTS
  (default: local addresses; Step 12 adds the public host name).
- Stateless, JSON responses: each POST is answered on its own, no session to keep.
- The tools call the API's Engine in-process: ask_amharic shares /ask's cache, LLM timeout
  fallback, logs and per-minute/per-hour limits, keyed by the MCP key instead of the IP;
  search_amharic gets its own looser limit (MCP_SEARCH_PER_MINUTE, 30).
"""

from __future__ import annotations

import hashlib
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from fidel.api.engine import Engine, EngineError, new_request_id
from fidel.api.limits import key_matches
from fidel.api.service import ApiConfig
from fidel.mcp.tools import BackendError, build_server

log = logging.getLogger("fidel.api")
PATH = "/mcp"
_BACKEND_KIND = {"empty": "invalid", "rate_limited": "rate_limited", "search_failed": "unavailable"}


def _backend_error(exc: EngineError) -> BackendError:
    return BackendError(_BACKEND_KIND[exc.kind], exc.message, exc.retry_after_s)


class EngineBackend:
    """The tools' backend inside the API process."""

    def __init__(self, engine: Engine, limit_key: str) -> None:
        self.engine, self.limit_key = engine, limit_key

    async def search(self, query: str, k: int, mode: str) -> dict[str, Any]:
        try:
            self.engine.check_limit(self.engine.search_limiter, self.limit_key)
            found = await self.engine.search(query, k, mode, new_request_id())
        except EngineError as exc:
            raise _backend_error(exc) from None
        return {"results": [vars(r) for r in found.results]}

    async def ask(self, question: str) -> dict[str, Any]:
        try:
            out = await self.engine.ask(
                question, new_request_id(), limit_key=self.limit_key, via="mcp"
            )
        except EngineError as exc:
            raise _backend_error(exc) from None
        return out.model_dump(mode="json")


class BearerAuth:
    """ASGI wrapper: 401 unless `Authorization: Bearer <key>` matches (constant time)."""

    def __init__(self, app: ASGIApp, key: str) -> None:
        self.app, self._key = app, key

    def __repr__(self) -> str:  # never show the key
        return "BearerAuth()"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            header = Headers(scope=scope).get("authorization")
            scheme, _, token = (header or "").partition(" ")
            if scheme.lower() != "bearer" or not key_matches(token.strip(), self._key):
                log.warning(
                    "mcp_unauthorized",
                    extra={"fields": {"reason": "wrong" if header else "missing"}},
                )
                response = JSONResponse(
                    {
                        "error": "unauthorized",
                        "message": "Send the header Authorization: Bearer <MCP_API_KEY>.",
                    },
                    status_code=401,
                    headers={"WWW-Authenticate": 'Bearer realm="fidel-mcp"'},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class McpEndpoint:
    def __init__(self, engine: Engine, config: ApiConfig) -> None:
        if not config.mcp_api_key:
            raise ValueError("MCP_API_KEY is not set")
        # The limiter key stands for the MCP key without holding it.
        digest = hashlib.sha256(config.mcp_api_key.encode("utf-8")).hexdigest()[:12]
        self.server = build_server(EngineBackend(engine, f"mcp:{digest}"), "http")
        hosts = list(config.mcp_allowed_hosts)
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            # Browsers send Origin; MCP clients usually don't. Same hosts, either scheme.
            allowed_origins=[f"{scheme}://{h}" for h in hosts for scheme in ("http", "https")],
        )
        # Builds the session manager (server.session_manager); the Starlette app it returns
        # is not used: /mcp is a route of the FastAPI app, wrapped in BearerAuth.
        self.server.streamable_http_app(
            streamable_http_path=PATH,
            stateless_http=True,
            json_response=True,
            transport_security=security,
        )
        self._endpoint = BearerAuth(
            StreamableHTTPASGIApp(self.server.session_manager), config.mcp_api_key
        )

    def mount(self, app: FastAPI) -> None:
        app.router.routes.append(Route(PATH, endpoint=self._endpoint))

    @asynccontextmanager
    async def running(self):
        """The session manager's task group, for the app's lifespan."""
        async with self.server.session_manager.run():
            yield
