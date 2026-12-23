"""Fidel's HTTP API: search, cited answers, health, and a small web page.

    uv run python -m fidel.api          # http://127.0.0.1:8000, docs at /docs

- GET /health: database, BM25 index and embedding model. Never calls the LLM.
- GET /search?q=&k=&mode=: ranked chunks with their source URLs.
- POST /ask {question}: a cited Amharic answer plus every passage searched. If the LLM is out
  of quota, slower than LLM_TIMEOUT_S or fails, the passages still come back with an Amharic
  notice (status "unavailable"); the API never answers with a bare 500.
- GET /: the web page.
- /mcp: the MCP server over streamable HTTP (search_amharic, ask_amharic), mounted only when
  MCP_API_KEY is set; every request needs `Authorization: Bearer <MCP_API_KEY>`. See
  fidel.api.mcp_http and docs/mcp.md.

The index and model load once at startup. /ask is rate-limited per client IP, except for the
Telegram bot, which sends BOT_API_KEY and limits each Telegram user itself; repeated questions
are served from an in-memory cache (fidel.api.limits). /ask and the ask_amharic tool share
one code path (fidel.api.engine).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from fidel.api.engine import (
    EMPTY,
    RATE_LIMITED,
    SEARCH_FAILED,
    TOO_LONG,
    UNAVAILABLE,
    Engine,
    EngineError,
    ms,
    new_request_id,
)
from fidel.api.limits import BOT_KEY_HEADER, bot_key_matches, client_ip
from fidel.api.schemas import (
    MAX_QUESTION_CHARS,
    AskRequest,
    AskResponse,
    HealthResponse,
    Hit,
    SearchResponse,
)
from fidel.api.service import ApiConfig, Services

log = logging.getLogger("fidel.api")
PAGE = Path(__file__).parent / "static" / "index.html"

__all__ = ["EMPTY", "RATE_LIMITED", "SEARCH_FAILED", "TOO_LONG", "UNAVAILABLE", "create_app"]

INTERNAL = "ያልተጠበቀ ስህተት ተፈጥሯል። እባክዎ ቆይተው እንደገና ይሞክሩ።"
BAD_BOT_KEY = "የቦቱ ቁልፍ ትክክል አይደለም።"
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_STATUS = {"empty": 422, "rate_limited": 429, "search_failed": 503}
_ERROR = {
    "empty": "invalid_request",
    "rate_limited": "rate_limited",
    "search_failed": "search_failed",
}


def _error_response(exc: EngineError, rid: str) -> JSONResponse:
    body = {"error": _ERROR[exc.kind], "message": exc.message, "request_id": rid}
    headers = None
    if exc.retry_after_s is not None:
        body["retry_after_s"] = exc.retry_after_s
        headers = {"Retry-After": str(exc.retry_after_s)}
    return JSONResponse(body, status_code=_STATUS[exc.kind], headers=headers)


def create_app(
    services: Services | Callable[[], Services] | None = None, config: ApiConfig | None = None
) -> FastAPI:
    """The app. `services` is a Services object or a factory called at startup (default: the
    real index, model and LLM client)."""
    cfg = config or ApiConfig.from_env()
    engine = Engine(cfg)
    mcp = None
    if cfg.mcp_api_key:  # no key, no MCP endpoint: /mcp is a plain 404
        from fidel.api.mcp_http import McpEndpoint

        mcp = McpEndpoint(engine, cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            from fidel.api.service import default_services

            started = time.perf_counter()
            loaded = await asyncio.to_thread(default_services, cfg)
            log.info("startup", extra={"fields": {"load_ms": ms(time.perf_counter() - started)}})
        elif callable(services):
            loaded = services()
        else:
            loaded = services
        app.state.services = engine.services = loaded
        async with mcp.running() if mcp else contextlib.nullcontext():
            yield

    app = FastAPI(
        title="Fidel",
        summary="Search and cited answers over Amharic Wikipedia",
        description="Every passage and answer links its source article (CC BY-SA 4.0).",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.engine = engine
    if mcp is not None:
        mcp.mount(app)

    # ------------------------------------------------------------------ middleware, errors

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID_RE.fullmatch(incoming) else new_request_id()
        request.state.request_id = rid
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled", extra={"fields": {"request_id": rid}})
            response = JSONResponse(
                {"error": "internal", "message": INTERNAL, "request_id": rid}, status_code=500
            )
        response.headers["X-Request-ID"] = rid
        log.info(
            "request",
            extra={
                "fields": {
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": ms(time.perf_counter() - started),
                }
            },
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        too_long = any(e.get("type") == "string_too_long" for e in exc.errors())
        return JSONResponse(
            {
                "error": "invalid_request",
                "message": TOO_LONG if too_long else EMPTY,
                "detail": [
                    {"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()
                ],
                "request_id": request.state.request_id,
            },
            status_code=422,
        )

    # ------------------------------------------------------------------ endpoints

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE, media_type="text/html; charset=utf-8")

    @app.get("/health", response_model=HealthResponse)
    async def health():
        """Database, BM25 index and embedding model. Never calls the LLM."""
        checks = {}
        for name, check in app.state.services.checks.items():
            try:
                checks[name] = {"ok": True, "detail": await asyncio.to_thread(check)}
            except Exception as exc:
                checks[name] = {"ok": False, "detail": type(exc).__name__}
        ok = all(c["ok"] for c in checks.values())
        body = {"status": "ok" if ok else "degraded", "checks": checks}
        return JSONResponse(body, status_code=200 if ok else 503)

    # Uptime monitors often send HEAD. Same handlers, so HEAD gets the same status and headers
    # (the server drops the body). Kept out of the schema: one operation per path there.
    app.add_api_route("/", page, methods=["HEAD"], include_in_schema=False)
    app.add_api_route("/health", health, methods=["HEAD"], include_in_schema=False)

    @app.get("/search", response_model=SearchResponse)
    async def search(
        request: Request,
        q: str = Query(min_length=1, max_length=MAX_QUESTION_CHARS, description="The query"),
        k: int = Query(10, ge=1, le=50),
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
    ):
        rid = request.state.request_id
        try:
            found = await engine.search(q, k, mode, rid)
        except EngineError as exc:
            return _error_response(exc, rid)
        return SearchResponse(
            request_id=rid,
            query=q,
            mode=mode,
            k=k,
            results=[Hit(**vars(r)) for r in found.results],
            latency_ms={"retrieve": found.latency_ms},
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request):
        rid = request.state.request_id
        bot_key = request.headers.get(BOT_KEY_HEADER)
        limit_key, via = None, "web"
        if bot_key is not None:
            # A wrong key is refused outright, so a misconfigured bot fails loudly instead of
            # all its users sharing one IP's limit. The key itself is never logged.
            if not bot_key_matches(bot_key, cfg.bot_api_key):
                log.warning("bad_bot_key", extra={"fields": {"request_id": rid}})
                return JSONResponse(
                    {"error": "invalid_bot_key", "message": BAD_BOT_KEY, "request_id": rid},
                    status_code=401,
                )
            via = "bot"  # the bot limits each Telegram user itself
        else:
            limit_key = client_ip(
                request.client.host if request.client else None,
                request.headers.get("x-forwarded-for"),
                cfg.trusted_proxies,
            )
        try:
            return await engine.ask(body.question, rid, limit_key=limit_key, via=via)
        except EngineError as exc:
            return _error_response(exc, rid)

    return app
