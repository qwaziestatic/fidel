"""Fidel's HTTP API: search, cited answers, health, and a small web page.

    uv run python -m fidel.api          # http://127.0.0.1:8000, docs at /docs

- GET /health: database, BM25 index and embedding model. Never calls the LLM.
- GET /search?q=&k=&mode=: ranked chunks with their source URLs.
- POST /ask {question}: a cited Amharic answer plus every passage searched. If the LLM is out
  of quota, slower than LLM_TIMEOUT_S or fails, the passages still come back with an Amharic
  notice (status "unavailable"); the API never answers with a bare 500.
- GET /: the web page.

The index and model load once at startup. /ask is rate-limited per client IP, except for the
Telegram bot, which sends BOT_API_KEY and limits each Telegram user itself; repeated questions
are served from an in-memory cache (fidel.api.limits).
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from fidel.answer import answer_from
from fidel.api.limits import (
    BOT_KEY_HEADER,
    QuestionCache,
    RateLimiter,
    bot_key_matches,
    client_ip,
    normalize_question,
)
from fidel.api.schemas import (
    MAX_QUESTION_CHARS,
    AskRequest,
    AskResponse,
    Citation,
    HealthResponse,
    Hit,
    PassageOut,
    SearchResponse,
)
from fidel.api.service import ApiConfig, Services
from fidel.llm import LLMError, QuotaExhausted

log = logging.getLogger("fidel.api")
PAGE = Path(__file__).parent / "static" / "index.html"

UNAVAILABLE = "መልሱ አሁን ሊገኝ አልቻለም። ከታች የተፈለጉትን ምንጮች ማንበብ ይችላሉ፤ እባክዎ ቆይተው እንደገና ይሞክሩ።"
RATE_LIMITED = "ብዙ ጥያቄዎች በአጭር ጊዜ ተልከዋል። እባክዎ ከ{seconds} ሰከንድ በኋላ እንደገና ይሞክሩ።"
TOO_LONG = f"ጥያቄው ከ{MAX_QUESTION_CHARS} ፊደላት መብለጥ የለበትም።"
EMPTY = "እባክዎ ጥያቄ ይጻፉ።"
SEARCH_FAILED = "ፍለጋው አሁን አልሠራም። እባክዎ ቆይተው እንደገና ይሞክሩ።"
INTERNAL = "ያልተጠበቀ ስህተት ተፈጥሯል። እባክዎ ቆይተው እንደገና ይሞክሩ።"
BAD_BOT_KEY = "የቦቱ ቁልፍ ትክክል አይደለም።"
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000, 1)


def create_app(
    services: Services | Callable[[], Services] | None = None, config: ApiConfig | None = None
) -> FastAPI:
    """The app. `services` is a Services object or a factory called at startup (default: the
    real index, model and LLM client)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = app.state.config
        if services is None:
            from fidel.api.service import default_services

            started = time.perf_counter()
            app.state.services = await asyncio.to_thread(default_services, cfg)
            log.info("startup", extra={"fields": {"load_ms": _ms(time.perf_counter() - started)}})
        elif callable(services):
            app.state.services = services()
        else:
            app.state.services = services
        yield

    app = FastAPI(
        title="Fidel",
        summary="Search and cited answers over Amharic Wikipedia",
        description="Every passage and answer links its source article (CC BY-SA 4.0).",
        version="0.1.0",
        lifespan=lifespan,
    )
    cfg = config or ApiConfig.from_env()
    app.state.config = cfg
    app.state.limiter = RateLimiter([(cfg.ask_per_minute, 60.0), (cfg.ask_per_hour, 3600.0)])
    app.state.cache = QuestionCache(cfg.cache_size)
    search_lock = threading.Lock()  # one database connection: one search at a time

    def run_search(q: str, k: int, mode: str):
        with search_lock:
            return app.state.services.searcher.search(q, k=k, mode=mode)

    # ------------------------------------------------------------------ middleware, errors

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex[:16]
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
                    "ms": _ms(time.perf_counter() - started),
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

    @app.get("/search", response_model=SearchResponse)
    async def search(
        request: Request,
        q: str = Query(min_length=1, max_length=MAX_QUESTION_CHARS, description="The query"),
        k: int = Query(10, ge=1, le=50),
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
    ):
        rid = request.state.request_id
        started = time.perf_counter()
        try:
            results = await asyncio.to_thread(run_search, q, k, mode)
        except Exception:
            log.exception("search_failed", extra={"fields": {"request_id": rid}})
            return JSONResponse(
                {"error": "search_failed", "message": SEARCH_FAILED, "request_id": rid},
                status_code=503,
            )
        return SearchResponse(
            request_id=rid,
            query=q,
            mode=mode,
            k=k,
            results=[Hit(**vars(r)) for r in results],
            latency_ms={"retrieve": _ms(time.perf_counter() - started)},
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request):
        rid = request.state.request_id
        started = time.perf_counter()
        bot_key = request.headers.get(BOT_KEY_HEADER)
        via = "web"
        if bot_key is not None:
            # A wrong key is refused outright, so a misconfigured bot fails loudly instead of
            # all its users sharing one IP's limit. The key itself is never logged.
            if not bot_key_matches(bot_key, cfg.bot_api_key):
                log.warning("bad_bot_key", extra={"fields": {"request_id": rid}})
                return JSONResponse(
                    {"error": "invalid_bot_key", "message": BAD_BOT_KEY, "request_id": rid},
                    status_code=401,
                )
            via = "bot"
        question = normalize_question(body.question)
        if not question:
            return JSONResponse(
                {"error": "invalid_request", "message": EMPTY, "request_id": rid},
                status_code=422,
            )
        ip = client_ip(
            request.client.host if request.client else None,
            request.headers.get("x-forwarded-for"),
            cfg.trusted_proxies,
        )
        wait = 0.0 if via == "bot" else app.state.limiter.hit(ip)
        if wait > 0:
            seconds = max(1, round(wait + 0.5))
            return JSONResponse(
                {
                    "error": "rate_limited",
                    "message": RATE_LIMITED.format(seconds=seconds),
                    "retry_after_s": seconds,
                    "request_id": rid,
                },
                status_code=429,
                headers={"Retry-After": str(seconds)},
            )

        key = (question, cfg.k, cfg.mode, cfg.prompt_version)
        hit = app.state.cache.get(key)
        if hit is not None:
            total = _ms(time.perf_counter() - started)
            out = hit.model_copy(
                update={
                    "request_id": rid,
                    "cached": True,
                    "latency_ms": {"retrieve": 0.0, "generate": 0.0, "total": total},
                }
            )
            _log_ask(rid, out, cache="hit", via=via)
            return out

        try:
            results = await asyncio.to_thread(run_search, question, cfg.k, cfg.mode)
        except Exception:
            log.exception("search_failed", extra={"fields": {"request_id": rid}})
            return JSONResponse(
                {"error": "search_failed", "message": SEARCH_FAILED, "request_id": rid},
                status_code=503,
            )
        retrieved = time.perf_counter()

        services: Services = app.state.services
        reason, ans = None, None
        if services.llm is None:
            reason = "error"
        else:
            try:
                ans = await asyncio.wait_for(
                    asyncio.to_thread(
                        answer_from,
                        question,
                        results,
                        services.llm,
                        cfg.mode,
                        cfg.k,
                        prompt_version=cfg.prompt_version,
                    ),
                    timeout=cfg.llm_timeout_s,
                )
            except TimeoutError:
                reason = "timeout"
            except QuotaExhausted:
                reason = "quota"
            except LLMError as exc:
                reason = "error"
                log.warning("llm_failed", extra={"fields": {"request_id": rid, "code": exc.code}})
            except Exception:
                reason = "error"
                log.exception("llm_failed", extra={"fields": {"request_id": rid}})
        done = time.perf_counter()
        latency = {
            "retrieve": _ms(retrieved - started),
            "generate": _ms(done - retrieved),
            "total": _ms(done - started),
        }

        cited = {c["n"] for c in ans.citations} if ans else set()
        passages = [
            PassageOut(
                n=i,
                chunk_id=r.chunk_id,
                title=r.title,
                url=r.url,
                text=r.text,
                score=r.score,
                cited=i in cited,
            )
            for i, r in enumerate(results, start=1)
        ]
        if ans is None:
            out = AskResponse(
                request_id=rid,
                question=question,
                status="unavailable",
                message=UNAVAILABLE,
                unavailable_reason=reason,
                passages=passages,
                cached=False,
                model=services.llm.model if services.llm else None,
                prompt_version=cfg.prompt_version,
                latency_ms=latency,
            )
        else:
            out = AskResponse(
                request_id=rid,
                question=question,
                status="ok",
                kind=ans.kind,
                answer=ans.text,
                citations=[Citation(**c) for c in ans.citations],
                invalid_citations=ans.invalid_citations,
                foreign_chars=ans.foreign_chars,
                passages=passages,
                cached=False,
                llm_cached=ans.cached,
                model=ans.model,
                prompt_version=ans.prompt_version,
                latency_ms=latency,
                tokens=ans.tokens,
            )
            app.state.cache.put(key, out)
        _log_ask(rid, out, cache="miss", via=via, question_chars=len(question))
        return out

    return app


def _log_ask(rid: str, out: AskResponse, **fields) -> None:
    log.info(
        "ask",
        extra={
            "fields": {
                "request_id": rid,
                "status": out.status,
                "kind": out.kind,
                "reason": out.unavailable_reason,
                "llm_cached": out.llm_cached,
                "retrieve_ms": out.latency_ms.get("retrieve"),
                "generate_ms": out.latency_ms.get("generate"),
                "total_ms": out.latency_ms.get("total"),
                "tokens": out.tokens,
                "n_citations": len(out.citations),
                **fields,
            }
        },
    )
