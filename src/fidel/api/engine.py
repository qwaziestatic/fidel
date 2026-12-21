"""What /search and /ask do, shared by the HTTP endpoints and the MCP tools at /mcp.

One Engine per app. POST /ask and the ask_amharic tool both call Engine.ask, so the question
cache, the rate limit, the LLM timeout fallback (status "unavailable" with the passages) and
the "ask" log line are the same whichever door a question comes in by. Only the limiter key
differs: the client IP for the web page, none for the Telegram bot (it limits per user), the
MCP key for MCP clients.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass

from fidel.answer import answer_from
from fidel.api.limits import QuestionCache, RateLimiter, normalize_question
from fidel.api.schemas import MAX_QUESTION_CHARS, AskResponse, Citation, PassageOut
from fidel.api.service import ApiConfig, Services
from fidel.llm import LLMError, QuotaExhausted

log = logging.getLogger("fidel.api")

UNAVAILABLE = "መልሱ አሁን ሊገኝ አልቻለም። ከታች የተፈለጉትን ምንጮች ማንበብ ይችላሉ፤ እባክዎ ቆይተው እንደገና ይሞክሩ።"
RATE_LIMITED = "ብዙ ጥያቄዎች በአጭር ጊዜ ተልከዋል። እባክዎ ከ{seconds} ሰከንድ በኋላ እንደገና ይሞክሩ።"
TOO_LONG = f"ጥያቄው ከ{MAX_QUESTION_CHARS} ፊደላት መብለጥ የለበትም።"
EMPTY = "እባክዎ ጥያቄ ይጻፉ።"
SEARCH_FAILED = "ፍለጋው አሁን አልሠራም። እባክዎ ቆይተው እንደገና ይሞክሩ።"


def ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000, 1)


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def wait_seconds(wait: float) -> int:
    """A limiter wait as whole seconds for Retry-After and messages (at least 1)."""
    return max(1, round(wait + 0.5))


class EngineError(Exception):
    """A request /ask or a tool refuses: kind is empty, rate_limited or search_failed."""

    def __init__(self, kind: str, message: str, retry_after_s: int | None = None) -> None:
        super().__init__(message)
        self.kind, self.message, self.retry_after_s = kind, message, retry_after_s


@dataclass
class SearchOutcome:
    results: list  # fidel.retrieval.search.Result
    latency_ms: float | None


class Engine:
    def __init__(self, config: ApiConfig) -> None:
        self.config = config
        self.services: Services | None = None  # set at startup
        self.limiter = RateLimiter([(config.ask_per_minute, 60.0), (config.ask_per_hour, 3600.0)])
        # MCP search_amharic: no LLM cost, so a looser limit than ask (per MCP key).
        self.search_limiter = RateLimiter([(config.mcp_search_per_minute, 60.0)])
        self.cache = QuestionCache(config.cache_size)
        self._search_lock = threading.Lock()  # one database connection: one search at a time

    def _search_sync(self, query: str, k: int, mode: str):
        with self._search_lock:
            return self.services.searcher.search(query, k=k, mode=mode)

    async def search(self, query: str, k: int, mode: str, rid: str) -> SearchOutcome:
        """Ranked chunks; EngineError(search_failed) if the search itself fails."""
        started = time.perf_counter()
        try:
            results = await asyncio.to_thread(self._search_sync, query, k, mode)
        except Exception:
            log.exception("search_failed", extra={"fields": {"request_id": rid}})
            raise EngineError("search_failed", SEARCH_FAILED) from None
        return SearchOutcome(results, ms(time.perf_counter() - started))

    def check_limit(self, limiter: RateLimiter, key: str | None) -> None:
        """EngineError(rate_limited) when `key` is over its limit; None skips the check."""
        if key is None:
            return
        wait = limiter.hit(key)
        if wait > 0:
            seconds = wait_seconds(wait)
            raise EngineError("rate_limited", RATE_LIMITED.format(seconds=seconds), seconds)

    async def ask(self, question: str, rid: str, *, limit_key: str | None, via: str) -> AskResponse:
        """A cited answer, or the passages with status "unavailable" when the LLM is out of
        quota, too slow or failing. Raises EngineError for an empty question, a client over its
        limit (limit_key) or a failed search."""
        cfg = self.config
        started = time.perf_counter()
        question = normalize_question(question)
        if not question:
            raise EngineError("empty", EMPTY)
        self.check_limit(self.limiter, limit_key)

        key = (question, cfg.k, cfg.mode, cfg.prompt_version)
        hit = self.cache.get(key)
        if hit is not None:
            total = ms(time.perf_counter() - started)
            out = hit.model_copy(
                update={
                    "request_id": rid,
                    "cached": True,
                    "latency_ms": {"retrieve": 0.0, "generate": 0.0, "total": total},
                }
            )
            log_ask(rid, out, cache="hit", via=via)
            return out

        results = (await self.search(question, cfg.k, cfg.mode, rid)).results
        retrieved = time.perf_counter()

        services = self.services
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
            "retrieve": ms(retrieved - started),
            "generate": ms(done - retrieved),
            "total": ms(done - started),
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
            self.cache.put(key, out)
        log_ask(rid, out, cache="miss", via=via, question_chars=len(question))
        return out


def log_ask(rid: str, out: AskResponse, **fields) -> None:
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
