"""A small LLM client: retries, pacing, a daily request budget and an on-disk cache.

- A provider is a *transport*: a function (model, prompt, config) -> Reply (or plain text).
  Providers live in fidel.llm.providers (Gemini over the official SDK; Ollama is a stub).
- The API key is handed to the provider's SDK and never stored on this object, printed,
  logged or written to the cache.
- Pacing: at most one request every `min_interval` seconds per client (free tier: 15 a minute
  per model). Cache hits never wait.
- Daily budget: every request sent is counted per model and per quota day (midnight to
  midnight Pacific time, when the free-tier quota resets) in data/llm_cache/usage.json. When a
  model reaches `daily_limit`, or the server answers with a per-day quota error, the client
  raises QuotaExhausted instead of sending more. Scripts stop cleanly; a re-run the next day
  resumes from the cache.
- Rate limits (429 per minute), temporary server errors (500, 503, 504) and dropped
  connections are retried with exponential backoff, honouring the server's RetryInfo delay.
- Every response is cached on disk, keyed by a hash of the request (model, system prompt,
  prompt, schema, temperature), with its token counts and latency. The same request is never
  sent twice.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fidel import settings

CACHE_DIR = settings.ROOT / "data" / "llm_cache"
USAGE_FILE = "usage.json"
RETRY_CODES = {429, 500, 503, 504}
QUOTA_TZ = ZoneInfo("America/Los_Angeles")  # the free-tier daily quota resets at midnight PT


def _network_errors() -> tuple[type[BaseException], ...]:
    """Dropped connections and timeouts, worth a retry. google-genai sends requests with
    httpx2 (older releases: httpx)."""
    errors: list[type[BaseException]] = [ConnectionError, TimeoutError]
    for module in ("httpx2", "httpx"):
        with contextlib.suppress(ImportError):
            errors.append(importlib.import_module(module).TransportError)
    return tuple(errors)


NETWORK_ERRORS = _network_errors()


@dataclass
class Reply:
    """What a transport returns: the text and the provider's token counts."""

    text: str
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class Completion:
    """One generation. `latency_s` is the time of the API call that produced the text (for a
    cache hit: the original call's time, not the cache read)."""

    text: str
    model: str
    usage: dict[str, int]
    latency_s: float | None
    cached: bool


# transport(model, prompt, config) -> Reply or text; config holds system, schema, temperature.
Transport = Callable[[str, str, dict[str, Any]], "Reply | str"]


class LLMError(RuntimeError):
    """A request that failed for good (bad key, unknown model, retries used up)."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class QuotaExhausted(LLMError):
    """The model's daily request budget is used up. Stop and re-run after `resets_at`."""

    def __init__(self, model: str, used: int, limit: int, resets_at: datetime) -> None:
        super().__init__(
            f"daily request budget for {model} used up ({used} of {limit}); "
            f"it resets at {resets_at:%Y-%m-%d %H:%M %Z}",
            429,
        )
        self.model, self.used, self.limit, self.resets_at = model, used, limit, resets_at


def quota_day(now: datetime | None = None) -> str:
    """The quota day (Pacific date) of `now`."""
    now = now or datetime.now(UTC)
    return now.astimezone(QUOTA_TZ).date().isoformat()


def next_reset(now: datetime | None = None) -> datetime:
    """The next midnight Pacific time after `now`."""
    local = (now or datetime.now(UTC)).astimezone(QUOTA_TZ)
    midnight = datetime.combine(local.date() + timedelta(days=1), datetime.min.time())
    return midnight.replace(tzinfo=QUOTA_TZ)


class UsageLedger:
    """Requests sent per model and quota day, in a small JSON file shared by every script.

    Counts only requests sent by this project: calls made elsewhere with the same key are not
    seen. The server's per-day quota error is the backstop for those.
    """

    def __init__(self, path: Path | None, now: Callable[[], datetime] | None = None) -> None:
        self.path = path
        self._now = now or (lambda: datetime.now(UTC))
        self._memory: dict[str, dict[str, int]] = {}

    def _load(self) -> dict[str, dict[str, int]]:
        if self.path is None:
            return self._memory
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict[str, dict[str, int]]) -> None:
        if self.path is None:
            self._memory = data
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def today(self) -> str:
        return quota_day(self._now())

    def used(self, model: str) -> int:
        return self._load().get(self.today(), {}).get(model, 0)

    def today_counts(self) -> dict[str, int]:
        """Requests sent today per model (read only; the bot's /stats shows them)."""
        return dict(self._load().get(self.today(), {}))

    def add(self, model: str, n: int = 1) -> None:
        data = self._load()
        day = data.setdefault(self.today(), {})
        day[model] = day.get(model, 0) + n
        self._save(data)

    def mark_exhausted(self, model: str, limit: int) -> None:
        """The server said the day's quota is gone: record the model as at its limit."""
        data = self._load()
        day = data.setdefault(self.today(), {})
        day[model] = max(day.get(model, 0), limit)
        self._save(data)

    def resets_at(self) -> datetime:
        return next_reset(self._now())


def request_key(model: str, prompt: str, config: dict[str, Any]) -> str:
    payload = json.dumps(
        {"model": model, "prompt": prompt, "config": config}, ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _error_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def server_retry_delay(exc: Exception) -> float | None:
    """The delay a 429 response asks for (google.rpc.RetryInfo retryDelay, e.g. "7s")."""
    details = getattr(exc, "details", None)
    if not isinstance(details, dict):
        return None
    for item in details.get("error", {}).get("details", []) or []:
        delay = item.get("retryDelay") if isinstance(item, dict) else None
        if isinstance(delay, str):
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", delay)
            if match:
                return float(match.group(1))
    return None


def is_daily_quota_error(exc: Exception) -> bool:
    """A 429 whose google.rpc.QuotaFailure names a per-day quota (retrying today is useless)."""
    if _error_code(exc) != 429:
        return False
    details = getattr(exc, "details", None)
    if not isinstance(details, dict):
        return False
    for item in details.get("error", {}).get("details", []) or []:
        if not isinstance(item, dict):
            continue
        for violation in item.get("violations", []) or []:
            quota_id = str(violation.get("quotaId", "")) if isinstance(violation, dict) else ""
            if "PerDay" in quota_id:
                return True
    return False


def backoff_delay(attempt: int, base: float, cap: float, rng: random.Random) -> float:
    """Exponential backoff with jitter: base * 2**attempt, capped, times 1.0-1.25."""
    return min(cap, base * 2**attempt) * (1 + 0.25 * rng.random())


def _safe_message(exc: Exception) -> str:
    """The SDK's error status and message (never the request, which holds no key anyway)."""
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or type(exc).__name__
    return f"{status}: {message}" if status else str(message)


class LLMClient:
    def __init__(
        self,
        model: str,
        transport: Transport,
        cache_dir: Path | None = CACHE_DIR,
        max_retries: int = 6,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        seed: int = 0,
        min_interval: float = 0.0,
        daily_limit: int | None = None,
        ledger: UsageLedger | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self._transport = transport
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._rng = random.Random(seed)
        self.min_interval = min_interval
        self.daily_limit = daily_limit
        if ledger is None:
            ledger = UsageLedger(None if cache_dir is None else cache_dir / USAGE_FILE)
        self.ledger = ledger
        self._clock = clock
        self._last_sent: float | None = None
        # Pacing and the usage file are shared by threads (the API answers in worker threads).
        self._lock = threading.Lock()
        self.calls = 0  # API requests sent (cache hits excluded; each retry counts)
        self.cache_hits = 0

    def __repr__(self) -> str:
        return f"LLMClient(model={self.model!r}, cache_dir={str(self.cache_dir)!r})"

    def _cache_path(self, key: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / f"{key}.json"

    def cached(self, prompt: str, config: dict[str, Any]) -> dict[str, Any] | None:
        path = self._cache_path(request_key(self.model, prompt, config))
        if path is None or not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def remaining_today(self) -> int | None:
        """Requests this model may still send today, or None without a daily limit."""
        if self.daily_limit is None:
            return None
        return max(0, self.daily_limit - self.ledger.used(self.model))

    def is_cached(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> bool:
        config = {"system": system, "schema": schema, "temperature": temperature}
        return self.cached(prompt, config) is not None

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> Completion:
        """Text, token counts and latency for this prompt; from the cache when the same request
        was sent before."""
        config = {"system": system, "schema": schema, "temperature": temperature}
        hit = self.cached(prompt, config)
        if hit is not None:
            self.cache_hits += 1
            return Completion(
                hit["text"], self.model, hit.get("usage") or {}, hit.get("latency_s"), True
            )
        reply, latency = self._call(prompt, config)
        path = self._cache_path(request_key(self.model, prompt, config))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "model": self.model,
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "prompt": prompt,
                "config": config,
                "text": reply.text,
                "usage": reply.usage,
                "latency_s": round(latency, 3),
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(path)
        return Completion(reply.text, self.model, reply.usage, round(latency, 3), False)

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> str:
        """The model's text for this prompt; from the cache when the same request was sent."""
        return self.complete(prompt, system=system, schema=schema, temperature=temperature).text

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> Any:
        text = self.generate(prompt, system=system, schema=schema, temperature=temperature)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"model did not return JSON: {text[:200]!r}") from exc

    def _wait_for_slot(self) -> None:
        """Pacing and the daily budget, checked before every request sent (retries too). Takes
        a slot: counts the request and marks its send time, under a lock."""
        with self._lock:
            if self.daily_limit is not None:
                used = self.ledger.used(self.model)
                if used >= self.daily_limit:
                    raise QuotaExhausted(
                        self.model, used, self.daily_limit, self.ledger.resets_at()
                    )
            if self.min_interval > 0 and self._last_sent is not None:
                wait = self.min_interval - (self._clock() - self._last_sent)
                if wait > 0:
                    self._sleep(wait)
            self.calls += 1
            self.ledger.add(self.model)
            self._last_sent = self._clock()

    def _call(self, prompt: str, config: dict[str, Any]) -> tuple[Reply, float]:
        attempt = 0
        while True:
            self._wait_for_slot()
            try:
                started = time.perf_counter()
                out = self._transport(self.model, prompt, config)
                latency = time.perf_counter() - started
                return (out if isinstance(out, Reply) else Reply(out)), latency
            except LLMError:
                raise
            except Exception as exc:
                code = _error_code(exc)
                if is_daily_quota_error(exc):
                    limit = self.daily_limit or self.ledger.used(self.model)
                    with self._lock:
                        self.ledger.mark_exhausted(self.model, limit)
                    raise QuotaExhausted(
                        self.model, self.ledger.used(self.model), limit, self.ledger.resets_at()
                    ) from None
                retryable = code in RETRY_CODES or isinstance(exc, NETWORK_ERRORS)
                if not retryable or attempt >= self.max_retries:
                    raise LLMError(_safe_message(exc), code) from None
                delay = server_retry_delay(exc)
                if delay is None:
                    delay = backoff_delay(attempt, self.base_delay, self.max_delay, self._rng)
                self._sleep(min(delay, self.max_delay) + 0.5)
                attempt += 1
