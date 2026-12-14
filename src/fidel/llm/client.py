"""A minimal LLM client over the official Google Gen AI SDK.

- Settings come from .env: LLM_PROVIDER, LLM_MODEL, LLM_API_KEY. The key is handed to the SDK
  and never stored on this object, printed, logged or written to the cache.
- Rate limits (429), temporary server errors (500, 503, 504) and dropped connections are
  retried with exponential backoff, honouring the server's RetryInfo delay when it sends one.
- Every response is cached on disk, keyed by a hash of the request (model, system prompt,
  prompt, schema, temperature). The same request is never sent twice.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fidel import settings

CACHE_DIR = settings.ROOT / "data" / "llm_cache"
RETRY_CODES = {429, 500, 503, 504}


def _network_errors() -> tuple[type[BaseException], ...]:
    """Dropped connections and timeouts, worth a retry. google-genai sends requests with
    httpx2 (older releases: httpx)."""
    errors: list[type[BaseException]] = [ConnectionError, TimeoutError]
    for module in ("httpx2", "httpx"):
        with contextlib.suppress(ImportError):
            errors.append(importlib.import_module(module).TransportError)
    return tuple(errors)


NETWORK_ERRORS = _network_errors()

# transport(model, prompt, config) -> response text; config holds system, schema, temperature.
Transport = Callable[[str, str, dict[str, Any]], str]


class LLMError(RuntimeError):
    """A request that failed for good (bad key, unknown model, retries used up)."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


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
    ) -> None:
        self.model = model
        self._transport = transport
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._rng = random.Random(seed)
        self.calls = 0  # API calls made (cache hits excluded)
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

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> str:
        """The model's text for this prompt; from the cache when the same request was sent."""
        config = {"system": system, "schema": schema, "temperature": temperature}
        hit = self.cached(prompt, config)
        if hit is not None:
            self.cache_hits += 1
            return hit["text"]
        text = self._call(prompt, config)
        path = self._cache_path(request_key(self.model, prompt, config))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "model": self.model,
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "prompt": prompt,
                "config": config,
                "text": text,
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(path)
        return text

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

    def _call(self, prompt: str, config: dict[str, Any]) -> str:
        attempt = 0
        while True:
            try:
                self.calls += 1
                return self._transport(self.model, prompt, config)
            except LLMError:
                raise
            except Exception as exc:
                code = _error_code(exc)
                retryable = code in RETRY_CODES or isinstance(exc, NETWORK_ERRORS)
                if not retryable or attempt >= self.max_retries:
                    raise LLMError(_safe_message(exc), code) from None
                delay = server_retry_delay(exc)
                if delay is None:
                    delay = backoff_delay(attempt, self.base_delay, self.max_delay, self._rng)
                self._sleep(min(delay, self.max_delay) + 0.5)
                attempt += 1


def gemini_transport(api_key: str) -> Transport:
    """A transport over google-genai. The key lives only inside the SDK client."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def send(model: str, prompt: str, config: dict[str, Any]) -> str:
        kwargs: dict[str, Any] = {"temperature": config["temperature"]}
        if config.get("system"):
            kwargs["system_instruction"] = config["system"]
        if config.get("schema"):
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_json_schema"] = config["schema"]
        response = client.models.generate_content(
            model=model, contents=prompt, config=types.GenerateContentConfig(**kwargs)
        )
        text = response.text
        if not text:
            raise LLMError("empty response (blocked or no candidates)")
        return text

    return send


def default_client(cache_dir: Path | None = CACHE_DIR) -> LLMClient:
    provider = settings.llm_provider()
    if provider != "gemini":
        raise SystemExit(f"LLM_PROVIDER={provider!r} is not supported (only 'gemini')")
    return LLMClient(
        settings.llm_model(), gemini_transport(settings.llm_api_key()), cache_dir=cache_dir
    )
