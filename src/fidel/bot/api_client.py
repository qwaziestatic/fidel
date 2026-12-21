"""The bot's HTTP client for the Fidel API (POST /ask, GET /health).

Every request carries BOT_API_KEY in the X-Bot-Api-Key header, so the API skips its per-IP
limit for the bot (the bot limits each Telegram user itself). The header value is never
logged; httpx does not log headers, and the bot's log redactor removes the key anyway.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from fidel.api.limits import BOT_KEY_HEADER


@dataclass
class ApiReply:
    """status_code None: the API could not be reached (connection refused, timeout)."""

    status_code: int | None
    body: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None  # the exception's class name when unreachable

    @property
    def request_id(self) -> str | None:
        return self.body.get("request_id")


class ApiClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_s: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            headers={BOT_KEY_HEADER: api_key, "User-Agent": "fidel-bot"},
            transport=transport,
        )

    def __repr__(self) -> str:  # never show the headers
        return f"ApiClient(base_url={str(self._client.base_url)!r})"

    async def _send(self, method: str, path: str, **kwargs) -> ApiReply:
        started = time.perf_counter()
        headers = {"X-Request-ID": uuid.uuid4().hex[:16]}
        try:
            response = await self._client.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            return ApiReply(None, latency_ms=_ms(started), error=type(exc).__name__)
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        return ApiReply(response.status_code, body, latency_ms=_ms(started))

    async def ask(self, question: str) -> ApiReply:
        return await self._send("POST", "/ask", json={"question": question})

    async def health(self) -> ApiReply:
        return await self._send("GET", "/health")

    async def aclose(self) -> None:
        await self._client.aclose()


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
