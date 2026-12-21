"""The stdio server's backend: GET /search and POST /ask on the running API (FIDEL_API_URL).

The API's own limits apply (per client IP on /ask), and its 429 Retry-After becomes the tool
error's wait. Imports only httpx: no torch, no retrieval code.
"""

from __future__ import annotations

from typing import Any

import httpx

from fidel.mcp.tools import BackendError

DEFAULT_API_URL = "http://127.0.0.1:8000"


class HttpBackend:
    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        timeout_s: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            headers={"User-Agent": "fidel-mcp-stdio"},
            transport=transport,
        )

    async def _send(self, method: str, path: str, **kwargs) -> dict[str, Any]:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise BackendError(
                "unavailable",
                f"the Fidel API at {self.base_url} is not reachable ({type(exc).__name__}). "
                "Start it with: uv run poe api",
            ) from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code == 200 and isinstance(body, dict):
            return body
        if response.status_code == 429:
            retry = response.headers.get("Retry-After", "")
            raise BackendError(
                "rate_limited", "too many calls", int(retry) if retry.isdigit() else None
            )
        if response.status_code == 422:
            raise BackendError(
                "invalid", "the API rejected the input (empty or over 300 characters)"
            )
        raise BackendError("unavailable", f"the Fidel API answered HTTP {response.status_code}")

    async def search(self, query: str, k: int, mode: str) -> dict[str, Any]:
        return await self._send("GET", "/search", params={"q": query, "k": k, "mode": mode})

    async def ask(self, question: str) -> dict[str, Any]:
        return await self._send("POST", "/ask", json={"question": question})

    async def aclose(self) -> None:
        await self._client.aclose()
