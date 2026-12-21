"""Request limits for the API: client IP behind a proxy, per-IP rate limit, question cache.

Client IP: the TCP peer address, unless the peer is a trusted proxy (TRUSTED_PROXIES, e.g. the
Caddy container in Step 12). Only then is X-Forwarded-For read, from the right: the first
address that is not itself a trusted proxy is the client. A client cannot spoof its address by
sending its own X-Forwarded-For, because that header is ignored unless a trusted proxy sent it.

Rate limit: sliding windows per IP (in memory; one process, so no shared store is needed).

Bot key: the Telegram bot sends BOT_API_KEY in the X-Bot-Api-Key header; a request with the
right key skips the per-IP limit (every bot user would otherwise share the bot's one address),
because the bot limits each Telegram user itself. The key is compared in constant time.

Question cache: answers keyed on the question after NFC and whitespace cleanup (plus k, mode
and prompt version), so a repeated question skips retrieval and the LLM. It sits on top of the
LLM client's disk cache, which still catches a repeat after a restart.
"""

from __future__ import annotations

import hmac
import ipaddress
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from typing import Any

Network = ipaddress.IPv4Network | ipaddress.IPv6Network

BOT_KEY_HEADER = "X-Bot-Api-Key"


def key_matches(supplied: str | None, expected: str | None) -> bool:
    """Whether a supplied key equals the configured one, compared in constant time
    (hmac.compare_digest). False when either is missing."""
    if not supplied or not expected:
        return False
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def bot_key_matches(supplied: str | None, expected: str | None) -> bool:
    """Whether the request's bot key is BOT_API_KEY (see key_matches)."""
    return key_matches(supplied, expected)


def parse_networks(spec: str | Iterable[str]) -> list[Network]:
    """'10.0.0.1, 172.18.0.0/16' -> networks. Raises ValueError on a bad entry."""
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    return [ipaddress.ip_network(item.strip(), strict=False) for item in items if item.strip()]


def _parse_ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(text.strip())
    except ValueError:
        return None


def _trusted(ip, networks: list[Network]) -> bool:
    return ip is not None and any(ip in net for net in networks)


def client_ip(peer: str | None, forwarded_for: str | None, trusted: list[Network]) -> str:
    """The client's address (see the module docstring)."""
    peer_ip = _parse_ip(peer or "")
    if peer_ip is None:
        return peer or "unknown"
    if not forwarded_for or not _trusted(peer_ip, trusted):
        return str(peer_ip)
    hops = [h for h in forwarded_for.split(",") if h.strip()]
    client = peer_ip
    for hop in reversed(hops):
        ip = _parse_ip(hop)
        if ip is None:  # garbage in the header: stop at the last address we could trust
            break
        client = ip
        if not _trusted(ip, trusted):
            break
    return str(client)


class RateLimiter:
    """At most `limit` requests per `window` seconds per key, for each (limit, window)."""

    def __init__(
        self,
        rules: Iterable[tuple[int, float]],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rules = [(int(n), float(w)) for n, w in rules if n > 0]
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._longest = max((w for _, w in self.rules), default=0.0)

    def hit(self, key: str) -> float:
        """Record a request; 0 when allowed, else the seconds to wait (nothing recorded)."""
        if not self.rules:
            return 0.0
        now = self._clock()
        with self._lock:
            times = self._hits.setdefault(key, deque())
            while times and now - times[0] >= self._longest:
                times.popleft()
            wait = 0.0
            for limit, window in self.rules:
                recent = [t for t in times if now - t < window]
                if len(recent) >= limit:
                    wait = max(wait, window - (now - recent[-limit]))
            if wait > 0:
                return wait
            times.append(now)
            if len(self._hits) > 10_000:  # forget idle clients
                self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] < 3600}
            return 0.0


def normalize_question(text: str) -> str:
    """NFC and collapsed whitespace: the question cache key (no folding, no lowercasing)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


class QuestionCache:
    """A small thread-safe LRU of finished /ask responses."""

    def __init__(self, size: int = 512) -> None:
        self.size = size
        self._items: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: tuple) -> Any | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            self.misses += 1
            return None

    def put(self, key: tuple, value: Any) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
