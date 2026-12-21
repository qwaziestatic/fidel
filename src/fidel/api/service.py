"""What the API needs at run time, built once at startup: the searcher, the LLM client, health
checks and settings. Tests build a Services object from fakes instead."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fidel.answer import DEFAULT_K, DEFAULT_MODE, DEFAULT_PROMPT_VERSION, PROMPTS
from fidel.api.limits import Network, parse_networks
from fidel.llm import LLMClient
from fidel.retrieval.search import Searcher
from fidel.settings import optional_secret

log = logging.getLogger("fidel.api")

Check = Callable[[], str]  # returns a short detail; raises when the component is not usable


DEFAULT_MCP_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")


def _hosts(spec: str) -> list[str]:
    """MCP_ALLOWED_HOSTS ('a.example.com, 127.0.0.1:*'); empty: local addresses only."""
    hosts = [h.strip() for h in spec.split(",") if h.strip()]
    return hosts or list(DEFAULT_MCP_HOSTS)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


@dataclass
class ApiConfig:
    """API settings from the environment (see .env.example)."""

    k: int = DEFAULT_K
    mode: str = DEFAULT_MODE
    prompt_version: int = DEFAULT_PROMPT_VERSION
    llm_timeout_s: float = 20.0  # p95 generation in results/answers.md was about 10 s
    ask_per_minute: int = 5
    ask_per_hour: int = 60
    trusted_proxies: list[Network] = field(default_factory=list)
    cache_size: int = 512
    llm_max_retries: int = 1  # the request timeout bounds the wait anyway
    # BOT_API_KEY: requests that carry it (X-Bot-Api-Key) skip the per-IP limit; the bot
    # limits each Telegram user itself. None: no request skips the limit. Kept out of repr.
    bot_api_key: str | None = field(default=None, repr=False)
    # MCP_API_KEY: the Bearer key for /mcp. None (unset or the placeholder): /mcp not mounted.
    mcp_api_key: str | None = field(default=None, repr=False)
    # MCP_ALLOWED_HOSTS: Host header values /mcp accepts (DNS-rebinding protection); ":*"
    # allows any port. Step 12 adds the public host name.
    mcp_allowed_hosts: list[str] = field(default_factory=lambda: list(DEFAULT_MCP_HOSTS))
    mcp_search_per_minute: int = 30  # search_amharic per MCP key (no LLM cost)

    @classmethod
    def from_env(cls) -> ApiConfig:
        version = _env_int("ANSWER_PROMPT_VERSION", DEFAULT_PROMPT_VERSION)
        if version not in PROMPTS:
            raise SystemExit(f"ANSWER_PROMPT_VERSION={version} is not one of {sorted(PROMPTS)}")
        return cls(
            prompt_version=version,
            llm_timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "").strip() or 20.0),
            ask_per_minute=_env_int("ASK_RATE_PER_MINUTE", 5),
            ask_per_hour=_env_int("ASK_RATE_PER_HOUR", 60),
            trusted_proxies=parse_networks(os.environ.get("TRUSTED_PROXIES", "")),
            cache_size=_env_int("ASK_CACHE_SIZE", 512),
            bot_api_key=optional_secret("BOT_API_KEY"),
            mcp_api_key=optional_secret("MCP_API_KEY"),
            mcp_allowed_hosts=_hosts(os.environ.get("MCP_ALLOWED_HOSTS", "")),
            mcp_search_per_minute=_env_int("MCP_SEARCH_PER_MINUTE", 30),
        )


@dataclass
class Services:
    searcher: Searcher
    llm: LLMClient | None  # None when LLM_* is not configured: /ask answers "unavailable"
    checks: dict[str, Check]
    info: dict[str, Any] = field(default_factory=dict)


def default_services(config: ApiConfig) -> Services:
    """Load the BM25 index, the embedding model (pinned revision from the database) and the LLM
    client once. Never calls the LLM."""
    from fidel import settings
    from fidel.db import connect
    from fidel.retrieval.search import Bm25Backend, DenseBackend, fetch_chunks

    conn = connect(autocommit=True)
    bm25 = Bm25Backend()
    dense = DenseBackend(conn, settings.embed_model(), settings.embed_dim())
    searcher = Searcher(bm25=bm25, dense=dense, fetch=fetch_chunks(conn))
    searcher.search("ኢትዮጵያ", k=1)  # warm-up

    llm = None
    try:
        from fidel.llm import make_client

        llm = make_client("answer")
        llm.max_retries = config.llm_max_retries
    except SystemExit as exc:  # LLM not configured: search still works
        log.warning("llm_not_configured", extra={"fields": {"reason": str(exc)}})

    def database() -> str:
        conn.execute("SELECT 1").fetchone()
        return "ok"

    def bm25_index() -> str:
        if not bm25.ids:
            raise RuntimeError("empty BM25 index")
        return f"{len(bm25.ids)} chunks"

    def model() -> str:
        if dense.model is None:
            raise RuntimeError("embedding model not loaded")
        return f"{settings.embed_model()}@{dense.revision[:12]}"

    return Services(
        searcher=searcher,
        llm=llm,
        checks={"database": database, "bm25_index": bm25_index, "model": model},
        info={"llm_model": llm.model if llm else None},
    )
