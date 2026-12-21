"""Settings from the environment and .env (git-ignored). Never log the database URL."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DEFAULT_EMBED_MODEL = "rasyosef/roberta-amharic-text-embedding-base"
DEFAULT_EMBED_DIM = 768


def database_url() -> str:
    """DATABASE_URL, or one built from the POSTGRES_* variables with docker-compose.yml's
    defaults (the local development database, bound to 127.0.0.1)."""
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    user = os.environ.get("POSTGRES_USER", "fidel")
    password = os.environ.get("POSTGRES_PASSWORD", "change-me")
    port = os.environ.get("POSTGRES_PORT", "5433")
    name = os.environ.get("POSTGRES_DB", "fidel")
    return f"postgresql://{user}:{password}@localhost:{port}/{name}"


def embed_model() -> str:
    return os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)


def embed_dim() -> int:
    return int(os.environ.get("EMBED_DIM", DEFAULT_EMBED_DIM))


def llm_provider() -> str:
    return os.environ.get("LLM_PROVIDER", "gemini")


def llm_model() -> str:
    """LLM_MODEL from .env. There is no default: a model name is never guessed."""
    model = os.environ.get("LLM_MODEL", "")
    if not model or model == "your-model-name":
        raise SystemExit("LLM_MODEL is not set in .env")
    return model


def judge_model() -> str:
    """JUDGE_MODEL from .env: the model that grades answers, kept apart from LLM_MODEL so a
    model never grades its own answers. No default."""
    model = os.environ.get("JUDGE_MODEL", "")
    if not model or model == "your-judge-model-name":
        raise SystemExit("JUDGE_MODEL is not set in .env")
    return model


def llm_requests_per_minute() -> float:
    """Requests per minute allowed per model (free tier: 15)."""
    return float(os.environ.get("LLM_REQUESTS_PER_MINUTE", 15))


def llm_requests_per_day() -> int:
    """Requests per day allowed per model (free tier: 500)."""
    return int(os.environ.get("LLM_REQUESTS_PER_DAY", 500))


def llm_cache_dir() -> str | None:
    """LLM_CACHE_DIR: where cached LLM replies go, if not data/llm_cache. The daily usage count
    stays in data/llm_cache/usage.json either way, so the quota is counted in one place."""
    return os.environ.get("LLM_CACHE_DIR") or None


PLACEHOLDER_PREFIX = "your-"  # .env.example placeholders look like your-api-key


def optional_secret(name: str) -> str | None:
    """A secret from the environment (.env), or None when it is unset or still the .env.example
    placeholder. Never print or log the returned value."""
    value = os.environ.get(name, "").strip()
    if not value or value.startswith(PLACEHOLDER_PREFIX):
        return None
    return value


def llm_api_key() -> str:
    """LLM_API_KEY from .env. Never print or log the returned value."""
    key = os.environ.get("LLM_API_KEY", "")
    if not key or key == "your-api-key":
        raise SystemExit("LLM_API_KEY is not set in .env")
    return key
