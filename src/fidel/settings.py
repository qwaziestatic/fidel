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
