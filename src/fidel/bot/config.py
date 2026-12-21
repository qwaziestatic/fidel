"""Bot settings, read from the environment (.env locally; env_file in docker-compose.yml).

TELEGRAM_BOT_TOKEN, TELEGRAM_ADMIN_ID, BOT_API_KEY and FEEDBACK_SALT are required. Their values
are never printed, logged or put in a repr: errors name the setting, never its value.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from urllib.parse import quote

from fidel import settings  # also loads .env
from fidel.settings import optional_secret

REQUIRED = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_ADMIN_ID", "BOT_API_KEY", "FEEDBACK_SALT")
MIN_SECRET_CHARS = 16
# BotFather tokens look like 123456789:AAE...; checked loosely, only to catch a pasted typo.
TOKEN_RE = re.compile(r"^\d{5,}:[A-Za-z0-9_-]{30,}$")


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def problems(env: dict[str, str] | None = None) -> dict[str, str]:
    """{setting name: what is wrong} for the required settings; empty when all are usable.
    The messages never contain the values."""
    env = os.environ if env is None else env
    out: dict[str, str] = {}

    def value(name: str) -> str | None:
        raw = env.get(name, "").strip()
        return None if not raw or raw.startswith(settings.PLACEHOLDER_PREFIX) else raw

    for name in REQUIRED:
        if value(name) is None:
            out[name] = "missing (unset or still the .env.example placeholder)"
    token = value("TELEGRAM_BOT_TOKEN")
    if token and not TOKEN_RE.match(token):
        out["TELEGRAM_BOT_TOKEN"] = "does not look like a BotFather token (digits:letters)"
    admin = value("TELEGRAM_ADMIN_ID")
    if admin and not admin.isdigit():
        out["TELEGRAM_ADMIN_ID"] = "must be your numeric Telegram user id"
    for name in ("BOT_API_KEY", "FEEDBACK_SALT"):
        secret = value(name)
        if secret and len(secret) < MIN_SECRET_CHARS:
            out[name] = f"too short (use at least {MIN_SECRET_CHARS} random characters)"
    return out


@dataclass(frozen=True)
class BotConfig:
    token: str = field(repr=False)
    admin_id: int
    api_key: str = field(repr=False)
    salt: str = field(repr=False)
    api_url: str = "http://127.0.0.1:8000"
    api_timeout_s: float = 45.0  # the API gives up on the LLM after LLM_TIMEOUT_S (20 s)
    per_minute: int = 5  # questions per Telegram user
    per_hour: int = 60
    webhook_url: str | None = None  # set: webhook mode (production); unset: long polling
    webhook_port: int = 8443

    @classmethod
    def from_env(cls) -> BotConfig:
        wrong = problems()
        if wrong:
            raise SystemExit(
                "Bot settings to fix in .env: "
                + "; ".join(f"{name} {why}" for name, why in wrong.items())
            )
        return cls(
            token=optional_secret("TELEGRAM_BOT_TOKEN") or "",
            admin_id=int(os.environ["TELEGRAM_ADMIN_ID"].strip()),
            api_key=optional_secret("BOT_API_KEY") or "",
            salt=optional_secret("FEEDBACK_SALT") or "",
            api_url=os.environ.get("FIDEL_API_URL", "").strip() or "http://127.0.0.1:8000",
            per_minute=_int_env("BOT_RATE_PER_MINUTE", 5),
            per_hour=_int_env("BOT_RATE_PER_HOUR", 60),
            webhook_url=os.environ.get("TELEGRAM_WEBHOOK_URL", "").strip() or None,
            webhook_port=_int_env("TELEGRAM_WEBHOOK_PORT", 8443),
        )

    def secrets(self) -> list[str]:
        """Every form of every secret that could end up in a log line: the token as is, URL
        encoded (it sits in Telegram API URLs), and its secret half after the colon."""
        out = {self.token, quote(self.token, safe=""), self.api_key, self.salt}
        if ":" in self.token:
            out.add(self.token.split(":", 1)[1])
        return sorted((s for s in out if s), key=len, reverse=True)
