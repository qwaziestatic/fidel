"""Smoke tests for the repository skeleton."""

from pathlib import Path

import fidel

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_SETTINGS = {
    "DATABASE_URL",
    "EMBED_MODEL",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_ADMIN_ID",
}


def test_package_has_version():
    assert fidel.__version__


def _env_example() -> dict[str, str]:
    pairs = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            pairs[key.strip()] = value.strip()
    return pairs


def test_env_example_lists_every_setting():
    missing = REQUIRED_SETTINGS - _env_example().keys()
    assert not missing, f".env.example is missing: {sorted(missing)}"


def test_env_example_has_no_real_secrets():
    env = _env_example()
    for key in ("LLM_API_KEY", "TELEGRAM_BOT_TOKEN"):
        assert env[key].startswith("your-"), f"{key} must be a placeholder"
