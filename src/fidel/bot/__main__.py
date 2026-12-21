"""Run the bot: python -m fidel.bot [--check].

--check reports which bot settings are missing or malformed (names only, never values), whether
the API answers /health and accepts the bot key, and whether the bot tables exist. Exit code 0
when everything is ready.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

log = logging.getLogger("fidel.bot")


async def _check_api(api_url: str, api_key: str) -> tuple[bool, str]:
    from fidel.bot.api_client import ApiClient

    client = ApiClient(api_url, api_key, timeout_s=10.0)
    try:
        health = await client.health()
        if health.status_code is None:
            return False, f"{api_url} not reachable ({health.error}); start it: uv run poe api"
        status = health.body.get("status", "?")
        # An empty question is refused (422) after the key check (401), so this costs no LLM
        # call and shows whether the API knows the same BOT_API_KEY.
        probe = await client.ask(" ")
        if probe.status_code == 401:
            return (
                False,
                f"{api_url} up ({status}) but rejects BOT_API_KEY (differs from the API's)",
            )
        return health.status_code == 200, f"{api_url} {status}, bot key accepted"
    finally:
        await client.aclose()


def check() -> int:
    from fidel.bot.config import REQUIRED, BotConfig, problems

    wrong = problems()
    for name in REQUIRED:
        print(f"{'FAIL' if name in wrong else 'ok  '} {name}: {wrong.get(name, 'set')}")
    if wrong:
        return 1
    config = BotConfig.from_env()
    ok, detail = asyncio.run(_check_api(config.api_url, config.api_key))
    print(f"{'ok  ' if ok else 'FAIL'} API: {detail}")
    try:
        from fidel.bot.store import BotStore

        store = BotStore()
        detail = store.ready()
        store.close()
        db_ok = True
    except Exception as exc:
        first_line = (str(exc).splitlines() or [""])[0]
        db_ok, detail = False, f"{type(exc).__name__}: {first_line} (uv run poe db-up)"
    print(f"{'ok  ' if db_ok else 'FAIL'} database: {detail}")
    return 0 if ok and db_ok else 1


def serve(config, request=None) -> int:
    """Build and run the bot until stopped; log (redacted) and return 1 if it fails."""
    from fidel.bot.app import build_application, make_deps, run

    try:
        app = build_application(config, make_deps(config), request=request)
        run(app, config)
    except Exception:
        log.exception("bot_stopped")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fidel Telegram bot")
    parser.add_argument("--check", action="store_true", help="check settings, API and database")
    args = parser.parse_args(argv)
    if args.check:
        return check()

    from fidel.bot.config import BotConfig
    from fidel.bot.logs import setup_logging

    config = BotConfig.from_env()  # SystemExit names any missing setting, never its value
    setup_logging(config.secrets())
    return serve(config)


if __name__ == "__main__":
    sys.exit(main())
