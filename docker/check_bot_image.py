"""Self-check of the bot image, run with no network, no database and no settings (CI, Step 9):

    docker run --rm --network none fidel-bot:ci python /app/docker/check_bot_image.py

Checks that the container runs as a non-root user, that torch is absent, that the bot and its
libraries import, and that missing settings are reported by name. Prints one line per check;
exits non-zero on a failure.
"""

from __future__ import annotations

import importlib.util
import os
import sys


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            failures.append(name)

    uid = os.getuid()
    check("non-root user", uid != 0, f"uid {uid}")

    unwanted = ("torch", "sentence_transformers", "fastapi")
    heavy = [m for m in unwanted if importlib.util.find_spec(m)]
    check("no torch", not heavy, f"looked for {', '.join(unwanted)}; found {heavy or 'none'}")

    import telegram

    from fidel.bot import app, store  # noqa: F401  (imports cleanly, no database needed)

    check("bot imports", True, f"fidel.bot.app, python-telegram-bot {telegram.__version__}")

    from fidel.bot.config import REQUIRED, problems

    missing = problems({})
    check("settings checked", set(missing) == set(REQUIRED), f"missing reported: {sorted(missing)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
