"""The bot's logs: one JSON object per line on stderr, with every secret redacted.

python-telegram-bot puts the bot token in every API URL (https://api.telegram.org/bot<token>/),
so httpx's request lines, network errors and InvalidToken messages all contain it. Two guards:

- httpx, httpcore and telegram log at WARNING, so routine request lines are not written.
- Every formatted line (message, fields and the full traceback) passes through a redactor that
  replaces the token, its URL-encoded form, its secret half, BOT_API_KEY and FEEDBACK_SALT with
  [REDACTED]. Uncaught exceptions, thread errors and warnings are routed through logging too,
  so they are redacted as well.

Question text is never logged (only its length), and nor is the user id or its hash.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from collections.abc import Iterable
from typing import TextIO

from fidel.api.logs import JsonFormatter

REDACTED = "[REDACTED]"
QUIET_LOGGERS = ("httpx", "httpcore", "telegram")

log = logging.getLogger("fidel.bot")


class BotJsonFormatter(JsonFormatter):
    """JsonFormatter plus the full traceback (the bot has no request id to search by)."""

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        if not record.exc_info:
            return line
        out = json.loads(line)
        out["traceback"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False, default=str)


class RedactingFormatter(logging.Formatter):
    """Formats with `inner`, then removes every secret from the finished line."""

    def __init__(self, inner: logging.Formatter, secrets: Iterable[str]) -> None:
        super().__init__()
        self.inner = inner
        forms = set()
        for secret in secrets:
            if secret:
                # As written, as JSON escapes it (the line is JSON) and as repr() shows it.
                forms |= {secret, json.dumps(secret, ensure_ascii=False)[1:-1], repr(secret)[1:-1]}
        # Longest first, so a secret that contains another is removed whole.
        self.secrets = sorted(forms, key=len, reverse=True)

    def redact(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, REDACTED)
        return text

    def format(self, record: logging.LogRecord) -> str:
        return self.redact(self.inner.format(record))


def setup_logging(
    secrets: Iterable[str], level: int = logging.INFO, stream: TextIO | None = None
) -> logging.Handler:
    """Send every log record (any logger) through one redacting JSON handler."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(RedactingFormatter(BotJsonFormatter(), secrets))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in ("fidel", "fidel.bot"):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = True
        logger.setLevel(level)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.captureWarnings(True)

    def uncaught(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log.critical("uncaught_exception", exc_info=(exc_type, exc, tb))

    def thread_uncaught(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not None and args.exc_value is not None:
            log.critical(
                "uncaught_thread_exception",
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )

    sys.excepthook = uncaught
    threading.excepthook = thread_uncaught
    return handler
