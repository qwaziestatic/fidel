"""The bot token never appears in any log output, including error tracebacks.

python-telegram-bot puts the token in every Bot API URL, in its DEBUG lines, in httpx's request
lines and in the InvalidToken message, so these tests make all of those happen for real (fake
Telegram server behind the real HTTP layer) and search everything written for the token.
"""

import io
import json
import logging
import sys
import threading
from urllib.parse import quote

import pytest

from bot_helpers import SECRET_HALF, TOKEN, FakeTelegram, config, make_bot, telegram_request
from fidel.bot.__main__ import serve
from fidel.bot.logs import QUIET_LOGGERS, REDACTED, RedactingFormatter, setup_logging

NOISY = ("httpx", "httpcore", "telegram", "telegram.ext", "telegram.Bot", "asyncio", "fidel")


@pytest.fixture
def log_stream():
    """setup_logging into a buffer; restore every logger and hook afterwards."""
    root = logging.getLogger()
    saved = (root.handlers[:], root.level, sys.excepthook, threading.excepthook)
    levels = {name: logging.getLogger(name).level for name in NOISY}
    stream = io.StringIO()
    setup_logging(config().secrets(), stream=stream)
    yield stream
    root.handlers, root.level, sys.excepthook, threading.excepthook = saved
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)
    logging.captureWarnings(False)


def everything_at_debug():
    logging.getLogger().setLevel(logging.DEBUG)
    for name in NOISY:
        logging.getLogger(name).setLevel(logging.DEBUG)


def assert_no_secret(text: str) -> None:
    cfg = config()
    for secret in (TOKEN, SECRET_HALF, quote(TOKEN, safe=""), cfg.api_key, cfg.salt):
        assert secret not in text


def test_library_loggers_are_quiet(log_stream):
    for name in QUIET_LOGGERS:
        assert logging.getLogger(name).getEffectiveLevel() == logging.WARNING
    assert logging.getLogger("telegram.ext.Application").getEffectiveLevel() == logging.WARNING


def test_redactor_removes_every_form_of_the_token():
    formatter = RedactingFormatter(logging.Formatter("%(message)s"), config().secrets())
    for text in (TOKEN, quote(TOKEN, safe=""), f"bot{SECRET_HALF}/getMe", json.dumps(TOKEN)):
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, text, None, None)
        out = formatter.format(record)
        assert_no_secret(out)
        assert REDACTED in out


def test_rejected_token_at_startup_is_logged_without_the_token(log_stream, capfd):
    everything_at_debug()  # worst case: every library line is written
    code = serve(config(), request=telegram_request(FakeTelegram(get_me_status=401)))
    out = log_stream.getvalue()
    lines = [json.loads(x) for x in out.splitlines()]
    stopped = next(x for x in lines if x["event"] == "bot_stopped")
    assert code == 1
    assert "InvalidToken" in stopped["traceback"] and REDACTED in stopped["traceback"]
    assert any(x["logger"] == "httpx" for x in lines)  # the request line was written, redacted
    assert REDACTED in out
    assert_no_secret(out)
    captured = capfd.readouterr()
    assert_no_secret(captured.out + captured.err)


def test_network_error_traceback_is_redacted(log_stream, capfd):
    import httpx

    everything_at_debug()
    error = httpx.ConnectError(f"cannot reach https://api.telegram.org/bot{TOKEN}/getMe")
    code = serve(config(), request=telegram_request(FakeTelegram(raise_error=error)))
    out = log_stream.getvalue()
    stopped = next(json.loads(x) for x in out.splitlines() if '"bot_stopped"' in x)
    assert code == 1 and "httpx.ConnectError" in stopped["traceback"]
    assert f"bot{REDACTED}/getMe" in stopped["traceback"]
    assert_no_secret(out)
    captured = capfd.readouterr()
    assert_no_secret(captured.out + captured.err)


def test_handler_error_traceback_is_redacted(log_stream, tmp_path):
    bot = make_bot(tmp_path, RuntimeError(f"POST https://api.telegram.org/bot{TOKEN}/x failed"))
    everything_at_debug()
    bot.text("ጥያቄ?")
    out = log_stream.getvalue()
    failed = next(json.loads(x) for x in out.splitlines() if '"handler_failed"' in x)
    assert "Traceback" in failed["traceback"] and "RuntimeError" in failed["traceback"]
    assert REDACTED in failed["traceback"]
    assert_no_secret(out)


def test_uncaught_exception_is_logged_redacted(log_stream):
    try:
        raise ValueError(f"token {TOKEN} leaked")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    out = log_stream.getvalue()
    assert "uncaught_exception" in out and REDACTED in out
    assert_no_secret(out)


def test_question_text_is_not_logged(log_stream, tmp_path):
    bot = make_bot(tmp_path)
    bot.text("ሚስጥራዊ ጥያቄ?")
    out = log_stream.getvalue()
    assert '"question"' in out and "ሚስጥራዊ" not in out


def test_polling_network_errors_are_one_warning_line(log_stream):
    import asyncio
    from types import SimpleNamespace

    from telegram.error import NetworkError

    from fidel.bot.app import on_error

    error = NetworkError(f"httpx.ConnectError: getaddrinfo failed for bot{TOKEN}")
    asyncio.run(on_error(None, SimpleNamespace(error=error)))
    (line,) = [json.loads(x) for x in log_stream.getvalue().splitlines()]
    assert line["level"] == "warning" and line["event"] == "telegram_unreachable"
    assert "traceback" not in line and "getaddrinfo" in line["error"]
    assert_no_secret(log_stream.getvalue())
