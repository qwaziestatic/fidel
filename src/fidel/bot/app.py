"""The Telegram bot: handlers, the per-user limit, vote buttons and /stats.

- /start, /help: Amharic, one English line; /start carries the privacy line.
- Any text in a private chat is a question: typing indicator while the API works, then the
  answer with numbered source links (Telegram HTML, everything escaped, split at 4096).
- 👍/👎 under each answer; one vote per user and answer, a second press changes it.
- /stats: only TELEGRAM_ADMIN_ID. Today's LLM requests used and left (from the usage ledger the
  API writes, data/llm_cache/usage.json), and question and vote counts.
- Each Telegram user may ask BOT_RATE_PER_MINUTE (5) questions a minute and BOT_RATE_PER_HOUR
  (60) an hour; past that the bot answers with a polite Amharic notice and does not call the API.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Update
from telegram.constants import ChatAction
from telegram.error import NetworkError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from fidel import settings
from fidel.api.limits import RateLimiter
from fidel.bot import messages
from fidel.bot.api_client import ApiClient, ApiReply
from fidel.bot.config import BotConfig
from fidel.bot.formatting import esc, format_answer, format_unavailable, split_html
from fidel.bot.store import BotStore, Counts, user_hash
from fidel.llm.client import CACHE_DIR, QUOTA_TZ, USAGE_FILE, UsageLedger

log = logging.getLogger("fidel.bot")

NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
VOTE_DATA = re.compile(r"^v:(\d{1,18}):(1|-1)$")
TYPING_EVERY_S = 4.0  # Telegram shows "typing…" for about 5 seconds per action
CONCURRENT_UPDATES = 16


class AskApi(Protocol):
    async def ask(self, question: str) -> ApiReply: ...


@dataclass
class Deps:
    """What the handlers use; tests pass fakes."""

    config: BotConfig
    api: AskApi
    store: Any  # BotStore, or a fake with the same methods
    ledger: UsageLedger
    limiter: RateLimiter
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))

    def hash_user(self, user_id: int) -> str:
        return user_hash(user_id, self.config.salt)


def make_deps(config: BotConfig) -> Deps:
    return Deps(
        config=config,
        api=ApiClient(config.api_url, config.api_key, config.api_timeout_s),
        store=BotStore(),
        ledger=UsageLedger(CACHE_DIR / USAGE_FILE),
        limiter=RateLimiter([(config.per_minute, 60.0), (config.per_hour, 3600.0)]),
    )


def _deps(context: ContextTypes.DEFAULT_TYPE) -> Deps:
    return context.application.bot_data["deps"]


async def _send_html(message, text: str, reply_markup=None) -> None:
    """Reply with Telegram HTML, split at 4096; the buttons go under the last part."""
    parts = split_html(text)
    for i, part in enumerate(parts):
        await message.reply_html(
            part,
            link_preview_options=NO_PREVIEW,
            reply_markup=reply_markup if i == len(parts) - 1 else None,
        )


def vote_keyboard(question_id: int, chosen: int | None = None) -> InlineKeyboardMarkup:
    def label(vote: int, emoji: str) -> str:
        return f"{emoji} ✓" if chosen == vote else emoji

    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(label(1, "👍"), callback_data=f"v:{question_id}:1"),
                InlineKeyboardButton(label(-1, "👎"), callback_data=f"v:{question_id}:-1"),
            ]
        ]
    )


@dataclass
class Rendered:
    html: str
    status: str  # ok, unavailable, rejected, error (bot_questions.status)
    answer: str | None = None
    kind: str | None = None


def render(reply: ApiReply) -> Rendered:
    """Turn the API's reply into the message to send and the row to store."""
    body = reply.body
    if reply.status_code == 200 and body.get("status") == "ok":
        return Rendered(format_answer(body), "ok", body.get("answer"), body.get("kind"))
    if reply.status_code == 200 and body.get("status") == "unavailable":
        return Rendered(format_unavailable(body), "unavailable")
    if reply.status_code is None:
        log.warning("api_unreachable", extra={"fields": {"error": reply.error}})
        return Rendered(esc(messages.API_DOWN), "error")
    if reply.status_code == 401:
        # BOT_API_KEY differs between the bot and the API: the user sees "service down".
        log.error("api_rejected_bot_key", extra={"fields": {"request_id": reply.request_id}})
        return Rendered(esc(messages.API_DOWN), "error")
    if reply.status_code in (422, 429) and body.get("message"):
        return Rendered(esc(body["message"]), "rejected")
    log.warning(
        "api_error",
        extra={"fields": {"status": reply.status_code, "request_id": reply.request_id}},
    )
    return Rendered(esc(body.get("message") or messages.API_DOWN), "error")


# ---------------------------------------------------------------------- handlers


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send_html(update.effective_message, esc(messages.START))


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send_html(update.effective_message, esc(messages.HELP))


async def _typing(chat) -> None:
    with contextlib.suppress(Exception):  # the indicator is a nicety, never a failure
        await chat.send_action(ChatAction.TYPING)


async def _keep_typing(chat) -> None:
    while True:
        await asyncio.sleep(TYPING_EVERY_S)
        await _typing(chat)


async def question(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    deps = _deps(context)
    message, user = update.effective_message, update.effective_user
    if message is None or user is None or not message.text:
        return
    who = deps.hash_user(user.id)
    wait = deps.limiter.hit(who)
    if wait > 0:
        text = messages.RATE_LIMITED.format(wait=messages.wait_text(wait))
        await _send_html(message, esc(text))
        log.info("rate_limited", extra={"fields": {"wait_s": round(wait, 1)}})
        return

    await _typing(update.effective_chat)
    typing = asyncio.create_task(_keep_typing(update.effective_chat))
    try:
        reply = await deps.api.ask(message.text)
    finally:
        typing.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await typing
    shown = render(reply)

    question_id = None
    try:
        question_id = await asyncio.to_thread(
            deps.store.add_question,
            who,
            message.text,
            shown.status,
            shown.answer,
            shown.kind,
            reply.request_id,
            reply.latency_ms,
        )
    except Exception as exc:  # the user still gets the answer, just without vote buttons
        log.warning("store_failed", extra={"fields": {"error": type(exc).__name__}})
    buttons = vote_keyboard(question_id) if shown.status == "ok" and question_id else None
    await _send_html(message, shown.html, reply_markup=buttons)
    log.info(
        "question",
        extra={
            "fields": {
                "status": shown.status,
                "kind": shown.kind,
                "request_id": reply.request_id,
                "api_ms": reply.latency_ms,
                "question_chars": len(message.text),
                "stored": question_id is not None,
            }
        },
    )


async def not_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _send_html(update.effective_message, esc(messages.NOT_TEXT))


async def vote(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    deps = _deps(context)
    query = update.callback_query
    match = VOTE_DATA.match(query.data or "")
    if match is None or update.effective_user is None:
        await query.answer()
        return
    question_id, value = int(match.group(1)), int(match.group(2))
    try:
        ok = await asyncio.to_thread(
            deps.store.vote, question_id, deps.hash_user(update.effective_user.id), value
        )
    except Exception as exc:
        log.warning("vote_failed", extra={"fields": {"error": type(exc).__name__}})
        ok = False
    await query.answer(messages.VOTE_THANKS if ok else messages.VOTE_FAILED)
    if ok:
        with contextlib.suppress(Exception):  # "message is not modified" on a repeated press
            await query.edit_message_reply_markup(vote_keyboard(question_id, chosen=value))
    log.info("vote", extra={"fields": {"vote": value, "stored": ok}})


def quota_day_bounds(now: datetime) -> tuple[datetime, datetime]:
    """The current quota day (midnight to midnight Pacific time, as the LLM ledger counts)."""
    local = now.astimezone(QUOTA_TZ)
    start = datetime.combine(local.date(), datetime.min.time(), tzinfo=QUOTA_TZ)
    return start, start + timedelta(days=1)


def format_stats(
    day: str,
    used: dict[str, int],
    limit: int,
    answer_model: str | None,
    resets_in: timedelta,
    today: Counts,
    total: Counts,
) -> str:
    models = dict(used)
    if answer_model:
        models.setdefault(answer_model, 0)
    lines = [f"<b>Fidel stats</b> · quota day {esc(day)} (Pacific time)", "", "<b>LLM requests</b>"]
    if not models:
        lines.append("none sent today")
    for model in sorted(models, key=lambda m: (m != answer_model, m)):
        n = models[model]
        tag = " (answers)" if model == answer_model else ""
        lines.append(f"{esc(model)}{tag}: {n} used, {max(0, limit - n)} left of {limit}")
    hours, rest = divmod(int(resets_in.total_seconds()), 3600)
    lines.append(f"Resets in {hours} h {rest // 60} min.")

    def counts(name: str, c: Counts) -> str:
        rate = f" · {c.up_rate:.0%} 👍" if c.up_rate is not None else ""
        extra = f" ({c.unavailable} unavailable)" if c.unavailable else ""
        return (
            f"<b>{name}</b>: {c.questions} questions{extra} from {c.users} users"
            f" · 👍 {c.up} · 👎 {c.down}{rate}"
        )

    lines += ["", counts("Today", today), counts("All time", total)]
    return "\n".join(lines)


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    deps = _deps(context)
    user = update.effective_user
    if user is None or user.id != deps.config.admin_id:
        return  # not the admin: say nothing, as if the command did not exist
    now = deps.now()
    start_at, end_at = quota_day_bounds(now)
    try:
        today = await asyncio.to_thread(deps.store.counts, start_at, end_at)
        total = await asyncio.to_thread(deps.store.counts)
    except Exception as exc:
        log.warning("stats_failed", extra={"fields": {"error": type(exc).__name__}})
        await _send_html(update.effective_message, "Database unavailable: no counts.")
        return
    try:
        answer_model = settings.llm_model()
    except SystemExit:
        answer_model = None
    text = format_stats(
        deps.ledger.today(),
        deps.ledger.today_counts(),
        settings.llm_requests_per_day(),
        answer_model,
        end_at - now,
        today,
        total,
    )
    await _send_html(update.effective_message, text)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log a handler's exception (redacted by the log formatter) and keep running.

    Polling network errors (no update: Telegram unreachable, DNS down) get one warning line
    without a traceback; python-telegram-bot retries by itself. In the phone test a dropped
    connection wrote 45 tracebacks an hour at ERROR, which would bury real failures.
    """
    if update is None and isinstance(context.error, NetworkError):
        log.warning("telegram_unreachable", extra={"fields": {"error": str(context.error)}})
        return
    log.error("handler_failed", exc_info=context.error)


# ---------------------------------------------------------------------- application


def build_application(config: BotConfig, deps: Deps, request=None) -> Application:
    """The bot application. `request` replaces python-telegram-bot's HTTP layer (tests)."""

    async def close_deps(app: Application) -> None:
        if hasattr(deps.api, "aclose"):
            await deps.api.aclose()
        if hasattr(deps.store, "close"):
            await asyncio.to_thread(deps.store.close)

    # Concurrent updates: one user's slow answer (up to LLM_TIMEOUT_S) must not hold up the
    # others. The limiter and the store are thread-safe; the API serializes its own searches.
    builder = (
        ApplicationBuilder()
        .token(config.token)
        .concurrent_updates(CONCURRENT_UPDATES)
        .post_shutdown(close_deps)
    )
    if request is not None:
        builder = builder.request(request).get_updates_request(request)
    app = builder.build()
    app.bot_data["deps"] = deps
    private = filters.ChatType.PRIVATE
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CallbackQueryHandler(vote, pattern=r"^v:"))
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, question))
    app.add_handler(MessageHandler(private & filters.COMMAND, help_command))
    app.add_handler(MessageHandler(private & ~filters.TEXT, not_text))
    app.add_error_handler(on_error)
    return app


def webhook_secret(config: BotConfig) -> str:
    """The webhook's secret_token, derived from the bot token: Telegram sends it with every
    update and python-telegram-bot rejects requests without it."""
    return hmac.new(config.token.encode(), b"fidel-webhook", hashlib.sha256).hexdigest()


def run(app: Application, config: BotConfig) -> None:
    """Long polling, or a webhook server when TELEGRAM_WEBHOOK_URL is set (production)."""
    updates = ["message", "callback_query"]
    # run_polling/run_webhook close the event loop when they return: start on a fresh one.
    asyncio.set_event_loop(asyncio.new_event_loop())
    if config.webhook_url:
        log.info("starting", extra={"fields": {"mode": "webhook", "port": config.webhook_port}})
        app.run_webhook(
            listen="0.0.0.0",
            port=config.webhook_port,
            url_path="telegram",
            webhook_url=config.webhook_url,
            secret_token=webhook_secret(config),
            allowed_updates=updates,
        )
    else:
        log.info("starting", extra={"fields": {"mode": "polling"}})
        app.run_polling(allowed_updates=updates)
