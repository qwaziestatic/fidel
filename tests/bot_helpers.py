"""Fakes for the bot tests: a fake Telegram Bot API server (behind python-telegram-bot's real
HTTP layer), a fake Fidel API and an in-memory store."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from urllib.parse import parse_qsl

import httpx
from telegram import Update
from telegram.request import HTTPXRequest

from fidel.api.limits import RateLimiter
from fidel.bot.api_client import ApiReply
from fidel.bot.app import Deps, build_application
from fidel.bot.config import BotConfig
from fidel.bot.store import Counts
from fidel.llm.client import UsageLedger

TOKEN = "123456789:AAFakeTokenForTestsOnly_abcdefghijklmnop"
SECRET_HALF = TOKEN.split(":", 1)[1]
ADMIN = 999
USER = 111


def config(**kwargs) -> BotConfig:
    values = {
        "token": TOKEN,
        "admin_id": ADMIN,
        "api_key": "bot-key-for-tests-0123456789",
        "salt": "salt-for-tests-0123456789abcdef",
    }
    values.update(kwargs)
    return BotConfig(**values)


class FakeTelegram:
    """Answers Bot API calls the way Telegram does and records them as (method, params)."""

    def __init__(self, get_me_status: int = 200, raise_error: Exception | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.get_me_status = get_me_status
        self.raise_error = raise_error
        self._message_id = 1000

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.raise_error is not None:
            raise self.raise_error
        method = request.url.path.rsplit("/", 1)[-1]
        params = dict(parse_qsl(request.content.decode("utf-8")))
        if "reply_markup" in params:
            params["reply_markup"] = json.loads(params["reply_markup"])
        self.calls.append((method, params))
        if method == "getMe":
            if self.get_me_status != 200:
                return httpx.Response(
                    self.get_me_status,
                    json={"ok": False, "error_code": 401, "description": "Unauthorized"},
                )
            result = {"id": 42, "is_bot": True, "first_name": "Fidel", "username": "fidel_bot"}
        elif method in ("sendMessage", "editMessageReplyMarkup"):
            self._message_id += 1
            result = {
                "message_id": self._message_id,
                "date": 1766200000,
                "chat": {"id": int(params.get("chat_id", USER)), "type": "private"},
                "text": params.get("text", ""),
            }
        else:  # sendChatAction, answerCallbackQuery, deleteWebhook ...
            result = True
        return httpx.Response(200, json={"ok": True, "result": result})

    def sent(self, method: str = "sendMessage") -> list[dict]:
        return [p for m, p in self.calls if m == method]


def telegram_request(fake: FakeTelegram) -> HTTPXRequest:
    return HTTPXRequest(httpx_kwargs={"transport": httpx.MockTransport(fake)})


class FakeApi:
    def __init__(self, *replies: ApiReply | Exception):
        self.replies = list(replies)
        self.questions: list[str] = []

    async def ask(self, question: str) -> ApiReply:
        self.questions.append(question)
        reply = self.replies.pop(0) if self.replies else ok_reply()
        if isinstance(reply, Exception):
            raise reply
        return reply


@dataclass
class MemoryStore:
    questions: list[dict] = field(default_factory=list)
    votes: dict[tuple[int, str], int] = field(default_factory=dict)
    fail: bool = False

    def add_question(self, user_hash, question, status, answer, kind, request_id, latency_ms):
        if self.fail:
            raise ConnectionError("database down")
        self.questions.append(
            {"user_hash": user_hash, "question": question, "status": status, "answer": answer}
        )
        return len(self.questions)

    def vote(self, question_id, user_hash, vote):
        if not 1 <= question_id <= len(self.questions):
            return False
        row = self.questions[question_id - 1]
        if row["user_hash"] != user_hash or row["status"] != "ok":
            return False
        self.votes[(question_id, user_hash)] = vote
        return True

    def counts(self, since=None, until=None):
        ups = sum(1 for v in self.votes.values() if v == 1)
        return Counts(
            questions=len(self.questions),
            unavailable=sum(q["status"] == "unavailable" for q in self.questions),
            users=len({q["user_hash"] for q in self.questions}),
            up=ups,
            down=len(self.votes) - ups,
        )

    def close(self):
        pass


def ok_reply(answer="ዓባይ ከጣና ሐይቅ ይነሳል [1]።", citations=None, **body) -> ApiReply:
    citations = (
        citations
        if citations is not None
        else [{"n": 1, "chunk_id": "1-0", "title": "ዓባይ", "url": "https://am.wikipedia.org/wiki/x"}]
    )
    return ApiReply(
        200,
        {
            "request_id": "rid1",
            "status": "ok",
            "kind": "answer",
            "answer": answer,
            "citations": citations,
            "passages": [],
            **body,
        },
        latency_ms=12.0,
    )


def unavailable_reply() -> ApiReply:
    passages = [
        {
            "n": i,
            "chunk_id": f"{i}-0",
            "title": f"ርዕስ {i}",
            "url": f"https://am.wikipedia.org/wiki/{i}",
            "text": f"ርዕስ {i} ይህ የምንባብ ጽሑፍ ነው <script>",
        }
        for i in (1, 2)
    ]
    return ApiReply(
        200,
        {
            "request_id": "rid2",
            "status": "unavailable",
            "message": "መልሱ አሁን ሊገኝ አልቻለም።",
            "passages": passages,
        },
    )


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@dataclass
class Bot:
    """A built bot application over the fakes."""

    app: object
    telegram: FakeTelegram
    api: FakeApi
    store: MemoryStore
    deps: Deps
    clock: Clock
    _next_update: int = 1

    def send(self, update: dict) -> None:
        async def go():
            await self.app.process_update(Update.de_json(update, self.app.bot))

        asyncio.run(self._with_app(go))

    async def _with_app(self, work):
        await self.app.initialize()
        try:
            await work()
        finally:
            await self.app.shutdown()

    def _id(self) -> int:
        self._next_update += 1
        return self._next_update

    def text(self, text: str, user: int = USER, chat_type: str = "private") -> None:
        n = self._id()
        message = {
            "message_id": n,
            "date": 1766200000,
            "chat": {"id": user, "type": chat_type},
            "from": {"id": user, "is_bot": False, "first_name": "Test"},
            "text": text,
        }
        if text.startswith("/"):
            message["entities"] = [
                {"type": "bot_command", "offset": 0, "length": len(text.split()[0])}
            ]
        self.send({"update_id": n, "message": message})

    def sticker(self, user: int = USER) -> None:
        n = self._id()
        message = {
            "message_id": n,
            "date": 1766200000,
            "chat": {"id": user, "type": "private"},
            "from": {"id": user, "is_bot": False, "first_name": "Test"},
            "sticker": {
                "file_id": "f",
                "file_unique_id": "u",
                "type": "regular",
                "width": 1,
                "height": 1,
                "is_animated": False,
                "is_video": False,
            },
        }
        self.send({"update_id": n, "message": message})

    def press(self, data: str, user: int = USER) -> None:
        n = self._id()
        query = {
            "id": f"cb{n}",
            "from": {"id": user, "is_bot": False, "first_name": "Test"},
            "chat_instance": "ci",
            "data": data,
            "message": {
                "message_id": 5,
                "date": 1766200000,
                "chat": {"id": user, "type": "private"},
                "text": "answer",
            },
        }
        self.send({"update_id": n, "callback_query": query})


def make_bot(tmp_path, *replies, store=None, cfg=None, now=None) -> Bot:
    from datetime import UTC, datetime

    fake = FakeTelegram()
    api = FakeApi(*replies)
    store = store or MemoryStore()
    cfg = cfg or config()
    clock = Clock()
    deps = Deps(
        config=cfg,
        api=api,
        store=store,
        ledger=UsageLedger(tmp_path / "usage.json", now=now),
        limiter=RateLimiter([(cfg.per_minute, 60.0), (cfg.per_hour, 3600.0)], clock=clock),
        now=now or (lambda: datetime(2026, 12, 20, 12, 0, tzinfo=UTC)),
    )
    app = build_application(cfg, deps, request=telegram_request(fake))
    return Bot(app, fake, api, store, deps, clock)
