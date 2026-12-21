"""The Telegram bot's handlers, driven by mocked Telegram updates through the real
python-telegram-bot Application (fake Bot API server, fake Fidel API, in-memory store)."""

import hashlib
import hmac
from datetime import UTC, datetime

import pytest

from bot_helpers import (
    ADMIN,
    USER,
    MemoryStore,
    config,
    make_bot,
    ok_reply,
    unavailable_reply,
)
from fidel.bot import messages
from fidel.bot.api_client import ApiReply
from fidel.bot.app import format_stats, quota_day_bounds, render
from fidel.bot.config import BotConfig, problems
from fidel.bot.store import Counts, user_hash


def test_start_has_privacy_line_and_english_fallback(tmp_path):
    bot = make_bot(tmp_path)
    bot.text("/start")
    (sent,) = bot.telegram.sent()
    assert messages.PRIVACY in sent["text"] and "Amharic Wikipedia" in sent["text"]
    assert sent["parse_mode"] == "HTML"
    bot.text("/help")
    assert "[1]" in bot.telegram.sent()[-1]["text"]


def test_question_gets_escaped_answer_numbered_sources_and_vote_buttons(tmp_path):
    reply = ok_reply(
        answer="ዓባይ <b>ከጣና</b> ይነሳል & ይፈስሳል [1][3]።",
        citations=[
            {"n": 3, "chunk_id": "3-0", "title": "ጣና <ሐይቅ>", "url": "https://am.wikipedia.org/3"},
            {
                "n": 1,
                "chunk_id": "1-0",
                "title": "ዓባይ",
                "url": "https://am.wikipedia.org/a?b=1&c=2",
            },
        ],
    )
    bot = make_bot(tmp_path, reply)
    bot.text("ዓባይ ወንዝ የት ይነሳል?")

    assert bot.api.questions == ["ዓባይ ወንዝ የት ይነሳል?"]
    assert bot.telegram.sent("sendChatAction")[0]["action"] == "typing"
    (sent,) = bot.telegram.sent()
    text = sent["text"]
    assert "&lt;b&gt;ከጣና&lt;/b&gt;" in text and "&amp; ይፈስሳል" in text and "<b>ከጣና" not in text
    assert text.index("[1] <a") < text.index("[3] <a")  # sources in citation order
    assert '<a href="https://am.wikipedia.org/a?b=1&amp;c=2">ዓባይ</a>' in text
    assert "ጣና &lt;ሐይቅ&gt;" in text
    assert sent["parse_mode"] == "HTML"
    buttons = sent["reply_markup"]["inline_keyboard"][0]
    assert [b["callback_data"] for b in buttons] == ["v:1:1", "v:1:-1"]


def test_raw_user_id_is_never_stored(tmp_path):
    bot = make_bot(tmp_path, ok_reply())
    bot.text("ጥያቄ?")
    (row,) = bot.store.questions
    salt = config().salt
    expected = hmac.new(salt.encode(), str(USER).encode(), hashlib.sha256).hexdigest()
    assert row["user_hash"] == expected == user_hash(USER, salt)
    assert str(USER) not in str(row)
    assert row["status"] == "ok" and row["question"] == "ጥያቄ?"


def test_unavailable_shows_amharic_notice_and_passages_without_buttons(tmp_path):
    bot = make_bot(tmp_path, unavailable_reply())
    bot.text("ጥያቄ?")
    (sent,) = bot.telegram.sent()
    assert sent["text"].startswith("መልሱ አሁን ሊገኝ አልቻለም።")
    assert '[1] <a href="https://am.wikipedia.org/wiki/1">ርዕስ 1</a>' in sent["text"]
    assert "&lt;script&gt;" in sent["text"] and "<script>" not in sent["text"]
    assert "reply_markup" not in sent
    assert bot.store.questions[0]["status"] == "unavailable"


def test_unavailable_without_message_uses_bot_notice():
    shown = render(ApiReply(200, {"status": "unavailable", "passages": []}))
    assert shown.html == messages.UNAVAILABLE and shown.status == "unavailable"


@pytest.mark.parametrize(
    ("reply", "status", "text"),
    [
        (ApiReply(None, error="ConnectError"), "error", messages.API_DOWN),
        (ApiReply(401, {"error": "invalid_bot_key"}), "error", messages.API_DOWN),
        (ApiReply(422, {"message": "ጥያቄው ከ300 ፊደላት መብለጥ የለበትም።"}), "rejected", "300"),
        (ApiReply(503, {"message": "ፍለጋው አሁን አልሠራም።"}), "error", "ፍለጋው"),
        (ApiReply(500, {}), "error", messages.API_DOWN),
    ],
)
def test_api_trouble_gets_an_amharic_message(reply, status, text):
    shown = render(reply)
    assert shown.status == status and text in shown.html


def test_api_down_still_replies_and_stores(tmp_path):
    bot = make_bot(tmp_path, ApiReply(None, error="ConnectError"))
    bot.text("ጥያቄ?")
    assert bot.telegram.sent()[0]["text"] == messages.API_DOWN
    assert bot.store.questions[0]["status"] == "error"


def test_store_failure_still_answers_without_buttons(tmp_path):
    bot = make_bot(tmp_path, ok_reply(), store=MemoryStore(fail=True))
    bot.text("ጥያቄ?")
    (sent,) = bot.telegram.sent()
    assert "ዓባይ" in sent["text"] and "reply_markup" not in sent


def test_per_user_limit_five_a_minute_with_polite_message(tmp_path):
    bot = make_bot(tmp_path)
    for i in range(6):
        bot.clock.t += 5
        bot.text(f"ጥያቄ {i}?")
    assert len(bot.api.questions) == 5
    last = bot.telegram.sent()[-1]["text"]
    assert last.startswith("ይቅርታ፣") and "ከ35 ሰከንድ በኋላ" in last
    bot.text("ሌላ ተጠቃሚ?", user=222)  # other users are not affected
    assert len(bot.api.questions) == 6
    bot.clock.t += 61
    bot.text("ጥያቄ 7?")
    assert len(bot.api.questions) == 7


def test_per_user_limit_sixty_an_hour(tmp_path):
    bot = make_bot(tmp_path)
    for i in range(60):
        bot.clock.t += 13  # under 5 a minute
        bot.text(f"ጥያቄ {i}?")
    assert len(bot.api.questions) == 60
    bot.clock.t += 13
    bot.text("አንድ ተጨማሪ?")
    assert len(bot.api.questions) == 60
    assert "ደቂቃ" in bot.telegram.sent()[-1]["text"]


def test_wait_text():
    assert messages.wait_text(0.2) == "1 ሰከንድ"
    assert messages.wait_text(59) == "59 ሰከንድ"
    assert messages.wait_text(61) == "2 ደቂቃ"


def test_vote_is_stored_and_buttons_show_the_choice(tmp_path):
    bot = make_bot(tmp_path, ok_reply())
    bot.text("ጥያቄ?")
    bot.press("v:1:1")
    assert bot.store.votes == {(1, user_hash(USER, config().salt)): 1}
    assert bot.telegram.sent("answerCallbackQuery")[-1]["text"] == messages.VOTE_THANKS
    markup = bot.telegram.sent("editMessageReplyMarkup")[-1]["reply_markup"]
    assert [b["text"] for b in markup["inline_keyboard"][0]] == ["👍 ✓", "👎"]
    bot.press("v:1:-1")  # changing the vote replaces it
    assert list(bot.store.votes.values()) == [-1]


def test_vote_on_someone_elses_answer_or_forged_data_is_refused(tmp_path):
    bot = make_bot(tmp_path, ok_reply())
    bot.text("ጥያቄ?")
    bot.press("v:1:1", user=222)
    assert bot.store.votes == {}
    assert bot.telegram.sent("answerCallbackQuery")[-1]["text"] == messages.VOTE_FAILED
    bot.press("v:1:5")
    bot.press("v:999999999999999999999:1")
    assert bot.store.votes == {} and "text" not in bot.telegram.sent("answerCallbackQuery")[-1]


def test_stats_only_for_admin(tmp_path):
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    bot = make_bot(tmp_path, ok_reply(), unavailable_reply(), now=lambda: now)
    bot.deps.ledger.add("model-a", 7)
    bot.text("ጥያቄ 1?")
    bot.text("ጥያቄ 2?", user=222)
    bot.press("v:1:1")
    before = len(bot.telegram.sent())
    bot.text("/stats", user=USER)
    assert len(bot.telegram.sent()) == before  # not the admin: no reply at all
    bot.text("/stats", user=ADMIN)
    text = bot.telegram.sent()[-1]["text"]
    assert "model-a: 7 used, 493 left of 500" in text
    assert "2 questions (1 unavailable) from 2 users · 👍 1 · 👎 0 · 100% 👍" in text
    assert "quota day 2026-12-20" in text


def test_format_stats_marks_the_answer_model_and_reset_time():
    from datetime import timedelta

    text = format_stats(
        "2026-12-20", {"judge": 3}, 500, "writer", timedelta(hours=5, minutes=7), Counts(), Counts()
    )
    assert text.index("writer (answers): 0 used, 500 left") < text.index("judge: 3 used")
    assert "Resets in 5 h 7 min." in text and "0 questions from 0 users" in text


def test_quota_day_bounds_follow_pacific_midnight():
    start, end = quota_day_bounds(datetime(2026, 12, 20, 7, 30, tzinfo=UTC))  # 23:30 PST Dec 19
    assert start.astimezone(UTC) == datetime(2026, 12, 19, 8, 0, tzinfo=UTC)
    assert (end - start).total_seconds() == 86400


def test_group_messages_are_ignored_and_non_text_gets_a_hint(tmp_path):
    bot = make_bot(tmp_path)
    bot.text("ጥያቄ?", chat_type="group")
    assert bot.api.questions == [] and bot.telegram.sent() == []
    bot.sticker()
    assert bot.telegram.sent()[-1]["text"] == messages.NOT_TEXT


def test_long_answer_is_split_and_buttons_go_on_the_last_part(tmp_path):
    bot = make_bot(tmp_path, ok_reply(answer=("ረጅም መልስ ነው & ቀጣይ። " * 600).strip() + " [1]"))
    bot.text("ጥያቄ?")
    parts = bot.telegram.sent()
    assert len(parts) >= 3
    assert all(len(p["text"].encode("utf-16-le")) // 2 <= 4096 for p in parts)
    assert ["reply_markup" in p for p in parts] == [False] * (len(parts) - 1) + [True]
    assert parts[-1]["text"].endswith("</a>")


def test_settings_problems_name_the_setting_never_the_value():
    assert set(problems({})) == {
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ADMIN_ID",
        "BOT_API_KEY",
        "FEEDBACK_SALT",
    }
    env = {
        "TELEGRAM_BOT_TOKEN": "not-a-token-value",
        "TELEGRAM_ADMIN_ID": "your-telegram-user-id",
        "BOT_API_KEY": "abc123",
        "FEEDBACK_SALT": "a" * 32,
    }
    wrong = problems(env)
    assert set(wrong) == {"TELEGRAM_BOT_TOKEN", "TELEGRAM_ADMIN_ID", "BOT_API_KEY"}
    assert all(v not in " ".join(wrong.values()) for v in ("not-a-token-value", "abc123"))


def test_config_from_env_and_repr_hides_secrets(monkeypatch):
    cfg = config()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", cfg.token)
    monkeypatch.setenv("TELEGRAM_ADMIN_ID", "999")
    monkeypatch.setenv("BOT_API_KEY", cfg.api_key)
    monkeypatch.setenv("FEEDBACK_SALT", cfg.salt)
    monkeypatch.delenv("TELEGRAM_WEBHOOK_URL", raising=False)
    loaded = BotConfig.from_env()
    assert loaded.admin_id == 999 and loaded.token == cfg.token and loaded.webhook_url is None
    for secret in (cfg.token, cfg.api_key, cfg.salt, cfg.token.split(":")[1]):
        assert secret not in repr(loaded)
    monkeypatch.setenv("FEEDBACK_SALT", "")
    with pytest.raises(SystemExit, match="FEEDBACK_SALT") as err:
        BotConfig.from_env()
    assert cfg.token not in str(err.value) and cfg.api_key not in str(err.value)


def test_updates_are_handled_concurrently(tmp_path):
    from fidel.bot.app import CONCURRENT_UPDATES

    bot = make_bot(tmp_path)
    assert bot.app.update_processor.max_concurrent_updates == CONCURRENT_UPDATES > 1
