"""The bot's Postgres store (src/fidel/bot/store.py) and migrations/002_bot.sql.

The database tests run in a throwaway schema of the local development database and are skipped
when it is not running (`uv run poe db-up`).
"""

import uuid
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from fidel.bot.store import BotStore, Counts, user_hash
from fidel.db.migrate import MIGRATIONS_DIR

SALT = "salt-for-tests-0123456789abcdef"


def test_user_hash_is_keyed_stable_and_hex():
    a = user_hash(111, SALT)
    assert a == user_hash(111, SALT) and len(a) == 64 and int(a, 16) >= 0
    assert a != user_hash(112, SALT) and a != user_hash(111, SALT + "x")
    assert "111" not in a


def test_up_rate():
    assert Counts(up=3, down=1).up_rate == 0.75 and Counts().up_rate is None


@pytest.fixture
def store():
    from fidel.db import connect

    schema = f"test_bot_{uuid.uuid4().hex[:8]}"
    try:
        admin = connect(register_vector=False, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("local database not running (uv run poe db-up)")
    admin.execute(f"CREATE SCHEMA {schema}")
    sql = (MIGRATIONS_DIR / "002_bot.sql").read_text(encoding="utf-8")
    with connect(register_vector=False, autocommit=True, options=f"-c search_path={schema}") as c:
        c.execute(sql)

    def in_schema():
        return connect(register_vector=False, autocommit=True, options=f"-c search_path={schema}")

    s = BotStore(connect=in_schema)
    try:
        yield s
    finally:
        s.close()
        admin.execute(f"DROP SCHEMA {schema} CASCADE")
        admin.close()


def test_questions_votes_and_counts(store):
    me, other = user_hash(1, SALT), user_hash(2, SALT)
    assert store.ready() == "ok"
    q1 = store.add_question(me, "ጥያቄ 1?", "ok", "መልስ [1]", "answer", "rid", 12.5)
    q2 = store.add_question(other, "ጥያቄ 2?", "unavailable")
    assert store.vote(q1, me, 1)
    assert store.vote(q1, me, -1)  # changed, still one vote
    assert not store.vote(q1, other, 1)  # not their question
    assert not store.vote(q2, other, 1)  # nothing to vote on: no answer
    assert not store.vote(10**9, me, 1)
    with pytest.raises(ValueError):
        store.vote(q1, me, 2)
    total = store.counts()
    assert (total.questions, total.unavailable, total.users, total.up, total.down) == (
        2,
        1,
        2,
        0,
        1,
    )
    now = datetime.now(UTC)
    assert store.counts(now - timedelta(hours=1), now + timedelta(hours=1)).questions == 2
    assert store.counts(now - timedelta(days=2), now - timedelta(days=1)).questions == 0


def test_database_refuses_a_raw_id_or_bad_status(store):
    with pytest.raises(psycopg.errors.CheckViolation):
        store.add_question("111", "ጥያቄ?", "ok")
    with pytest.raises(psycopg.errors.CheckViolation):
        store.add_question(user_hash(1, SALT), "ጥያቄ?", "maybe")


def test_store_reconnects_after_a_dropped_connection(store):
    store.add_question(user_hash(1, SALT), "ጥያቄ?", "ok")
    store._conn.close()
    assert store.add_question(user_hash(1, SALT), "ጥያቄ?", "ok") == 2
