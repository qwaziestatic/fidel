"""Questions and votes in Postgres (migrations/002_bot.sql), keyed by a hash of the user.

Raw Telegram user ids are never stored: user_hash() is HMAC-SHA256(user id, FEEDBACK_SALT).
The same user always gets the same hash (so distinct users can be counted and each user has one
vote per answer), and without the salt the hash cannot be turned back into an id.

The store is synchronous (psycopg) and the bot calls it in a worker thread. One connection,
used under a lock, reopened once if it dropped.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg


def user_hash(user_id: int, salt: str) -> str:
    """HMAC-SHA256 of the Telegram user id, keyed with FEEDBACK_SALT, in hex."""
    return hmac.new(
        salt.encode("utf-8"), str(int(user_id)).encode("ascii"), hashlib.sha256
    ).hexdigest()


@dataclass
class Counts:
    """Question and vote counts for one period (or all time)."""

    questions: int = 0
    unavailable: int = 0
    users: int = 0
    up: int = 0
    down: int = 0

    @property
    def up_rate(self) -> float | None:
        votes = self.up + self.down
        return self.up / votes if votes else None


class BotStore:
    def __init__(self, connect: Callable[[], psycopg.Connection] | None = None) -> None:
        if connect is None:
            from fidel.db import connect as db_connect

            def connect() -> psycopg.Connection:
                return db_connect(register_vector=False, autocommit=True)

        self._connect = connect
        self._conn: psycopg.Connection | None = None
        self._lock = threading.Lock()

    def _run(self, work: Callable[[psycopg.Connection], Any]) -> Any:
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._conn is None or self._conn.closed:
                        self._conn = self._connect()
                    return work(self._conn)
                except psycopg.OperationalError:
                    self._close()
                    if attempt == 2:
                        raise
        raise AssertionError("unreachable")

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def close(self) -> None:
        with self._lock:
            self._close()

    def add_question(
        self,
        user_hash: str,
        question: str,
        status: str,
        answer: str | None = None,
        kind: str | None = None,
        request_id: str | None = None,
        latency_ms: float | None = None,
    ) -> int:
        """Record one question and what the bot replied; returns its id (for the vote buttons)."""

        def work(conn: psycopg.Connection) -> int:
            row = conn.execute(
                """
                INSERT INTO bot_questions
                    (user_hash, question, status, kind, answer, request_id, latency_ms)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (user_hash, question, status, kind, answer, request_id, latency_ms),
            ).fetchone()
            return int(row[0])

        return self._run(work)

    def vote(self, question_id: int, user_hash: str, vote: int) -> bool:
        """Store or change this user's vote on one of their own answered questions. False when
        there is no such question for this user (a forged or stale button)."""
        if vote not in (1, -1):
            raise ValueError("vote must be 1 or -1")

        def work(conn: psycopg.Connection) -> bool:
            row = conn.execute(
                """
                INSERT INTO feedback (question_id, user_hash, vote)
                SELECT id, user_hash, %(vote)s FROM bot_questions
                WHERE id = %(qid)s AND user_hash = %(user)s AND status = 'ok'
                ON CONFLICT (question_id, user_hash)
                    DO UPDATE SET vote = EXCLUDED.vote, updated_at = now()
                RETURNING id
                """,
                {"vote": vote, "qid": question_id, "user": user_hash},
            ).fetchone()
            return row is not None

        return self._run(work)

    def counts(self, since: datetime | None = None, until: datetime | None = None) -> Counts:
        """Counts for questions asked, and votes cast, in [since, until); all time if None."""
        where, params = "TRUE", {}
        if since is not None and until is not None:
            where, params = (
                "created_at >= %(since)s AND created_at < %(until)s",
                {
                    "since": since,
                    "until": until,
                },
            )

        def work(conn: psycopg.Connection) -> Counts:
            q = conn.execute(
                f"""
                SELECT count(*), count(*) FILTER (WHERE status = 'unavailable'),
                       count(DISTINCT user_hash)
                FROM bot_questions WHERE {where}
                """,
                params,
            ).fetchone()
            v = conn.execute(
                f"""
                SELECT count(*) FILTER (WHERE vote = 1), count(*) FILTER (WHERE vote = -1)
                FROM feedback WHERE {where}
                """,
                params,
            ).fetchone()
            return Counts(int(q[0]), int(q[1]), int(q[2]), int(v[0]), int(v[1]))

        return self._run(work)

    def ready(self) -> str:
        """'ok' when both tables exist; raises otherwise (for --check)."""

        def work(conn: psycopg.Connection) -> str:
            row = conn.execute(
                "SELECT to_regclass('bot_questions') IS NOT NULL "
                "AND to_regclass('feedback') IS NOT NULL"
            ).fetchone()
            if not row[0]:
                raise LookupError("bot tables missing: run `uv run poe migrate`")
            return "ok"

        return self._run(work)
