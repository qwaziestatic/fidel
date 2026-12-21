-- Telegram bot: questions asked and 👍/👎 votes on the answers.
--
-- No raw Telegram user id, username or phone number is ever stored. user_hash is
-- HMAC-SHA256(user id, FEEDBACK_SALT) in hex: it lets us count distinct users and keep one
-- vote per user and answer, but it cannot be turned back into an id without the salt.

CREATE TABLE bot_questions (
    id          bigserial   PRIMARY KEY,
    user_hash   text        NOT NULL CHECK (user_hash ~ '^[0-9a-f]{64}$'),
    question    text        NOT NULL,
    -- ok: answered; unavailable: the API sent passages only (LLM quota, timeout or error);
    -- rejected: the API refused the question (too long, empty); error: the API was unreachable
    status      text        NOT NULL CHECK (status IN ('ok', 'unavailable', 'rejected', 'error')),
    kind        text,           -- answer, refusal or refusal+answer (status ok only)
    answer      text,           -- the answer text shown, with its [n] citations
    request_id  text,           -- the API's X-Request-ID, to find the API's log line
    latency_ms  real,           -- time the bot waited for the API
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX bot_questions_created_at ON bot_questions (created_at);

CREATE TABLE feedback (
    id           bigserial   PRIMARY KEY,
    question_id  bigint      NOT NULL REFERENCES bot_questions (id) ON DELETE CASCADE,
    user_hash    text        NOT NULL CHECK (user_hash ~ '^[0-9a-f]{64}$'),
    vote         smallint    NOT NULL CHECK (vote IN (-1, 1)),  -- 1 = 👍, -1 = 👎
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now(),  -- a changed vote replaces the old one
    UNIQUE (question_id, user_hash)
);

CREATE INDEX feedback_created_at ON feedback (created_at);
