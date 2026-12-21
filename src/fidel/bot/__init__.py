"""Fidel's Telegram bot: a separate process that asks the API over HTTP.

    uv run python -m fidel.bot            # long polling (local development)
    uv run python -m fidel.bot --check    # which settings are missing; API and database reachable

It never imports the retrieval code: every answer comes from POST /ask. Questions and votes
go to Postgres (bot_questions, feedback) under a salted hash of the Telegram user id.
"""
