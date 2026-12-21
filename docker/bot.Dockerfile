# Fidel Telegram bot image: no torch, no model. The bot only calls the API over HTTP and writes
# questions and votes to Postgres, so it installs just the "bot" dependency group from uv.lock.
#
#   docker compose build bot      (or: docker build -f docker/bot.Dockerfile -t fidel-bot .)

# Same pinned base and uv as the API image (Dockerfile).
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# ---------------------------------------------------------------- 1. dependencies
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.14@sha256:c27ad011934a5ce853963fef628d402706dac38f6621bf9ccdae416e8fb225e8 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
ENV UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=10 UV_CONCURRENT_DOWNLOADS=2
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# --only-group bot: the group's packages at their locked versions, without the project's own
# dependencies (torch, sentence-transformers ...) and without installing the project.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --only-group bot --no-install-project
# Fail the build if torch slipped in.
RUN /app/.venv/bin/python -c "import importlib.util, sys; \
sys.exit(1 if importlib.util.find_spec('torch') else 0)"

# ---------------------------------------------------------------- 2. runtime
FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.title="fidel-bot"
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# The source runs from /app/src (PYTHONPATH): the project is not pip-installed, because that
# would pull its full dependency list. data/ resolves to /app/data, as in the API image.
COPY src /app/src
COPY docker/check_bot_image.py /app/docker/check_bot_image.py
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1
# The usage ledger (data/llm_cache/usage.json) is mounted read-only for /stats.
RUN mkdir -p /app/data/llm_cache && chown -R app:app /app/data
USER app
CMD ["python", "-m", "fidel.bot"]
