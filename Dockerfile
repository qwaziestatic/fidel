# Fidel API image: CPU-only PyTorch, model weights baked in at a pinned revision, non-root.
#
#   docker compose build api      (or: docker build -t fidel-api .)
#
# In the image: migrations/ (applied with `python -m fidel.db.migrate`).
# Not in the image: data/ (git-ignored). docker-compose.yml mounts the BM25 index read-only
# and the LLM cache read-write; the database runs in its own container.

# Base images pinned by digest: reproducible, and a cached image needs no registry lookup.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
# The embedding model, pinned. The revision must match the database's embedding_models row,
# which the API loads; EMBED_SHA256 is the Hub's LFS hash of model.safetensors at that revision.
ARG EMBED_MODEL=rasyosef/roberta-amharic-text-embedding-base
ARG EMBED_REVISION=80a9e25ae00ddf7226e669569935e280f064fc17
ARG EMBED_SHA256=34f5118a4c46bd808feec4f6bda82697aeff2de34d5edad8cf91ee1d99f1b16f

# ---------------------------------------------------------------- 1. dependencies
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.14@sha256:c27ad011934a5ce853963fef628d402706dac38f6621bf9ccdae416e8fb225e8 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Patient downloads: slow links time out with uv's defaults (30 s, many parallel downloads).
ENV UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=10 UV_CONCURRENT_DOWNLOADS=2
WORKDIR /app
# Dependencies first (cached layer). uv.lock resolves torch from the PyTorch CPU index
# ([tool.uv.sources] in pyproject.toml), so no CUDA wheels are installed.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev
# Fail the build if a CUDA build of torch slipped in.
RUN /app/.venv/bin/python -c "import torch, sys; v = torch.__version__; print('torch', v); \
sys.exit(0 if v.endswith('+cpu') and torch.version.cuda is None else 1)"

# ---------------------------------------------------------------- 2. model weights
FROM build AS model
# The weights come from the optional build context "hf_model" (a local Hugging Face cache of
# the model, see docker/fetch_model.py) or else from the Hub; the sha256 is checked either way.
# With HF_HUB_OFFLINE=1 at run time a revision mismatch fails at startup instead of
# downloading something else.
ARG EMBED_MODEL
ARG EMBED_REVISION
ARG EMBED_SHA256
ENV HF_HOME=/models HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 \
    EMBED_MODEL=${EMBED_MODEL} EMBED_REVISION=${EMBED_REVISION} EMBED_SHA256=${EMBED_SHA256}
COPY docker/fetch_model.py /tmp/fetch_model.py
RUN --mount=type=bind,from=hf_model,target=/hf_model \
    /app/.venv/bin/python /tmp/fetch_model.py

# ---------------------------------------------------------------- 3. runtime
FROM ${PYTHON_IMAGE} AS runtime
ARG EMBED_MODEL
ARG EMBED_REVISION
LABEL org.opencontainers.image.title="fidel-api" \
      fidel.embed_model="${EMBED_MODEL}" \
      fidel.embed_revision="${EMBED_REVISION}"
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/src /app/src
COPY --from=model --chown=app:app /models /models
COPY docker/check_image.py /app/docker/check_image.py
# The SQL migrations of this version, so an update applies exactly the schema its code expects:
#   docker compose -f docker-compose.prod.yml run --rm migrate   (python -m fidel.db.migrate)
COPY migrations /app/migrations
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    EMBED_MODEL=${EMBED_MODEL} \
    EMBED_REVISION=${EMBED_REVISION}
RUN mkdir -p /app/data/index /app/data/llm_cache && chown -R app:app /app/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import sys, urllib.request; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8).status == 200 else 1)"
CMD ["python", "-m", "fidel.api", "--host", "0.0.0.0", "--port", "8000"]
