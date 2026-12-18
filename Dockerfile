# Multi-stage production Dockerfile for EvalGrid API & Async Worker (v0.1.0)
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts

RUN uv sync --no-dev --no-editable

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libpq5 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 evalgrid

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/logs /app/data/seed /app/data/local_objects \
    && chown -R evalgrid:evalgrid /app

USER evalgrid
EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=15s \
    CMD curl -sf http://127.0.0.1:8000/health || exit 1

CMD ["evalgrid", "serve", "--host", "0.0.0.0", "--port", "8000"]
