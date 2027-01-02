FROM ghcr.io/astral-sh/uv:0.13.15 AS uv
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/home/nexus/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra observability

COPY backend ./backend
COPY migrations ./migrations
COPY alembic.ini ./
RUN useradd --create-home --uid 10001 nexus \
    && mkdir -p /home/nexus/.cache \
    && chown nexus:nexus /home/nexus/.cache

USER nexus
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
