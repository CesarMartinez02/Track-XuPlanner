# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1 — Builder: install package & runtime wheels into an isolated virtualenv
# ==============================================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY pyproject.toml ./
COPY src ./src
COPY prompts ./prompts

RUN pip install --upgrade pip && pip install .

# ==============================================================================
# Stage 2 — Hardened Non-Root Runtime (`RSEC-11`)
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    APP_ENV=production \
    GEMINI_STORE_INTERACTIONS=false \
    DATABASE_URL=sqlite:////app/data/track_xuplanner.db \
    VECTOR_STORE_DIR=/app/data/vector_store \
    UPLOAD_DIR=/app/data/uploads

WORKDIR /app

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser && \
    mkdir -p /app/data/vector_store /app/data/uploads && \
    chown -R 10001:10001 /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 prompts /app/prompts

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"]

CMD ["uvicorn", "track_xuplanner.main:app", "--host", "0.0.0.0", "--port", "8000"]
