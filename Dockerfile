# syntax=docker/dockerfile:1.7
# Cross-platform multi-stage build for SORCE Polyp Vision
# Serves both the built React/Vite SPA and FastAPI local inference API on port 8000.

# ---------------------------------------------------------------------------
# Stage 1: Build React + Vite frontend SPA
# ---------------------------------------------------------------------------
FROM node:22-slim AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build


# ---------------------------------------------------------------------------
# Stage 2: Python 3.12 CPU/ONNX runtime serving API + built SPA
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ARG UV_VERSION=0.6.14

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/app/src" \
    POLYP_REPO_ROOT="/app" \
    POLYP_DATA_DIR="/app/.polyp_vision_data" \
    POLYP_MODELS_DIR="/app/models" \
    U2NET_HOME="/app/models/rembg" \
    HF_HOME="/app/models/.cache/huggingface"

# Minimal system libraries for OpenCV (libgl1, libglib2.0-0), ONNX Runtime (libgomp1),
# and git for resolving pyproject git dependencies during uv sync.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        git \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official static binary image
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

WORKDIR /app

# Install Python dependencies into /opt/venv from pyproject.toml / uv.lock
COPY pyproject.toml uv.lock* ./
RUN if [ -f uv.lock ]; then \
        uv sync --frozen --no-dev --no-install-project; \
    else \
        uv sync --no-dev --no-install-project; \
    fi

# Copy application source, helper scripts, and built SPA assets
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

# Create non-root runtime user and writable mount points
RUN groupadd --gid 10001 polyp \
    && useradd --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin polyp \
    && mkdir -p /app/.polyp_vision_data /app/models/rembg /app/models/.cache/huggingface /app/Data \
    && chown -R polyp:polyp /app

USER polyp

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

ENTRYPOINT ["uvicorn", "polyp_vision.api.main:app"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
