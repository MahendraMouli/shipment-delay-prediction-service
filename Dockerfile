
# ------------------------------------------------
# Stage 1: Build Python environment
# ------------------------------------------------
FROM python:3.14-slim AS builder

ENV VIRTUAL_ENV=/opt/venv

RUN python -m venv ${VIRTUAL_ENV}

ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

WORKDIR /build

COPY requirements-inference.txt .

RUN pip install --no-cache-dir \
    -r requirements-inference.txt


# ------------------------------------------------
# Stage 2: Runtime image
# ------------------------------------------------
FROM python:3.14-slim AS runtime

ENV VIRTUAL_ENV=/opt/venv

ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Create a non-root user
RUN groupadd --system --gid 10001 appgroup && \
    useradd --system \
        --uid 10001 \
        --gid appgroup \
        --create-home \
        --home-dir /home/app \
        --shell /usr/sbin/nologin \
        appuser

WORKDIR /app

# Copy installed dependencies
COPY --from=builder /opt/venv /opt/venv

# Copy application source
COPY --chown=10001:10001 src/ ./src/

# Run as non-root
USER 10001:10001

EXPOSE 8000

# Container readiness check
HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=60s \
    --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=3)"]

# Start FastAPI
CMD ["uvicorn", "src.inference.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
