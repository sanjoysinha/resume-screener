# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.9-slim AS builder

WORKDIR /build

# System deps needed to compile some spaCy Cython extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install all Python deps into /install so we can copy them to final stage
RUN pip install --upgrade pip \
 && pip install --prefix=/install --no-cache-dir -r requirements.txt


# ── Stage 2: runtime image ─────────────────────────────────────────────────────
FROM python:3.9-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source (no venv, no __pycache__)
COPY config.py file_handler.py resume_parser.py \
     jd_parser.py scorer.py screener.py \
     api.py schemas.py main.py ./
COPY data/ ./data/

# Download spaCy model at build time so container starts instantly
RUN python -m spacy download en_core_web_lg

# Non-root user for security
RUN useradd --no-create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Disable stdout buffering so logs appear immediately
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
