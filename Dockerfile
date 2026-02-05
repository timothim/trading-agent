# ==============================================================================
# Trading Agent - Multi-stage Dockerfile
# ==============================================================================
# Build stage for installing dependencies
FROM python:3.11-slim as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements and install
WORKDIR /app
COPY pyproject.toml .
RUN pip install --upgrade pip setuptools wheel && \
    pip install -e .

# ==============================================================================
# Production stage
# ==============================================================================
FROM python:3.11-slim as production

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src:$PYTHONPATH"

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Create non-root user
RUN useradd --create-home --shell /bin/bash trader
USER trader

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=trader:trader . .

# Create directories
RUN mkdir -p data/raw data/processed models logs

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["python", "scripts/train.py"]

# ==============================================================================
# Development stage
# ==============================================================================
FROM production as development

USER root

# Install development dependencies
RUN pip install -e ".[dev]"

# Install additional dev tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    vim \
    htop \
    && rm -rf /var/lib/apt/lists/*

USER trader

# Override command for development
CMD ["bash"]

# ==============================================================================
# MLflow stage
# ==============================================================================
FROM python:3.11-slim as mlflow

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir mlflow[extras]

WORKDIR /mlflow

# Create directories
RUN mkdir -p /mlflow/artifacts /mlflow/db

EXPOSE 5000

CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:///db/mlflow.db", \
     "--default-artifact-root", "/mlflow/artifacts"]
