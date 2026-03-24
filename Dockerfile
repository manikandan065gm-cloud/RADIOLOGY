# ============================================================
# Dockerfile — Radiology AI Report Generation System
# ============================================================
# Multi-stage build:
#   Stage 1 (builder) : install Python deps into a venv
#   Stage 2 (runtime) : lean runtime image with GPU support
# ============================================================

# --------------- Stage 1: Builder -------------------------
FROM python:3.10-slim AS builder

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    libgomp1 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --------------- Stage 2: Runtime -------------------------
FROM python:3.10-slim AS runtime

LABEL maintainer="Radiology AI Team"
LABEL version="1.0.0"
LABEL description="Memory-Efficient AI Radiology Report Generation System"

WORKDIR /app

# Runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual env from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application source
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY models/ ./models/
COPY data/ ./data/

# Create required directories
RUN mkdir -p /app/data /app/models/vision_encoder /app/models/slm_model

# Environment variables (can be overridden at runtime)
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1
ENV VISION_MODEL_ID="Salesforce/blip2-opt-2.7b"
ENV SLM_MODEL_ID="microsoft/phi-2"
ENV LORA_ADAPTER_PATH="/app/models/slm_model/lora_adapter"
ENV USE_4BIT="false"
ENV GRADIO_PORT="7860"
ENV BACKEND_URL="http://localhost:8000"

# Ports
EXPOSE 8000 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Startup script — launches both backend and frontend
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
