# Multi-stage CUDA runtime Dockerfile for dbserve
FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

# Create isolated virtual environment
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml requirements.txt ./
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
    && pip install -r requirements.txt

COPY src ./src
COPY configs ./configs
RUN pip install --no-deps .

RUN chown -R appuser:appuser /app /opt/venv
USER appuser

ENV TORCH_HOME=/home/appuser/.cache/torch \
    BATCH_MODE=adaptive \
    MODEL_NAME=resnet50 \
    PRECISION=fp16 \
    DEVICE=cuda:0

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -sf http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "dbserve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
