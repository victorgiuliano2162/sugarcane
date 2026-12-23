FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# PyTorch CPU leve + ONNX + ONNXRuntime + LiteRT + Pillow
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1 && \
    pip install onnx onnxruntime pillow numpy ai-edge-litert

# ESP-PPQ oficial da Espressif (com fallback direto do repo caso pip wheel nao exista)
RUN pip install esp-ppq || pip install "git+https://github.com/espressif/esp-ppq.git"

WORKDIR /workspace
