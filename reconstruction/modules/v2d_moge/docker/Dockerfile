ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
FROM ${BASE_IMAGE}
ARG V2D_BACKEND=cuda
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    git \
    zip \
    && rm -rf /var/lib/apt/lists/*

COPY . /workspace

RUN pip install -e /workspace/v2d_common -e /workspace/v2d_moge/lib

# XPU builds must keep the XPU torch from the base image (PIP_CONSTRAINT guards the resolver).
RUN if [ "$V2D_BACKEND" = "xpu" ]; then \
        python -c "import torch; assert torch.__version__.endswith('+xpu'), torch.__version__"; \
    fi
