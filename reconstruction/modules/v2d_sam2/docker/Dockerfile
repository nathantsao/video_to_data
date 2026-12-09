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

COPY v2d_common /workspace/v2d_common
COPY v2d_mv /workspace/v2d_mv
COPY v2d_sam2 /workspace/v2d_sam2

# xpu: skip the SAM2 CUDA op (connected components; v2d.sam2.lib.sam2_utils supplies an OpenCV
# replacement) and build without isolation so the base image's XPU torch is used, not a fresh one.
RUN if [ "$V2D_BACKEND" = "xpu" ]; then \
        SAM2_BUILD_CUDA=0 pip install --no-build-isolation \
            -e "/workspace/v2d_common[io]" -e /workspace/v2d_mv -e /workspace/v2d_sam2/lib; \
    else \
        pip install -e "/workspace/v2d_common[io]" -e /workspace/v2d_mv -e /workspace/v2d_sam2/lib; \
    fi

# XPU builds must keep the XPU torch from the base image (PIP_CONSTRAINT guards the resolver).
RUN if [ "$V2D_BACKEND" = "xpu" ]; then \
        python -c "import torch; assert torch.__version__.endswith('+xpu'), torch.__version__"; \
    fi
