ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
FROM ${BASE_IMAGE}
ARG V2D_BACKEND=cuda
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# cuda: build the custom deformable-attention _C op. xpu: no CUDA toolkit is present, so
# GroundingDINO's setup.py builds no extension and ms_deform_attn falls back to its
# pure-torch implementation (it picks the op only when `value.is_cuda`).
RUN git clone https://github.com/IDEA-Research/GroundingDINO.git /tmp/GroundingDINO && \
    cd /tmp/GroundingDINO && \
    if [ "$V2D_BACKEND" = "xpu" ]; then \
        pip install --no-build-isolation . ; \
    else \
        FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0" \
        pip install --no-build-isolation . ; \
    fi && \
    rm -rf /tmp/GroundingDINO

RUN pip install "transformers==4.27.4"
RUN pip install huggingface-hub requests Pillow opencv-python

# GroundingDINO's SwinT config uses bert-base-uncased for text encoding.
# Cache it while building the image so inference never depends on live Hub access.
ENV HF_HOME=/opt/huggingface
RUN python -c "from transformers import AutoTokenizer, BertModel; AutoTokenizer.from_pretrained('bert-base-uncased'); BertModel.from_pretrained('bert-base-uncased')"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY . /workspace

RUN pip install -e "/workspace/v2d_common[io]" \
    -e /workspace/v2d_mv \
    -e /workspace/v2d_grounding_dino/lib

# XPU builds must keep the XPU torch from the base image (PIP_CONSTRAINT guards the resolver).
RUN if [ "$V2D_BACKEND" = "xpu" ]; then \
        python -c "import torch; assert torch.__version__.endswith('+xpu'), torch.__version__"; \
    fi
