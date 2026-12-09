ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
FROM ${BASE_IMAGE}
ARG V2D_BACKEND=cuda
ENV DEBIAN_FRONTEND=noninteractive
ENV PYOPENGL_PLATFORM=egl
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget ffmpeg \
    libgl1 libegl1 libglib2.0-0 libxrender1 libsm6 libxext6 libglfw3 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "numpy<2" \
    Pillow opencv-python tqdm \
    pyrender trimesh \
    smplx==0.1.28 \
    yacs hydra-core omegaconf einops timm \
    huggingface_hub transformers safetensors \
    ultralytics==8.1.34 roma scikit-image dill

# manotorch + chumpy (same as hamer; needed by the MANO layer used in render).
# chumpy's setup.py imports pip, which is missing from pip's isolated build env on the venv-based
# XPU base image, so build it without isolation (setuptools/wheel installed explicitly).
RUN pip install --no-cache-dir setuptools wheel && \
    pip install --no-cache-dir --no-build-isolation git+https://github.com/mattloper/chumpy.git && \
    pip install --no-cache-dir git+https://github.com/lixiny/manotorch.git

# WiLoR mini pipeline — provides WiLorHandPose3dEstimationPipeline (detector + reconstructor).
# Installed --no-deps because its requirements.txt pins torch<=2.5, which conflicts with the XPU
# torch; its remaining requirements (smplx==0.1.28, ultralytics==8.1.34, roma, ...) are installed above.
ARG WILOR_MINI_REPO=https://github.com/warmshao/WiLoR-mini.git
ARG WILOR_MINI_COMMIT=ebec42f94c389070cdd7dda6fd1bf0b4a659c960
RUN pip install --no-cache-dir --no-deps git+${WILOR_MINI_REPO}@${WILOR_MINI_COMMIT}

COPY . /workspace
RUN pip install -e /workspace/v2d_common \
    -e /workspace/v2d_wilor/lib

# Sanity-check at build time so a broken install fails the build, not the run.
RUN python -c "from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline; print('wilor_mini import OK')"

# XPU builds must keep the XPU torch from the base image (PIP_CONSTRAINT guards the resolver).
RUN if [ "$V2D_BACKEND" = "xpu" ]; then \
        python -c "import torch; assert torch.__version__.endswith('+xpu'), torch.__version__"; \
    fi
