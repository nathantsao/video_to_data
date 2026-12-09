# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.backend import host_flavor, resolve_backend

IMAGE_NAME = "v2d_foundation_pose"
MODULES_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# Build outputs of the CUDA image that a dev bind-mount of the source tree would hide. The XPU
# image builds neither mycpp nor mycuda, so there is nothing to preserve (and mounting volumes at
# paths that do not exist would create stray directories in the host tree).
DEV_PRESERVE_VOLUMES = [] if host_flavor() == "xpu" else [
    "/workspace/v2d_foundation_pose/lib/FoundationPose/mycpp/build",
    "/workspace/v2d_foundation_pose/lib/FoundationPose/bundlesdf/mycuda",
]


NVIDIA_TENSORRT = "nvidia_tensorrt"
NVLABS_PYTORCH = "nvlabs_pytorch"
BACKEND_CHOICES = ("auto", NVIDIA_TENSORRT, NVLABS_PYTORCH)


def backend_resolve(backend: str | None) -> str:
    """Predictor backend for this host: TensorRT on CUDA (unchanged default), NVLabs PyTorch otherwise.

    TensorRT is CUDA-only, so the default must not be ``nvidia_tensorrt`` when the stage runs on
    Intel XPU or CPU. An explicit name is passed through; the container validates it.
    """
    if backend not in (None, "auto"):
        return backend
    return NVIDIA_TENSORRT if resolve_backend("foundation_pose") == "cuda" else NVLABS_PYTORCH


def cuda_alloc_env() -> dict[str, str]:
    """Allocator tuning for the mesh-scale search; ``PYTORCH_CUDA_ALLOC_CONF`` only means something on CUDA."""
    if resolve_backend("foundation_pose") == "cuda":
        return {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return {}
