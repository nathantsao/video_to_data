"""FoundationPose scorer/refiner backend selection."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from v2d.common.device import UnsupportedBackendError, resolve_backend
from v2d.foundation_pose.lib.trt_engine import ensure_engines, runtime_manifest


NVIDIA_TENSORRT = "nvidia_tensorrt"
NVLABS_PYTORCH = "nvlabs_pytorch"
AUTO_BACKEND = "auto"
# "auto" resolves to TensorRT on CUDA (unchanged behaviour) and to the pure-PyTorch NVLabs
# checkpoints everywhere else (Intel XPU, CPU), see backend_resolve().
DEFAULT_BACKEND = AUTO_BACKEND
SUPPORTED_BACKENDS = (NVIDIA_TENSORRT, NVLABS_PYTORCH)
BACKEND_CHOICES = (AUTO_BACKEND, *SUPPORTED_BACKENDS)


def backend_resolve(backend: str | None = DEFAULT_BACKEND) -> str:
    """Resolve ``backend`` (``None``/``"auto"`` or an explicit name) to a concrete backend.

    TensorRT only exists for CUDA, so forcing ``nvidia_tensorrt`` on XPU or CPU raises
    ``UnsupportedBackendError`` instead of failing deep inside the TensorRT import.
    """
    device = resolve_backend()
    if backend in (None, AUTO_BACKEND):
        return NVIDIA_TENSORRT if device == "cuda" else NVLABS_PYTORCH
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported FoundationPose backend {backend!r}; "
            f"expected one of {BACKEND_CHOICES}"
        )
    if backend == NVIDIA_TENSORRT and device != "cuda":
        raise UnsupportedBackendError(
            f"FoundationPose backend {NVIDIA_TENSORRT!r} needs TensorRT and an NVIDIA GPU, but the "
            f"selected device is {device!r}. Use backend={NVLABS_PYTORCH!r} (the default off CUDA)."
        )
    return backend


@dataclass
class PredictorBackend:
    scorer: Any
    refiner: Any
    runtime_info: dict


def _nvlabs_weights_dir(weights_dir: str | os.PathLike[str]) -> Path:
    root = Path(weights_dir)
    nested = root / NVLABS_PYTORCH
    if nested.is_dir():
        return nested
    # Retain compatibility with already-provisioned weight directories while
    # new downloads use the named backend subdirectory.
    return root


def create_predictor_backend(
    backend: str | None = DEFAULT_BACKEND,
    weights_dir: str | os.PathLike[str] = "",
) -> PredictorBackend:
    backend = backend_resolve(backend)

    if backend == NVIDIA_TENSORRT:
        engines = ensure_engines(weights_dir)
        from v2d.foundation_pose.lib.trt_predictors import (
            TensorRTPoseRefinePredictor,
            TensorRTScorePredictor,
        )

        return PredictorBackend(
            scorer=TensorRTScorePredictor(engines["score"]),
            refiner=TensorRTPoseRefinePredictor(engines["refine"]),
            runtime_info=runtime_manifest(weights_dir, engines),
        )

    fp_dir = Path(__file__).resolve().parent / "FoundationPose"
    if str(fp_dir) not in sys.path:
        sys.path.insert(0, str(fp_dir))
    resolved_weights = _nvlabs_weights_dir(weights_dir)
    os.environ["FOUNDATIONPOSE_WEIGHTS_DIR"] = str(resolved_weights)
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from learning.training.predict_score import ScorePredictor

    return PredictorBackend(
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        runtime_info={
            "backend": NVLABS_PYTORCH,
            "weights_dir": str(resolved_weights),
            "scorer_run": "2024-01-11-20-02-45",
            "refiner_run": "2023-10-28-18-33-37",
        },
    )
