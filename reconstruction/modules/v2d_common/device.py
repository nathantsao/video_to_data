# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Accelerator backend selection shared by host wrappers and container libs.

Two layers live here:

* Torch-free: ``Backend``, ``requested_backend``. The host-side docker wrappers
  import these, so this part must never import torch at module level.
* Torch-aware: ``get_device``, ``autocast`` and friends. Torch is imported
  lazily inside each function so that importing ``v2d.common`` on the host
  stays free of ML dependencies.

Selection order: ``V2D_DEVICE_<MODULE>`` (per-stage override), then
``V2D_DEVICE`` (``xpu|cuda|cpu|auto``, default ``auto``). ``auto`` resolves to
xpu, then cuda, then cpu.

All library code should go through this module instead of hard-coding
``"cuda"`` / ``torch.cuda.*``.
"""
from __future__ import annotations

import contextlib
import os
import warnings
from typing import Iterator

Backend = str  # one of BACKENDS
BACKENDS = ("xpu", "cuda", "cpu")
ENV_DEVICE = "V2D_DEVICE"
ENV_DEVICE_INDEX = "V2D_DEVICE_INDEX"
ENV_COMPILE = "V2D_COMPILE"


class UnsupportedBackendError(RuntimeError):
    """Raised when a stage cannot run on the requested backend."""


def requested_backend(module: str | None = None) -> str:
    """Return the requested backend: ``xpu``, ``cuda``, ``cpu`` or ``auto``.

    ``module`` selects the per-stage override ``V2D_DEVICE_<MODULE>`` (for
    example ``sam3d`` reads ``V2D_DEVICE_SAM3D``), which wins over ``V2D_DEVICE``.
    """
    value = None
    if module:
        value = os.environ.get(f"{ENV_DEVICE}_{module.upper()}")
    if not value:
        value = os.environ.get(ENV_DEVICE, "auto")
    value = value.strip().lower() or "auto"
    if value != "auto" and value not in BACKENDS:
        raise ValueError(f"Invalid {ENV_DEVICE} value {value!r}; expected one of auto, {', '.join(BACKENDS)}")
    return value


def _xpu_available() -> bool:
    import torch

    return hasattr(torch, "xpu") and torch.xpu.is_available()


def resolve_backend(module: str | None = None) -> str:
    """Resolve the backend to use. Raises if an explicit request is unavailable."""
    import torch

    want = requested_backend(module)
    if want == "xpu":
        if not _xpu_available():
            raise RuntimeError(f"{ENV_DEVICE}=xpu requested but torch.xpu is not available")
        return "xpu"
    if want == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"{ENV_DEVICE}=cuda requested but torch.cuda is not available")
        return "cuda"
    if want == "cpu":
        return "cpu"
    if _xpu_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def device_type(module: str | None = None) -> str:
    """Return the torch device-type string (``"xpu"``, ``"cuda"`` or ``"cpu"``)."""
    return resolve_backend(module)


def get_device(index: int | None = None, module: str | None = None):
    """Return the ``torch.device`` for the selected backend.

    ``index`` defaults to ``V2D_DEVICE_INDEX`` when set; otherwise the current
    device. Containers normally see a single card via ``ZE_AFFINITY_MASK`` /
    ``CUDA_VISIBLE_DEVICES``, so the index is usually 0.
    """
    import torch

    backend = resolve_backend(module)
    if backend == "cpu":
        return torch.device("cpu")
    if index is None:
        env_index = os.environ.get(ENV_DEVICE_INDEX)
        index = int(env_index) if env_index else None
    return torch.device(backend, index) if index is not None else torch.device(backend)


def is_accelerator(module: str | None = None) -> bool:
    return resolve_backend(module) != "cpu"


def autocast(dtype=None, enabled: bool = True, module: str | None = None):
    """``torch.autocast`` bound to the selected backend.

    Always use this instead of ``torch.autocast(device_type="cuda")``: a missed
    ``device_type`` silently runs XPU tensors in fp32.
    """
    import torch

    backend = resolve_backend(module)
    if dtype is None:
        dtype = torch.bfloat16
    return torch.autocast(device_type=backend, dtype=dtype, enabled=enabled)


def amp_dtype(module: str | None = None):
    """Preferred reduced-precision dtype: bf16 on xpu (no GradScaler needed)."""
    import torch

    return torch.bfloat16 if resolve_backend(module) in ("xpu", "cpu") else torch.float16


def _backend_module(module: str | None = None):
    import torch

    backend = resolve_backend(module)
    if backend == "xpu":
        return torch.xpu
    if backend == "cuda":
        return torch.cuda
    return None


def empty_cache(module: str | None = None) -> None:
    mod = _backend_module(module)
    if mod is not None:
        mod.empty_cache()


def synchronize(module: str | None = None) -> None:
    mod = _backend_module(module)
    if mod is not None:
        mod.synchronize()


def manual_seed_all(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if _xpu_available():
        torch.xpu.manual_seed_all(seed)


def max_memory_allocated(module: str | None = None) -> int:
    mod = _backend_module(module)
    return int(mod.max_memory_allocated()) if mod is not None else 0


def reset_peak_memory_stats(module: str | None = None) -> None:
    mod = _backend_module(module)
    if mod is not None:
        mod.reset_peak_memory_stats()


def set_memory_fraction(fraction: float, module: str | None = None) -> None:
    mod = _backend_module(module)
    if mod is not None:
        mod.set_per_process_memory_fraction(fraction)


def supports_fp64(module: str | None = None) -> bool:
    """Whether the device supports fp64. XPU reports capability as a dict."""
    backend = resolve_backend(module)
    if backend == "xpu":
        import torch

        caps = torch.xpu.get_device_capability()
        return bool(caps.get("has_fp64", False)) if isinstance(caps, dict) else True
    return True


def sdpa_flash_ok(module: str | None = None) -> bool:
    """Whether a fused SDPA (flash) kernel is expected for unmasked bf16/fp16 attention.

    CUDA: compute capability >= 8. XPU: fused kernel exists for training and
    unmasked attention on torch >= 2.15 only; masks, dropout and fp32 fall back
    to the math kernel regardless.
    """
    import torch

    backend = resolve_backend(module)
    if backend == "cuda":
        return torch.cuda.get_device_properties(0).major >= 8
    if backend == "xpu":
        major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        return (major, minor) >= (2, 15)
    return False


def compile_enabled(module: str | None = None) -> bool:
    """``torch.compile`` gate: on for cuda, opt-in (``V2D_COMPILE=1``) elsewhere."""
    if os.environ.get(ENV_COMPILE) is not None:
        return os.environ[ENV_COMPILE] not in ("", "0", "false", "False")
    return resolve_backend(module) == "cuda"


def cpu_generator(seed: int):
    """CPU ``torch.Generator``; sample noise on CPU then move it to the device so
    cross-backend results are comparable."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


_group_norm_patched = False


def _group_norm_forward(self, input):
    import torch.nn.functional as F

    # torch 2.15.0+xpu segfaults in F.group_norm when weight and bias are both passed
    # (fp32 and bf16; fp16 is fine). Normalise without the affine part, then apply it.
    if input.device.type != "xpu" or self.weight is None or self.bias is None:
        return F.group_norm(input, self.num_groups, self.weight, self.bias, self.eps)
    out = F.group_norm(input, self.num_groups, None, None, self.eps)
    shape = (1, -1) + (1,) * (input.dim() - 2)
    return out * self.weight.view(shape) + self.bias.view(shape)


def patch_group_norm() -> None:
    """Idempotently route ``nn.GroupNorm`` through the XPU segfault workaround.

    Only XPU tensors with an affine GroupNorm take the workaround path; every other call is
    unchanged. Subclasses that call ``super().forward`` (e.g. SAM 3D's ``SparseGroupNorm``)
    are covered because the patch is on ``nn.GroupNorm.forward``.
    """
    global _group_norm_patched
    if not _group_norm_patched:
        import torch

        torch.nn.GroupNorm.forward = _group_norm_forward
        _group_norm_patched = True


@contextlib.contextmanager
def stage_fallback_warning(module: str) -> Iterator[None]:
    """Warn once when a stage is forced onto CPU via ``V2D_DEVICE_<MODULE>=cpu``."""
    if requested_backend(module) == "cpu" and requested_backend() != "cpu":
        warnings.warn(f"{module}: running on CPU via {ENV_DEVICE}_{module.upper()}=cpu (slow)", stacklevel=2)
    yield
