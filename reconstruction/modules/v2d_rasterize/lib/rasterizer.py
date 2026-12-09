# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral rasterizer contract and backend selection.

A rasterizer turns clip-space triangles into per-pixel visibility (z-buffer) and
perspective-correct barycentric coordinates. The result layout follows nvdiffrast so
the CUDA backend can be used as-is and other backends are drop-in replacements.

Backends:

* ``nvdiffrast``   - CUDA build, or the Intel XPU (SYCL) build of the nvdiffrast fork
  (``v2d.rasterize.lib.nvdiffrast_raster``).
* ``torch_raster`` - pure torch, any device (``v2d.rasterize.lib.torch_raster``).

Selection: explicit ``name`` argument, then ``V2D_RASTERIZER`` (``auto|nvdiffrast|torch_raster``),
then ``auto``: nvdiffrast when the selected device backend is CUDA or XPU and nvdiffrast imports,
``torch_raster`` otherwise.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

NVDIFFRAST = "nvdiffrast"
TORCH_RASTER = "torch_raster"
RASTERIZER_NAMES = (NVDIFFRAST, TORCH_RASTER)
# Retired names, replaced by nvdiffrast; they are rejected with a pointer instead of silently falling back.
_RETIRED_NAMES = {"pytorch3d": NVDIFFRAST}
ENV_RASTERIZER = "V2D_RASTERIZER"


class RasterizerUnavailableError(RuntimeError):
    """The requested rasterizer backend cannot run in this environment."""


@dataclass(frozen=True)
class Rasterization:
    """Per-pixel rasterizer output.

    ``rast`` is ``(N, H, W, 4)`` float32 with channels ``(u, v, z/w, triangle_id + 1)``.
    The barycentric weights of a covered pixel are ``(u, v, 1 - u - v)`` for the triangle's
    vertices ``(0, 1, 2)``. Background pixels are all zero. Row 0 is the clip-space ``y = -1``
    edge (nvdiffrast convention); callers flip to image order themselves.
    """

    rast: torch.Tensor

    @property
    def barycentric(self) -> torch.Tensor:
        """``(N, H, W, 2)`` barycentric ``(u, v)``."""
        return self.rast[..., :2]

    @property
    def depth_ndc(self) -> torch.Tensor:
        """``(N, H, W)`` clip-space ``z / w``."""
        return self.rast[..., 2]

    @property
    def triangle_id(self) -> torch.Tensor:
        """``(N, H, W)`` int64 triangle index, ``-1`` on background."""
        return self.rast[..., 3].to(torch.int64) - 1

    @property
    def coverage(self) -> torch.Tensor:
        """``(N, H, W, 1)`` float32, 1 where a triangle covers the pixel."""
        return (self.rast[..., 3:4] > 0).to(self.rast.dtype)

    @property
    def mask(self) -> torch.Tensor:
        """``(N, H, W)`` bool coverage."""
        return self.rast[..., 3] > 0


@runtime_checkable
class Rasterizer(Protocol):
    """Rasterize clip-space triangles and interpolate attributes. No gradients."""

    name: str

    def rasterize(
        self, pos_clip: torch.Tensor, faces: torch.Tensor, resolution: tuple[int, int]
    ) -> Rasterization:
        """``pos_clip`` ``(N, V, 4)`` float32, ``faces`` ``(F, 3)`` int32, ``resolution`` ``(H, W)``."""
        ...

    def interpolate(
        self, attr: torch.Tensor, rasterization: Rasterization, faces: torch.Tensor
    ) -> torch.Tensor:
        """Interpolate per-vertex ``attr`` ``(V, C)`` or ``(N, V, C)`` to ``(N, H, W, C)``; zero on background."""
        ...

    def texture(self, tex: torch.Tensor, uv: torch.Tensor, filter_mode: str = "linear") -> torch.Tensor:
        """Sample ``tex`` ``(1 or N, Ht, Wt, C)`` at ``uv`` ``(N, H, W, 2)`` in ``[0, 1]`` (wrap boundary)."""
        ...


def rasterizer_name_resolve(name: str | None = None) -> str:
    """Resolve the backend name; see module docstring for the precedence."""
    from v2d.common.device import resolve_backend

    want = (name or os.environ.get(ENV_RASTERIZER, "auto")).strip().lower() or "auto"
    if want in _RETIRED_NAMES:
        raise ValueError(f"Rasterizer {want!r} was replaced by {_RETIRED_NAMES[want]!r}; use that instead")
    if want not in ("auto", *RASTERIZER_NAMES):
        raise ValueError(f"Unknown rasterizer {want!r}; expected auto or one of {RASTERIZER_NAMES}")
    if want != "auto":
        return want
    if resolve_backend() in ("cuda", "xpu"):
        try:
            import nvdiffrast.torch  # noqa: F401
        except ImportError:
            return TORCH_RASTER
        return NVDIFFRAST
    return TORCH_RASTER


def rasterizer_create(name: str | None = None, device: torch.device | str | None = None) -> Rasterizer:
    """Instantiate a rasterizer. ``device`` is only used by the nvdiffrast context (CUDA or XPU)."""
    resolved = rasterizer_name_resolve(name)
    # ``auto`` follows the host backend, but a CPU tensor device cannot use the nvdiffrast context.
    if resolved == NVDIFFRAST and device is not None and torch.device(device).type == "cpu" and (name or "auto") == "auto" \
            and not os.environ.get(ENV_RASTERIZER):
        resolved = TORCH_RASTER
    if resolved == NVDIFFRAST:
        from v2d.rasterize.lib.nvdiffrast_raster import NvdiffrastRasterizer

        return NvdiffrastRasterizer(device)
    from v2d.rasterize.lib.torch_raster import TorchRasterizer

    return TorchRasterizer()
