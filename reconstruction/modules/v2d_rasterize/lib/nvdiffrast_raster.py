# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nvdiffrast rasterizer backend: CUDA build, or the Intel XPU (SYCL) build of the nvdiffrast fork."""
from __future__ import annotations

import torch

from v2d.rasterize.lib.rasterizer import NVDIFFRAST, Rasterization, RasterizerUnavailableError


class NvdiffrastRasterizer:
    name = NVDIFFRAST

    def __init__(self, device: torch.device | str | None = None) -> None:
        try:
            import nvdiffrast.torch as dr
        except ImportError as exc:
            raise RasterizerUnavailableError(
                "rasterizer 'nvdiffrast' requires the nvdiffrast package (CUDA or XPU/SYCL build); "
                "use V2D_RASTERIZER=torch_raster"
            ) from exc
        self._dr = dr
        self._ctx = dr.RasterizeCudaContext(str(device)) if device is not None else dr.RasterizeCudaContext()

    def rasterize(
        self, pos_clip: torch.Tensor, faces: torch.Tensor, resolution: tuple[int, int]
    ) -> Rasterization:
        # nvdiffrast takes contiguous float32 positions and int32 triangle indices (the contract's faces dtype
        # is int32, but callers may pass int64).
        rast, _ = self._dr.rasterize(
            self._ctx,
            pos_clip.to(torch.float32).contiguous(),
            faces.to(torch.int32).contiguous(),
            resolution=[int(resolution[0]), int(resolution[1])],
        )
        return Rasterization(rast)

    def interpolate(
        self, attr: torch.Tensor, rasterization: Rasterization, faces: torch.Tensor
    ) -> torch.Tensor:
        out, _ = self._dr.interpolate(attr, rasterization.rast, faces.to(torch.int32).contiguous())
        return out

    def texture(self, tex: torch.Tensor, uv: torch.Tensor, filter_mode: str = "linear") -> torch.Tensor:
        return self._dr.texture(tex, uv, filter_mode=filter_mode)
