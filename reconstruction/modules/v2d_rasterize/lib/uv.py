# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-pixel UV and coverage from any v2d rasterizer, replacing utils3d rasterize_triangle_faces."""
from __future__ import annotations

import torch

from v2d.rasterize.lib.rasterizer import Rasterizer


def rasterize_uv(
    rasterizer: Rasterizer,
    pos_clip: torch.Tensor,
    faces: torch.Tensor,
    uvs: torch.Tensor,
    resolution: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``uv`` of shape (N, H, W, 2) and ``mask`` of shape (N, H, W) in nvdiffrast row order."""
    rast = rasterizer.rasterize(pos_clip, faces, resolution)
    uv = rasterizer.interpolate(uvs.to(torch.float32), rast, faces)
    return uv, rast.mask
