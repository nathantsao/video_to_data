# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral replacements for the rasterization used by SAM 3D texture baking and hole filling.

Replaces ``utils3d.torch.RastContext(backend="cuda")`` and ``utils3d.torch.rasterize_triangle_faces``
on non-CUDA devices. Conventions match the function as it existed in utils3d when sam-3d-objects was
written:

* clip = ``[vertices, 1] @ (projection @ view).T``;
* ``uv`` is returned in nvdiffrast row order (row 0 is clip ``y = -1``), and ``mask`` / visibility
  are flipped to image order (row 0 is the top image row), exactly as the upstream function does.
  Callers that flip ``uv`` themselves (fast mode) get the same result as upstream.
"""
from __future__ import annotations

import torch

from v2d.rasterize.lib.rasterizer import Rasterizer, rasterizer_create
from v2d.rasterize.lib.uv import rasterize_uv


def make_rasterizer(device: torch.device | str | None = None) -> Rasterizer:
    """Backend picked by ``V2D_RASTERIZER`` (auto: pure torch off CUDA)."""
    return rasterizer_create(None, device)


def _clip_positions(vertices: torch.Tensor, view: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    """``(V, 4)`` clip positions for ``(V, 3)`` or ``(V, 4)`` vertices."""
    if vertices.shape[-1] == 3:
        vertices = torch.cat([vertices, torch.ones_like(vertices[..., :1])], dim=-1)
    mvp = projection @ view
    return vertices.to(mvp.dtype) @ mvp.transpose(-1, -2)


def rasterize_view_uv(
    rasterizer: Rasterizer,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    uvs: torch.Tensor,
    view: torch.Tensor,
    projection: torch.Tensor,
    resolution: tuple[int, int],
    image_order: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel uv ``(H, W, 2)`` and coverage ``(H, W)`` for one view.

    With ``image_order=True`` both are flipped to image order (the fast-mode convention).
    With ``image_order=False`` both stay in nvdiffrast row order (the opt-mode convention, where
    observations and masks are flipped instead).
    """
    pos = _clip_positions(vertices, view, projection)[None].to(torch.float32)
    uv, mask = rasterize_uv(rasterizer, pos, faces.to(torch.int32), uvs.to(torch.float32), resolution)
    uv, mask = uv[0], mask[0]
    if image_order:
        uv, mask = uv.flip(0), mask.flip(0)
    return uv, mask


def face_visibility_counts(
    rasterizer: Rasterizer,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    views: torch.Tensor,
    projection: torch.Tensor,
    resolution: int,
) -> torch.Tensor:
    """Number of views in which each face is visible, ``(F,)`` int32.

    Mirrors the upstream ``_fill_holes`` loop: a face counts once per view, using coverage
    (``face_id > 0``) at each pixel.
    """
    faces32 = faces.to(torch.int32)
    counts = torch.zeros(faces.shape[0], dtype=torch.int32, device=vertices.device)
    for view in views:
        pos = _clip_positions(vertices, view, projection)[None].to(torch.float32)
        rast = rasterizer.rasterize(pos, faces32, (resolution, resolution))
        visible = torch.unique(rast.triangle_id[0][rast.mask[0]])
        counts[visible] += 1
    return counts


def uv_space_coverage(
    rasterizer: Rasterizer,
    uvs: torch.Tensor,
    faces: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """UV-space triangle coverage ``(size, size)`` float32 in image order, for the inpaint hole mask."""
    zeros = torch.zeros_like(uvs[:, :1])
    ones = torch.ones_like(uvs[:, :1])
    pos = torch.cat([uvs * 2 - 1, zeros, ones], dim=-1)[None].to(torch.float32)
    rast = rasterizer.rasterize(pos, faces.to(torch.int32), (size, size))
    return rast.mask[0].flip(0).to(torch.float32)
