# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch depth-map filters used by FoundationPose (any device).

These replace the NVIDIA Warp kernels in ``FoundationPose/Utils.py`` (``erode_depth`` and
``bilateral_filter_depth``) on backends where Warp cannot run (Intel XPU, CPU tensors that must
stay on the accelerator). Semantics, including the in-bounds window handling, match the Warp
kernels; both filters treat depths outside ``[0.001, zfar)`` as invalid. The window is
``(2 * radius + 1) ** 2`` and is evaluated shift by shift, so peak memory stays a few image-sized
tensors regardless of ``radius``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_MIN_DEPTH = 0.001


def _shifted_windows(plane: torch.Tensor, radius: int, fill: float):
    """Yield ``(dy, dx, view)`` for every window offset; ``view`` is ``plane`` shifted by (dy, dx)."""
    height, width = plane.shape
    padded = F.pad(plane[None, None], (radius, radius, radius, radius), value=fill)[0, 0]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yield dy, dx, padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]


def depth_erode(
    depth: torch.Tensor,
    radius: int = 2,
    depth_diff_thres: float = 0.001,
    ratio_thres: float = 0.8,
    zfar: float = 100.0,
) -> torch.Tensor:
    """Zero out pixels whose window mostly disagrees with them (flying-pixel removal).

    A neighbour is "bad" when it is invalid or differs from the centre by more than
    ``depth_diff_thres``; the centre survives when ``bad / in_bounds <= ratio_thres``.
    ``depth`` is ``(H, W)`` float32.
    """
    depth = depth.to(torch.float32)
    ones = torch.ones_like(depth)
    bad = torch.zeros_like(depth)
    total = torch.zeros_like(depth)
    windows = zip(_shifted_windows(depth, radius, 0.0), _shifted_windows(ones, radius, 0.0))
    for (_, _, cur), (_, _, in_bounds) in windows:
        is_bad = (cur < _MIN_DEPTH) | (cur >= zfar) | ((cur - depth).abs() > depth_diff_thres)
        bad += (is_bad & (in_bounds > 0)).to(depth.dtype)
        total += in_bounds
    return torch.where(bad / total > ratio_thres, torch.zeros_like(depth), depth)


def depth_bilateral_filter(
    depth: torch.Tensor,
    radius: int = 2,
    zfar: float = 100.0,
    sigma_d: float = 2.0,
    sigma_r: float = 100000.0,
) -> torch.Tensor:
    """Edge-preserving smoothing that also fills invalid pixels from valid neighbours.

    Only neighbours within 1 cm of the window's mean valid depth contribute, weighted by
    spatial (``sigma_d`` pixels) and range (``sigma_r`` metres) Gaussians. Pixels with no valid
    neighbour become 0. ``depth`` is ``(H, W)`` float32.
    """
    depth = depth.to(torch.float32)
    count = torch.zeros_like(depth)
    total = torch.zeros_like(depth)
    for _, _, cur in _shifted_windows(depth, radius, 0.0):
        valid = (cur >= _MIN_DEPTH) & (cur < zfar)
        count += valid.to(depth.dtype)
        total += torch.where(valid, cur, torch.zeros_like(cur))
    mean = total / count.clamp(min=1.0)

    weight_sum = torch.zeros_like(depth)
    value_sum = torch.zeros_like(depth)
    for dy, dx, cur in _shifted_windows(depth, radius, 0.0):
        use = (cur >= _MIN_DEPTH) & (cur < zfar) & ((cur - mean).abs() < 0.01)
        weight = torch.exp(
            -float(dx * dx + dy * dy) / (2.0 * sigma_d * sigma_d)
            - (depth - cur) * (depth - cur) / (2.0 * sigma_r * sigma_r)
        )
        weight = torch.where(use, weight, torch.zeros_like(weight))
        weight_sum += weight
        value_sum += weight * cur
    ok = (weight_sum > 0) & (count > 0)
    return torch.where(ok, value_sum / weight_sum.clamp(min=1e-30), torch.zeros_like(depth))
