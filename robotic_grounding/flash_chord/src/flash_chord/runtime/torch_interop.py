# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared zero-copy array views between Warp and PyTorch (torch.xpu or CUDA)."""

from __future__ import annotations

import math

import torch
import warp as wp


def torch_device_for(device: wp.context.Device | str) -> torch.device:
    """Map a Warp device to the matching torch device.

    SYCL devices map to ``xpu:N``. Warp builds without SYCL support (the PyPI release) only expose
    CPU and CUDA devices, so SYCL resolution requires the Intel Warp build.
    """
    wp_device = wp.get_device(device)
    if wp_device.is_cuda:
        return torch.device("cuda", wp_device.ordinal)
    if wp_device.is_cpu:
        return torch.device("cpu")
    if getattr(wp_device, "is_sycl", False):
        return torch.device("xpu", wp_device.ordinal)
    raise ValueError(f"no torch device mapping for Warp device {wp_device}")


def to_torch(array: wp.array, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    """Return a zero-copy torch view of a contiguous Warp array."""
    if not array.is_contiguous:
        raise ValueError("torch interop requires a contiguous Warp array")
    view = array
    if shape is not None:
        if math.prod(shape) != array.size:
            raise ValueError(f"requested shape {shape} has {math.prod(shape)} elements; array has {array.size}")
        view = array.reshape(shape)
    return wp.to_torch(view)


def from_torch(tensor: torch.Tensor, dtype=None) -> wp.array:
    """Return a zero-copy Warp view of a contiguous torch tensor."""
    return wp.from_torch(tensor.detach().contiguous(), dtype=dtype)
