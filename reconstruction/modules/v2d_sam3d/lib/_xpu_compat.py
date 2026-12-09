# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Backend glue for sam-3d-objects on non-CUDA devices (Intel XPU, cpu).

Order matters, so this is split in two steps called from ``image_to_mesh``:

* :func:`prepare_backend` BEFORE ``sam3d_objects`` is imported: applies the per-stage backend
  override, forces ``ATTN_BACKEND=sdpa`` (flash-attn/xformers do not exist off CUDA) and
  registers the pure-torch spconv replacement in ``sys.modules``.
* :func:`finalize_backend` AFTER ``sam3d_objects`` is imported: rebinds the varlen attention
  helper, routes flow-matching noise through a CPU ``torch.Generator``, and applies the XPU
  GroupNorm workaround (``v2d.common.device.patch_group_norm``).

On CUDA with default settings both steps are no-ops, so the CUDA path is unchanged.
"""
from __future__ import annotations

import os
import warnings

import torch

from v2d.common.device import cpu_generator, patch_group_norm, requested_backend, resolve_backend

STAGE = "sam3d"
ENV_CPU_NOISE = "V2D_SAM3D_CPU_NOISE"

_noise_generator: torch.Generator | None = None
# Backends that lack flash-attn / spconv / CUDA rasterizers. Anything else is the native CUDA path.
NON_CUDA_BACKENDS = ("xpu", "cpu")


def is_non_cuda(backend: str) -> bool:
    return backend in NON_CUDA_BACKENDS


def stage_backend() -> str:
    """Backend for the sam3d stage (``V2D_DEVICE_SAM3D`` overrides ``V2D_DEVICE``)."""
    return resolve_backend(STAGE)


def prepare_backend() -> str:
    backend = stage_backend()
    # Upstream device helpers (patched sam3d_objects) only look at V2D_DEVICE.
    if requested_backend(STAGE) != "auto":
        os.environ["V2D_DEVICE"] = requested_backend(STAGE)
    if not is_non_cuda(backend):
        return backend
    os.environ["ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
    from v2d.sam3d.lib import _xpu_spconv

    _xpu_spconv.install()
    return backend


def cpu_noise_enabled(backend: str) -> bool:
    flag = os.environ.get(ENV_CPU_NOISE)
    if flag is not None:
        return flag not in ("", "0", "false", "False")
    return is_non_cuda(backend)


def seed_noise(seed: int | None) -> None:
    """Reset the CPU noise generator for one run (``None`` -> torch's global CPU generator)."""
    global _noise_generator
    _noise_generator = cpu_generator(seed) if seed is not None else None


def _install_cpu_noise() -> None:
    from sam3d_objects.model.backbone.generator.flow_matching.model import FlowMatching

    def _generate_noise_tensor(self, x_shape, x_device):
        gen = _noise_generator if _noise_generator is not None else torch.default_generator
        return torch.randn(x_shape, generator=gen, device="cpu").to(x_device)

    FlowMatching._generate_noise_tensor = _generate_noise_tensor


def finalize_backend(backend: str) -> None:
    if is_non_cuda(backend):
        from v2d.sam3d.lib import _xpu_attention

        _xpu_attention.install()
        # SparseGroupNorm (SLAT mesh decoder) hits the torch 2.15+xpu F.group_norm segfault.
        patch_group_norm()
    if cpu_noise_enabled(backend):
        _install_cpu_noise()


def drop_unsupported_options(
    backend: str,
    with_mesh_postprocess: bool,
    with_texture_baking: bool,
    with_layout_postprocess: bool,
    use_vertex_color: bool,
) -> tuple[bool, bool, bool, bool]:
    """Disable outputs that need a CUDA rasterizer / gaussian renderer, with a loud warning.

    Mesh post-processing (``utils3d`` RastContext hole filling), texture baking (gsplat
    multiview rendering + UV rasterization) and GS layout optimisation (gsplat) have no
    non-CUDA implementation yet. The mesh itself is unaffected; colours fall back to
    per-vertex colours.
    """
    if not is_non_cuda(backend):
        return with_mesh_postprocess, with_texture_baking, with_layout_postprocess, use_vertex_color
    dropped = [
        name
        for name, on in (
            ("with_mesh_postprocess", with_mesh_postprocess),
            ("with_texture_baking", with_texture_baking),
            ("with_layout_postprocess", with_layout_postprocess),
        )
        if on
    ]
    if dropped:
        warnings.warn(
            f"sam3d on backend {backend!r}: {', '.join(dropped)} need a CUDA rasterizer/gaussian renderer "
            "and are disabled; the mesh keeps per-vertex colours",
            stacklevel=2,
        )
        print(f"WARNING: sam3d ({backend}): ignoring {', '.join(dropped)} (CUDA-only); using vertex colours")
    if with_texture_baking:
        use_vertex_color = True
    return False, False, False, use_vertex_color
