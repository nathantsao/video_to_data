# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Pure-torch stand-in for the parts of ``spconv.pytorch`` that sam-3d-objects uses.

spconv (cumm-cu124) is CUDA-only. sam-3d-objects reaches it through
``sam3d_objects.model.backbone.tdfy_dit.modules.sparse`` (``SparseConvTensor`` as the sparse
tensor payload and ``SubMConv3d`` for every convolution on the mesh path: stride-1 convs in
the structured-latent flow and in the mesh decoder). This module reimplements them with
gather + matmul so they run on any torch device (xpu, cpu, cuda):

* ``SparseConvTensor``: same attribute surface the upstream ``SparseTensor`` wrapper touches
  (``features``/``indices``/``spatial_shape``/``batch_size``/``indice_dict``/``dense()`` ...).
* ``SubMConv3d``: submanifold conv. Output sites == input sites. A neighbour table
  ``[N, K]`` is built once per ``indice_key`` with sorted-key ``searchsorted`` lookups, features
  are gathered into ``[N, K*C_in]`` and multiplied with the weight in row chunks, so peak memory
  is bounded.
* Strided ``SparseConv3d`` and ``SparseInverseConv3d`` are NOT implemented (they are not on the
  mesh path); they raise ``NotImplementedError`` rather than silently approximating.

Weight layout and convention match spconv 2.x so checkpoints load unchanged: ``weight`` has
shape ``[C_out, k, k, k, C_in]`` (KRSC) and the op is cross-correlation, i.e.
``out[p] = sum_o W[o] @ in[p + (o - k//2) * dilation]`` over kernel offsets ``o`` in
``(kx, ky, kz)`` lexicographic order. This equals ``F.conv3d`` with weight
``W.permute(0, 4, 1, 2, 3)`` sampled at the active sites (validated in
``lib/tests/test_xpu_spconv.py``).
"""
from __future__ import annotations

import itertools
import math
import sys
import types
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F

# Rows of the [N, K*C_in] gather matrix processed at once (elements, not rows).
_GATHER_BUDGET = 1 << 26


class ConvAlgo(Enum):
    Native = 0
    MaskImplicitGemm = 1
    MaskSplitImplicitGemm = 2


class SparseConvTensor:
    """Minimal ``spconv.pytorch.SparseConvTensor`` (attribute-compatible with its use here)."""

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape,
        batch_size: int,
        grid=None,
        voxel_num=None,
        indice_dict: dict | None = None,
        benchmark: bool = False,
        permanent_thrust_allocator: bool = False,
        enable_timer: bool = False,
        force_algo=None,
    ):
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = benchmark
        self.benchmark_record: dict = {}
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = force_algo
        self.int8_scale = None

    @property
    def features(self) -> torch.Tensor:
        return self._features

    @features.setter
    def features(self, value: torch.Tensor) -> None:
        self._features = value

    def replace_feature(self, feature: torch.Tensor) -> "SparseConvTensor":
        new = SparseConvTensor(
            feature,
            self.indices,
            self.spatial_shape,
            self.batch_size,
            self.grid,
            self.voxel_num,
            self.indice_dict,
            self.benchmark,
            force_algo=self.force_algo,
        )
        return new

    @property
    def spatial_size(self) -> int:
        return int(math.prod(self.spatial_shape))

    def dense(self, channels_first: bool = True) -> torch.Tensor:
        feats = self.features
        out = feats.new_zeros([self.batch_size, *self.spatial_shape, feats.shape[1]])
        idx = self.indices.long()
        out[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = feats
        if channels_first:
            return out.permute(0, 4, 1, 2, 3).contiguous()
        return out


def _encode(indices: torch.Tensor, dims: list[int]) -> torch.Tensor:
    """Linear int64 key of (b, x, y, z)."""
    i = indices.long()
    return ((i[:, 0] * dims[0] + i[:, 1]) * dims[1] + i[:, 2]) * dims[2] + i[:, 3]


def build_subm_neighbors(indices: torch.Tensor, spatial_shape, kernel_size: int, dilation: int = 1):
    """Neighbour table for a submanifold conv.

    Returns ``[N, K]`` int64: row ``n``, column ``k`` holds the index of the active site at
    ``indices[n] + (offset_k - k//2) * dilation`` or ``N`` when there is none (callers pad the
    features with one zero row at index ``N``). ``K = kernel_size**3`` in ``(kx, ky, kz)``
    lexicographic order.
    """
    if kernel_size % 2 == 0:
        raise ValueError("submanifold convolution needs an odd kernel size")
    n = indices.shape[0]
    dims = [int(s) for s in spatial_shape]
    idx = indices.long()
    # A coordinate may legitimately sit outside the declared spatial shape on an exotic input;
    # keep the key space large enough that it never aliases.
    if n:
        dims = [max(d, int(idx[:, i + 1].max()) + 1) for i, d in enumerate(dims)]
    keys = _encode(idx, dims)
    sorted_keys, order = keys.sort()
    half = kernel_size // 2
    cols = []
    dims_t = torch.tensor(dims, device=indices.device, dtype=torch.long)
    for off in itertools.product(range(kernel_size), repeat=3):
        delta = torch.tensor([(o - half) * dilation for o in off], device=indices.device, dtype=torch.long)
        nb = idx[:, 1:] + delta
        inside = ((nb >= 0) & (nb < dims_t)).all(dim=1)
        nkeys = _encode(torch.cat([idx[:, :1], nb], dim=1), dims)
        pos = torch.searchsorted(sorted_keys, nkeys).clamp_(max=max(n - 1, 0))
        hit = inside & (sorted_keys[pos] == nkeys) if n else inside
        cols.append(torch.where(hit, order[pos], torch.full_like(pos, n)))
    return torch.stack(cols, dim=1)


class SubMConv3d(nn.Module):
    """Submanifold sparse 3D convolution (spconv 2.x ``SubMConv3d`` semantics)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        indice_key: str | None = None,
        algo=None,
        **_ignored,
    ):
        super().__init__()
        ks = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        if not isinstance(kernel_size, int) and len(set(kernel_size)) != 1:
            raise NotImplementedError("anisotropic kernels are not supported")
        dil = dilation if isinstance(dilation, int) else dilation[0]
        if groups != 1:
            raise NotImplementedError("grouped sparse conv is not supported")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = ks
        self.dilation = dil
        self.indice_key = indice_key
        self.weight = nn.Parameter(torch.empty(out_channels, ks, ks, ks, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Same scheme as spconv: kaiming_uniform(a=sqrt(5)) on the flattened weight.
        w2 = self.weight.view(self.out_channels, -1)
        nn.init.kaiming_uniform_(w2, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = w2.shape[1]
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def _neighbors(self, x: SparseConvTensor) -> torch.Tensor:
        key = (self.indice_key, self.kernel_size, self.dilation) if self.indice_key else None
        if key is not None:
            hit = x.indice_dict.get(key)
            if hit is not None:
                cached_indices, table = hit
                if cached_indices is x.indices or (
                    cached_indices.shape == x.indices.shape and torch.equal(cached_indices, x.indices)
                ):
                    return table
        table = build_subm_neighbors(x.indices, x.spatial_shape, self.kernel_size, self.dilation)
        if key is not None:
            x.indice_dict[key] = (x.indices, table)
        return table

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        feats = x.features
        n, c_in = feats.shape[0], feats.shape[1]
        if c_in != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {c_in}")
        k3 = self.kernel_size**3
        weight = self.weight.reshape(self.out_channels, k3 * c_in)
        bias = self.bias
        if not torch.is_autocast_enabled(feats.device.type) and weight.dtype != feats.dtype:
            weight = weight.to(feats.dtype)
            bias = bias.to(feats.dtype) if bias is not None else None
        if self.kernel_size == 1:
            out = F.linear(feats, weight, bias)
        else:
            table = self._neighbors(x)
            padded = torch.cat([feats, feats.new_zeros(1, c_in)], dim=0)
            rows = max(1, _GATHER_BUDGET // (k3 * c_in))
            chunks = []
            for start in range(0, n, rows):
                g = padded[table[start : start + rows]].reshape(-1, k3 * c_in)
                chunks.append(F.linear(g, weight, bias))
            out = torch.cat(chunks, dim=0) if chunks else feats.new_zeros(0, self.out_channels)
        new = SparseConvTensor(
            out,
            x.indices,
            x.spatial_shape,
            x.batch_size,
            x.grid,
            x.voxel_num,
            x.indice_dict,
            x.benchmark,
            force_algo=x.force_algo,
        )
        return new


class SparseConv3d(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "strided/padded SparseConv3d is not implemented in the pure-torch spconv shim "
            "(not used on the sam3d mesh path); use V2D_DEVICE_SAM3D=cuda or extend _xpu_spconv"
        )


class SparseInverseConv3d(SparseConv3d):
    pass


def install() -> types.ModuleType:
    """Register this module as ``spconv`` / ``spconv.pytorch`` in ``sys.modules``."""
    pkg = types.ModuleType("spconv")
    pkg.__path__ = []  # mark as package
    pytorch = types.ModuleType("spconv.pytorch")
    for name in ("ConvAlgo", "SparseConvTensor", "SubMConv3d", "SparseConv3d", "SparseInverseConv3d"):
        setattr(pytorch, name, globals()[name])
    pkg.pytorch = pytorch
    pkg.__v2d_shim__ = True
    sys.modules["spconv"] = pkg
    sys.modules["spconv.pytorch"] = pytorch
    return pytorch
