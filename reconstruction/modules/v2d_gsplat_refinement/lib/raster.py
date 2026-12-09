# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rasterizer dispatch for the gsplat refinement: CUDA kernels or pure torch.

``rasterization`` and ``rasterization_2dgs`` are drop-in replacements for the functions of the same
name in ``gsplat.rendering`` (the subset of the signature used by this module; the 2DGS function
returns the same 7-tuple).

``V2D_GSPLAT_IMPL`` selects the implementation:

* ``auto`` (default): gsplat kernels on the cuda backend, and on xpu when the Intel gsplat fork's SYCL
  backend is built (``gsplat.BACKEND == "sycl"``); the torch rasterizer otherwise (cpu, or xpu without the fork).
* ``torch``: the torch rasterizer on any backend (also used to test it against the gsplat kernels).
* ``gsplat``: gsplat kernels; raises ``UnsupportedBackendError`` when they are not available.

On xpu the gsplat kernels come from the Intel fork (``isl-org/gsplat``, ``sycl_code_integration``), which
exposes the same ``rasterization``/``rasterization_2dgs`` API. The fork has no packed 2DGS, so 2DGS on xpu
runs with ``packed=False``.

Why not gsplat's own torch reference (``gsplat/cuda/_torch_impl.py``)? In gsplat 1.4.0 its
``_rasterize_to_pixels`` still calls the CUDA kernel ``rasterize_to_indices_in_range`` and needs
``nerfacc``, ``_isect_tiles`` is a python double loop over cameras and Gaussians, and
``rasterization_2dgs`` hard-codes a CUDA device for its densify buffer. Only the projection helpers are usable
(``_quat_scale_to_covar_preci``, ``_fully_fused_projection``, ``_spherical_harmonics``,
``_quat_scale_to_matrix``); tile binning and alpha compositing are implemented here.

The torch rasterizer follows the CUDA kernel semantics (16x16 tiles, depth-sorted per tile,
``alpha = min(0.999, opacity * exp(-sigma))``, skip ``alpha < 1/255``, stop at transmittance
``< 1e-4``) and is differentiable through autograd w.r.t. means, quats, scales, opacities, colors
(not the intrinsics, like the CUDA version). Not supported on the torch path: distributed,
``sparse_grad``/``absgrad`` (ignored), fisheye/ortho cameras, ``covars`` input, 2DGS ``distloss``
and median depth (distortion and median maps are returned as zeros).
"""
from __future__ import annotations

import math
import os
import warnings
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from v2d.common.device import UnsupportedBackendError, resolve_backend

ENV_IMPL = "V2D_GSPLAT_IMPL"
ENV_CHECKPOINT = "V2D_GSPLAT_CHECKPOINT"
ENV_CHECKPOINT_ISECTS = "V2D_GSPLAT_CHECKPOINT_ISECTS"
ENV_CHUNK = "V2D_GSPLAT_CHUNK"

_ALPHA_MIN = 1.0 / 255.0
_ALPHA_MAX = 0.999
_T_MIN = 1e-4


def _gsplat_sycl_available() -> bool:
    """True when the Intel gsplat fork's SYCL kernels are importable (``gsplat.BACKEND == "sycl"``)."""
    try:
        import gsplat
        from gsplat.sycl._backend import _C  # noqa: F401  (compiled SYCL extension)
    except ImportError:
        return False
    return getattr(gsplat, "BACKEND", "") == "sycl"


def _gsplat_kernels_backend() -> bool:
    """True when gsplat kernels can run on the selected backend: cuda, or xpu with the Intel fork's SYCL build."""
    backend = resolve_backend()
    if backend == "xpu":
        return _gsplat_sycl_available()
    return backend != "cpu"


def gsplat_impl() -> str:
    """``"gsplat"`` (CUDA kernels) or ``"torch"`` (pure-torch rasterizer)."""
    value = os.environ.get(ENV_IMPL, "auto").strip().lower() or "auto"
    if value not in ("auto", "gsplat", "torch"):
        raise ValueError(f"Invalid {ENV_IMPL}={value!r}; expected auto, torch or gsplat")
    if value == "torch":
        return "torch"
    if _gsplat_kernels_backend():
        return "gsplat"
    if value == "auto":
        return "torch"
    raise UnsupportedBackendError(
        f"{ENV_IMPL}=gsplat needs the gsplat kernels (CUDA, or XPU with the Intel gsplat fork's SYCL build), "
        f"but the backend is {resolve_backend()!r}. Run on a CUDA host or an XPU image with the fork, or use "
        f"{ENV_IMPL}=torch."
    )


# ---------------------------------------------------------------------------
# Size caps for the torch path
# ---------------------------------------------------------------------------

ENV_MAX_PIXELS = "V2D_GSPLAT_MAX_PIXELS"
ENV_MAX_GAUSSIANS = "V2D_GSPLAT_MAX_GAUSSIANS"
DEFAULT_MAX_PIXELS = 1280 * 720
DEFAULT_MAX_GAUSSIANS = 60000


def cap_train_resolution_scale(width: int, height: int, scale: float) -> float:
    """Lower ``scale`` so ``width * height * scale**2`` stays within ``V2D_GSPLAT_MAX_PIXELS`` (default
    1280x720). Only active on the torch path; the CUDA kernels keep the requested scale."""
    if gsplat_impl() != "torch":
        return scale
    max_pixels = int(os.environ.get(ENV_MAX_PIXELS, DEFAULT_MAX_PIXELS))
    pixels = width * height * scale * scale
    if max_pixels <= 0 or pixels <= max_pixels:
        return scale
    capped = math.sqrt(max_pixels / float(width * height))
    warnings.warn(
        f"gsplat torch rasterizer: capping train_resolution_scale {scale:.3f} -> {capped:.3f} "
        f"({width}x{height} would render {pixels / 1e6:.2f} MP; limit {max_pixels / 1e6:.2f} MP). "
        f"Override with {ENV_MAX_PIXELS}=<pixels> (0 disables).",
        stacklevel=2,
    )
    return capped


def cap_gaussian_count(requested: Optional[int], available: int, what: str) -> Optional[int]:
    """Gaussian count to use for ``what``: ``requested`` (``None`` = all ``available``) limited to
    ``V2D_GSPLAT_MAX_GAUSSIANS`` (default 60000) on the torch path. Returns ``None`` for "use as is"."""
    if gsplat_impl() != "torch":
        return requested
    limit = int(os.environ.get(ENV_MAX_GAUSSIANS, DEFAULT_MAX_GAUSSIANS))
    wanted = available if requested is None else requested
    if limit <= 0 or wanted <= limit:
        return requested
    warnings.warn(
        f"gsplat torch rasterizer: capping {what} Gaussians {wanted} -> {limit}. "
        f"Override with {ENV_MAX_GAUSSIANS}=<count> (0 disables).",
        stacklevel=2,
    )
    return limit


def warn_gaussian_count(count: int, what: str) -> None:
    """Warn (cannot be capped, e.g. one Gaussian per mesh face) when ``count`` exceeds the torch-path budget."""
    if gsplat_impl() != "torch":
        return
    limit = int(os.environ.get(ENV_MAX_GAUSSIANS, DEFAULT_MAX_GAUSSIANS))
    if 0 < limit < count:
        warnings.warn(
            f"gsplat torch rasterizer: {what} has {count} Gaussians (> {limit}); refinement will be slow and "
            f"memory hungry. Decimate the mesh or use a CUDA host.",
            stacklevel=2,
        )


# ---------------------------------------------------------------------------
# Public dispatchers
# ---------------------------------------------------------------------------

def rasterization(*args, **kwargs):
    """``gsplat.rendering.rasterization`` or its torch equivalent (see module docstring)."""
    if gsplat_impl() == "gsplat":
        from gsplat.rendering import rasterization as _cuda_rasterization

        if resolve_backend() == "xpu":
            # The Intel SYCL packed path renders batched cameras incorrectly
            # (only camera 0 matches the reference); unpacked is verified.
            if kwargs.get("packed", False):
                raise UnsupportedBackendError("packed=True is not correct in the Intel gsplat SYCL backend.")
            kwargs["packed"] = False
        return _cuda_rasterization(*args, **kwargs)
    return torch_rasterization(*args, **kwargs)


def rasterization_2dgs(*args, **kwargs):
    """``gsplat.rendering.rasterization_2dgs`` or its torch equivalent (see module docstring)."""
    if gsplat_impl() == "gsplat":
        try:
            from gsplat.rendering import rasterization_2dgs as _gsplat_rasterization_2dgs
        except ImportError as exc:
            raise RuntimeError(
                "refine_simple.py requires gsplat.rendering.rasterization_2dgs. "
                "Install/run in the gsplat refinement Docker image with gsplat>=1.4."
            ) from exc
        if resolve_backend() == "xpu":
            # The Intel fork has no packed 2DGS kernel; unpacked is the only supported mode.
            if kwargs.get("packed", False):
                raise UnsupportedBackendError("2DGS packed=True is not implemented in the Intel gsplat SYCL backend.")
            kwargs["packed"] = False
        return _gsplat_rasterization_2dgs(*args, **kwargs)
    return torch_rasterization_2dgs(*args, **kwargs)


# ---------------------------------------------------------------------------
# Tile binning
# ---------------------------------------------------------------------------

class _Bins:
    """Gaussian-to-tile intersections for all cameras, sorted by (tile, depth)."""

    def __init__(self, cam, gid, slot_gauss, counts, offsets, tile_w, tile_h, n_cams):
        self.cam = cam                  # [M] camera index of each visible (camera, Gaussian) pair
        self.gid = gid                  # [M] Gaussian index
        self.slot_gauss = slot_gauss    # [n_isects] index into the [M] arrays, sorted by tile then depth
        self.counts = counts            # [C*TH*TW] intersections per tile
        self.offsets = offsets          # [C*TH*TW] start of each tile in slot_gauss
        self.tile_w = tile_w
        self.tile_h = tile_h
        self.n_cams = n_cams


@torch.no_grad()
def _bin_tiles(means2d: Tensor, radii: Tensor, depths: Tensor, width: int, height: int, tile_size: int):
    """Vectorized replacement for gsplat's ``isect_tiles`` + ``isect_offset_encode`` (dense mode)."""
    if radii.dim() == 2:                                                # 2DGS projection: isotropic [C, N] radius
        radii = radii[..., None].expand(-1, -1, 2)
    C = radii.shape[0]
    tile_w = math.ceil(width / float(tile_size))
    tile_h = math.ceil(height / float(tile_size))
    device = radii.device

    visible = (radii > 0).all(dim=-1)                                   # radii is [C, N, 2] (x, y) in gsplat>=1.5
    cam, gid = visible.nonzero(as_tuple=True)                           # [M]
    M = cam.shape[0]
    if M == 0:
        return None
    m2 = means2d[cam, gid] / tile_size                                  # [M, 2]
    r = radii[cam, gid].to(m2.dtype) / tile_size                        # [M, 2]
    mins = torch.floor(m2 - r).to(torch.int64)
    maxs = torch.ceil(m2 + r).to(torch.int64)
    mins[:, 0].clamp_(0, tile_w)
    mins[:, 1].clamp_(0, tile_h)
    maxs[:, 0].clamp_(0, tile_w)
    maxs[:, 1].clamp_(0, tile_h)
    nx = (maxs[:, 0] - mins[:, 0]).clamp_(min=0)
    ny = (maxs[:, 1] - mins[:, 1]).clamp_(min=0)
    cnt = nx * ny
    total = int(cnt.sum().item())
    if total == 0:
        return None

    rep = torch.repeat_interleave(torch.arange(M, device=device), cnt)  # [n_isects]
    start = torch.cumsum(cnt, 0) - cnt
    k = torch.arange(total, device=device) - start[rep]
    wv = nx[rep]
    tx = mins[rep, 0] + k % wv
    ty = mins[rep, 1] + k // wv
    tile_id = cam[rep] * (tile_h * tile_w) + ty * tile_w + tx

    order = torch.argsort(depths[cam, gid])
    rank = torch.empty(M, dtype=torch.int64, device=device)
    rank[order] = torch.arange(M, device=device)
    key = tile_id * M + rank[rep]
    _, perm = torch.sort(key)
    tile_sorted = tile_id[perm]
    slot_gauss = rep[perm]

    n_tiles = C * tile_h * tile_w
    counts = torch.bincount(tile_sorted, minlength=n_tiles)
    offsets = torch.cumsum(counts, 0) - counts
    return _Bins(cam, gid, slot_gauss, counts, offsets, tile_w, tile_h, C)


# ---------------------------------------------------------------------------
# Alpha compositing
# ---------------------------------------------------------------------------

SigmaFn = Callable[..., Tensor]


def _checkpoint_enabled(n_isects: int) -> bool:
    """Recompute the compositing chunks in backward instead of storing them.

    Stored activations cost ~16 KB per Gaussian-tile intersection (about 3 GB at 200k intersections,
    and the refinement loops keep a whole mini-batch of renders alive until ``backward``);
    checkpointing cuts that to ~1/20 for ~1.6x the time. ``V2D_GSPLAT_CHECKPOINT=0|1|auto``
    (default auto: on above ``V2D_GSPLAT_CHECKPOINT_ISECTS`` intersections, default 100000).
    """
    if not torch.is_grad_enabled():
        return False
    mode = os.environ.get(ENV_CHECKPOINT, "auto").strip().lower() or "auto"
    if mode == "auto":
        return n_isects > int(os.environ.get(ENV_CHECKPOINT_ISECTS, "100000"))
    return mode not in ("0", "false")


def _composite(
    bins: _Bins,
    colors_v: Tensor,       # [M, D] per visible pair
    opac_v: Tensor,         # [M]
    sigma_fn: SigmaFn,      # (px [T,P], py [T,P], *params [T,B,...]) -> sigma [T,P,B]
    params_v: tuple,        # tensors [M, ...] gathered per slot and passed to sigma_fn
    backgrounds: Optional[Tensor],   # [C, D]
    width: int,
    height: int,
    tile_size: int,
    chunk: int,
):
    """Front-to-back compositing, ``chunk`` Gaussians per tile at a time, for all tiles in parallel."""
    device = colors_v.device
    dtype = colors_v.dtype
    C, tile_w, tile_h = bins.n_cams, bins.tile_w, bins.tile_h
    n_tiles = C * tile_h * tile_w
    P = tile_size * tile_size
    D = colors_v.shape[-1]
    n_isects = bins.slot_gauss.shape[0]

    lin = torch.arange(P, device=device)
    px_local = (lin % tile_size).to(dtype)
    py_local = (lin // tile_size).to(dtype)
    slots_ar = torch.arange(chunk, device=device)
    use_ckpt = _checkpoint_enabled(n_isects)

    def step(T_in, gidx, slot_valid, px, py, colors_v, opac_v, *params_v):
        gathered = [p[gidx] for p in params_v]                          # [T, B, ...]
        sigma = sigma_fn(px, py, *gathered)                              # [T, P, B]
        opac = opac_v[gidx]                                              # [T, B]
        alpha = torch.clamp_max(opac[:, None, :] * torch.exp(-sigma), _ALPHA_MAX)
        ok = slot_valid[:, None, :] & (sigma >= 0) & (alpha >= _ALPHA_MIN)
        alpha = torch.where(ok, alpha, torch.zeros_like(alpha))
        one_minus = 1.0 - alpha
        cum = torch.cumprod(one_minus, dim=-1)                           # inclusive
        include = (alpha > 0) & (T_in[..., None] * cum >= _T_MIN)
        t_excl = T_in[..., None] * torch.cat([torch.ones_like(cum[..., :1]), cum[..., :-1]], dim=-1)
        w = torch.where(include, alpha * t_excl, torch.zeros_like(alpha))
        contrib = torch.bmm(w, colors_v[gidx])                           # [T, P, D]
        T_out = T_in * torch.prod(torch.where(include, one_minus, torch.ones_like(one_minus)), dim=-1)
        return contrib, T_out

    acc = torch.zeros(n_tiles, P, D, device=device, dtype=dtype)
    Tt = torch.ones(n_tiles, P, device=device, dtype=dtype)
    active = (bins.counts > 0).nonzero(as_tuple=True)[0]
    base = 0
    while active.numel() > 0:
        act_counts = bins.counts[active]
        slots = base + slots_ar                                          # [B]
        pos = (bins.offsets[active][:, None] + slots[None, :]).clamp_(max=n_isects - 1)
        slot_valid = slots[None, :] < act_counts[:, None]                # [T, B]
        gidx = bins.slot_gauss[pos]                                      # [T, B]
        tile_in_cam = active % (tile_h * tile_w)
        tx = (tile_in_cam % tile_w).to(dtype)
        ty = (tile_in_cam // tile_w).to(dtype)
        px = tx[:, None] * tile_size + px_local[None, :] + 0.5           # [T, P]
        py = ty[:, None] * tile_size + py_local[None, :] + 0.5

        T_in = Tt[active]
        args = (T_in, gidx, slot_valid, px, py, colors_v, opac_v, *params_v)
        if use_ckpt:
            contrib, T_out = checkpoint(step, *args, use_reentrant=False)
        else:
            contrib, T_out = step(*args)
        acc = acc.index_add(0, active, contrib)
        Tt = Tt.index_copy(0, active, T_out)

        base += chunk
        keep = (act_counts > base) & (T_out.detach().amax(dim=1) >= _T_MIN)
        active = active[keep]

    alpha_t = 1.0 - Tt                                                   # [n_tiles, P]
    colors_t = acc
    if backgrounds is not None:
        cam_of_tile = torch.arange(n_tiles, device=device) // (tile_h * tile_w)
        colors_t = colors_t + Tt[..., None] * backgrounds[cam_of_tile][:, None, :]

    def untile(x):
        ch = x.shape[-1]
        x = x.reshape(C, tile_h, tile_w, tile_size, tile_size, ch).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(C, tile_h * tile_size, tile_w * tile_size, ch)[:, :height, :width].contiguous()

    return untile(colors_t), untile(alpha_t[..., None])


def _empty_render(C, D, width, height, backgrounds, device, dtype):
    colors = torch.zeros(C, height, width, D, device=device, dtype=dtype)
    if backgrounds is not None:
        colors = colors + backgrounds[:, None, None, :]
    return colors, torch.zeros(C, height, width, 1, device=device, dtype=dtype)


def _chunk_size() -> int:
    return max(1, int(os.environ.get(ENV_CHUNK, "16")))


# ---------------------------------------------------------------------------
# 3DGS
# ---------------------------------------------------------------------------

def _sigma_3dgs(px, py, means2d, conics):
    dx = px[:, :, None] - means2d[:, None, :, 0]
    dy = py[:, :, None] - means2d[:, None, :, 1]
    c = conics[:, None, :, :]
    return 0.5 * (c[..., 0] * dx * dx + c[..., 2] * dy * dy) + c[..., 1] * dx * dy


def _prepare_colors(colors, sh_degree, means, viewmats, radii, C, N):
    if sh_degree is None:
        assert (colors.dim() == 2 and colors.shape[0] == N) or (colors.dim() == 3 and colors.shape[:2] == (C, N)), \
            colors.shape
        return colors if colors.dim() == 3 else colors.expand(C, -1, -1)
    from gsplat._torch_impl import _spherical_harmonics

    assert (sh_degree + 1) ** 2 <= colors.shape[-2], colors.shape
    camtoworlds = torch.inverse(viewmats)
    dirs = means[None, :, :] - camtoworlds[:, None, :3, 3]
    shs = colors.expand(C, -1, -1, -1) if colors.dim() == 3 else colors
    out = _spherical_harmonics(sh_degree, dirs, shs)
    return torch.clamp_min(out + 0.5, 0.0)


def _apply_render_mode(render_mode, colors, depths, backgrounds, C):
    """Append depth channels like ``gsplat.rendering._rasterization``."""
    if render_mode in ("RGB+D", "RGB+ED"):
        colors = torch.cat((colors, depths[..., None]), dim=-1)
        if backgrounds is not None:
            backgrounds = torch.cat([backgrounds, backgrounds.new_zeros(C, 1)], dim=-1)
    elif render_mode in ("D", "ED"):
        colors = depths[..., None]
        if backgrounds is not None:
            backgrounds = backgrounds.new_zeros(C, 1)
    return colors, backgrounds


def torch_rasterization(
    means: Tensor,          # [N, 3]
    quats: Tensor,          # [N, 4]
    scales: Tensor,         # [N, 3]
    opacities: Tensor,      # [N]
    colors: Tensor,         # [(C,) N, D] or [(C,) N, K, 3]
    viewmats: Tensor,       # [C, 4, 4]
    Ks: Tensor,             # [C, 3, 3]
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: Optional[int] = None,
    packed: bool = True,                  # ignored: always dense
    tile_size: int = 16,
    backgrounds: Optional[Tensor] = None,
    render_mode: str = "RGB",
    sparse_grad: bool = False,            # ignored
    absgrad: bool = False,                # ignored
    rasterize_mode: str = "classic",
    channel_chunk: int = 32,              # ignored: channels are composited with a matmul
    distributed: bool = False,
    camera_model: str = "pinhole",
    covars: Optional[Tensor] = None,
):
    """Pure-torch 3D Gaussian rasterizer with the call convention of ``gsplat.rendering.rasterization``."""
    from gsplat._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci

    if distributed:
        raise NotImplementedError("distributed rasterization is not supported by the torch rasterizer")
    if camera_model != "pinhole":
        raise NotImplementedError(f"camera_model={camera_model!r} is not supported by the torch rasterizer")
    if covars is not None:
        raise NotImplementedError("covars input is not supported by the torch rasterizer")
    assert render_mode in ("RGB", "D", "ED", "RGB+D", "RGB+ED"), render_mode
    N = means.shape[0]
    C = viewmats.shape[0]
    assert means.shape == (N, 3) and quats.shape == (N, 4) and scales.shape == (N, 3), (means.shape,)
    assert opacities.shape == (N,) and viewmats.shape == (C, 4, 4) and Ks.shape == (C, 3, 3)

    covars_w, _ = _quat_scale_to_covar_preci(quats, scales, True, False, triu=False)
    radii, means2d, depths, conics, compensations = _fully_fused_projection(
        means, covars_w, viewmats, Ks, width, height,
        eps2d=eps2d, near_plane=near_plane, far_plane=far_plane,
        calc_compensations=(rasterize_mode == "antialiased"),
    )
    if radius_clip > 0:
        radii = torch.where(radii > radius_clip, radii, torch.zeros_like(radii))
    opacities_c = opacities.repeat(C, 1)                                  # [C, N]
    if compensations is not None:
        opacities_c = opacities_c * compensations

    colors_c = _prepare_colors(colors, sh_degree, means, viewmats, radii, C, N)
    colors_c, backgrounds = _apply_render_mode(render_mode, colors_c, depths, backgrounds, C)

    bins = _bin_tiles(means2d.detach(), radii, depths.detach(), width, height, tile_size)
    if bins is None:
        render_colors, render_alphas = _empty_render(
            C, colors_c.shape[-1], width, height, backgrounds, means.device, means.dtype)
    else:
        render_colors, render_alphas = _composite(
            bins,
            colors_c[bins.cam, bins.gid],
            opacities_c[bins.cam, bins.gid],
            _sigma_3dgs,
            (means2d[bins.cam, bins.gid], conics[bins.cam, bins.gid]),
            backgrounds, width, height, tile_size, _chunk_size(),
        )
    if render_mode in ("ED", "RGB+ED"):
        render_colors = torch.cat(
            [render_colors[..., :-1], render_colors[..., -1:] / render_alphas.clamp(min=1e-10)], dim=-1)

    meta = {
        "radii": radii, "means2d": means2d, "depths": depths, "conics": conics, "opacities": opacities_c,
        "width": width, "height": height, "tile_size": tile_size, "n_cameras": C,
        "n_isects": 0 if bins is None else int(bins.slot_gauss.shape[0]),
    }
    return render_colors, render_alphas, meta


# ---------------------------------------------------------------------------
# 2DGS
# ---------------------------------------------------------------------------

def _projection_2dgs(means, quats, scales, viewmats, Ks, width, height, near_plane, far_plane, eps=1e-6):
    """Port of ``gsplat._torch_impl_2dgs._fully_fused_projection_2dgs`` made autograd/device safe
    (no in-place edits of views, no host scalars, guarded divisions and square roots)."""
    from gsplat._torch_impl import _quat_scale_to_matrix

    R_cw = viewmats[:, :3, :3]
    t_cw = viewmats[:, :3, 3]
    means_c = torch.einsum("cij,nj->cni", R_cw, means) + t_cw[:, None, :]            # [C, N, 3]
    RS_wl = _quat_scale_to_matrix(quats, scales)
    RS_cl = torch.einsum("cij,njk->cnik", R_cw, RS_wl)                               # [C, N, 3, 3]

    normals = RS_cl[..., 2]
    cos = -(normals * means_c).sum(dim=-1, keepdim=True)
    normals = normals * torch.where(cos > 0, torch.ones_like(cos), -torch.ones_like(cos))

    T_cl = torch.cat([RS_cl[..., :2], means_c[..., None]], dim=-1)
    T_sl = torch.einsum("cij,cnjk->cnik", Ks[:, :3, :3], T_cl)
    M = torch.transpose(T_sl, -1, -2)                                                # [C, N, 3, 3]

    test = torch.tensor([1.0, 1.0, -1.0], device=means.device, dtype=means.dtype).reshape(1, 1, 3)
    d = (M[..., 2] * M[..., 2] * test).sum(dim=-1, keepdim=True)
    valid = torch.abs(d) > eps
    d_safe = torch.where(valid, d, torch.ones_like(d))
    f = torch.where(valid, test / d_safe, torch.zeros_like(test)).unsqueeze(-1)       # [C, N, 3, 1]
    means2d = (M[..., :2] * M[..., 2:3] * f).sum(dim=-2)
    extents = torch.sqrt((means2d ** 2 - (M[..., :2] * M[..., :2] * f).sum(dim=-2)).clamp_min(1e-12))

    depths = means_c[..., 2]
    # The pixel low-pass filter (sigma_2d = 2 |pixel - mean|^2) keeps alpha above 1/255 out to
    # sqrt(ln 255) = 2.35 px even for a surfel whose 3-sigma extent is tiny (edge-on), so never use less.
    radius = torch.clamp_min(torch.ceil(3.0 * torch.max(extents, dim=-1).values), 3.0).detach()
    ok = valid.squeeze(-1) & (depths > near_plane) & (depths < far_plane)
    radius = torch.where(ok, radius, torch.zeros_like(radius))
    inside = (
        (means2d[..., 0] + radius > 0) & (means2d[..., 0] - radius < width)
        & (means2d[..., 1] + radius > 0) & (means2d[..., 1] - radius < height)
    )
    radius = torch.where(inside, radius, torch.zeros_like(radius))
    return radius.int(), means2d, depths, M, normals


def _sigma_2dgs(px, py, means2d, M):
    """sigma = 0.5 * min(|ray-splat intersection (u, v)|^2, 2 * |pixel - mean|^2) per pixel and Gaussian.

    ``cross(h_u, h_v)`` with ``h_u = px R2 - R0`` and ``h_v = py R2 - R1`` (R_k = rows of T_sl) is affine in (px, py)
    (the ``px * py`` term is ``M2 x M2 = 0``), so it is evaluated as ``c0 + px c1 + py c2`` and the
    [T, P, B, 3] temporaries of the reference implementation are avoided.
    """
    # M = T_sl^T, so the rows of T_sl (pixel-homogeneous images of the surfel axes) are M[..., :, k].
    # NB gsplat's torch ``accumulate_2dgs`` reads M[..., k, :] instead, which is the transpose.
    a_u, a_v, b = -M[..., :, 0], -M[..., :, 1], M[..., :, 2]                          # [T, B, 3]
    c0 = torch.cross(a_u, a_v, dim=-1)
    c1 = torch.cross(b, a_v, dim=-1)
    c2 = torch.cross(a_u, b, dim=-1)
    pxe, pye = px[:, :, None], py[:, :, None]

    def comp(k):
        return c0[:, None, :, k] + pxe * c1[:, None, :, k] + pye * c2[:, None, :, k]   # [T, P, B]

    tz = comp(2)
    good = tz.abs() > 1e-12
    tz_safe = torch.where(good, tz, torch.ones_like(tz))
    us = comp(0) / tz_safe
    vs = comp(1) / tz_safe
    sigma_3d = us * us + vs * vs
    dx = pxe - means2d[:, None, :, 0]
    dy = pye - means2d[:, None, :, 1]
    sigma_2d = 2.0 * (dx * dx + dy * dy)
    sigma = 0.5 * torch.minimum(sigma_3d, sigma_2d)
    return torch.where(good, sigma, torch.full_like(sigma, -1.0))                     # -1 -> skipped


def torch_rasterization_2dgs(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    colors: Tensor,
    viewmats: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: Optional[int] = None,
    packed: bool = False,
    tile_size: int = 16,
    backgrounds: Optional[Tensor] = None,
    render_mode: str = "RGB",
    sparse_grad: bool = False,
    absgrad: bool = False,
    distloss: bool = False,
    depth_mode: str = "expected",
):
    """Pure-torch 2D Gaussian (surfel) rasterizer with the return convention of
    ``gsplat.rendering.rasterization_2dgs``: ``(colors, alphas, normals, normals_from_depth,
    distort, median_depth, meta)``. ``distloss`` and ``depth_mode="median"`` are not supported; the
    distortion and median maps are zeros."""
    if distloss or depth_mode != "expected":
        raise NotImplementedError("distloss / median depth are CUDA-only (the torch 2DGS rasterizer lacks them)")
    assert render_mode in ("RGB", "D", "ED", "RGB+D", "RGB+ED"), render_mode
    N = means.shape[0]
    C = viewmats.shape[0]
    assert means.shape == (N, 3) and quats.shape == (N, 4) and scales.shape == (N, 3)
    assert opacities.shape == (N,) and viewmats.shape == (C, 4, 4) and Ks.shape == (C, 3, 3)

    radii, means2d, depths, ray_transforms, normals = _projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height, near_plane, far_plane)
    if radius_clip > 0:
        radii = torch.where(radii > radius_clip, radii, torch.zeros_like(radii))
    opacities_c = opacities.repeat(C, 1)

    colors_c = _prepare_colors(colors, sh_degree, means, viewmats, radii, C, N)
    colors_c, backgrounds = _apply_render_mode(render_mode, colors_c, depths, backgrounds, C)
    D = colors_c.shape[-1]

    bins = _bin_tiles(means2d.detach(), radii, depths.detach(), width, height, tile_size)
    if bins is None:
        render_colors, render_alphas = _empty_render(C, D, width, height, backgrounds, means.device, means.dtype)
        render_normals = torch.zeros(C, height, width, 3, device=means.device, dtype=means.dtype)
    else:
        feats = torch.cat([colors_c, normals], dim=-1)                      # normals composited as 3 extra channels
        bg = None if backgrounds is None else torch.cat([backgrounds, backgrounds.new_zeros(C, 3)], dim=-1)
        out, render_alphas = _composite(
            bins,
            feats[bins.cam, bins.gid],
            opacities_c[bins.cam, bins.gid],
            _sigma_2dgs,
            (means2d[bins.cam, bins.gid], ray_transforms[bins.cam, bins.gid]),
            bg, width, height, tile_size, _chunk_size(),
        )
        render_colors, render_normals = out[..., :D], out[..., D:]
    if render_mode in ("ED", "RGB+ED"):
        render_colors = torch.cat(
            [render_colors[..., :-1], render_colors[..., -1:] / render_alphas.clamp(min=1e-10)], dim=-1)

    normals_from_depth = None
    if render_mode in ("RGB+ED", "RGB+D"):
        from gsplat.utils import depth_to_normal

        normals_from_depth = depth_to_normal(render_colors[..., -1:], torch.linalg.inv(viewmats), Ks).squeeze(0)

    render_normals = render_normals @ torch.linalg.inv(viewmats)[0, :3, :3].T
    zeros = torch.zeros(C, height, width, 1, device=means.device, dtype=means.dtype)
    meta = {
        "radii": radii, "means2d": means2d, "depths": depths, "ray_transforms": ray_transforms,
        "opacities": opacities_c, "normals": normals, "width": width, "height": height,
        "tile_size": tile_size, "n_cameras": C,
        "n_isects": 0 if bins is None else int(bins.slot_gauss.shape[0]),
    }
    return render_colors, render_alphas, render_normals, normals_from_depth, zeros, zeros, meta
