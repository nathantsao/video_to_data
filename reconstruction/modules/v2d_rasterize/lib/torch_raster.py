# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch triangle rasterizer (z-buffer, no gradients) that runs on any torch device.

Design
------
* Homogeneous rasterization (Olano & Greer): for a pixel ``p = (px, py, 1)`` in NDC the
  perspective-correct barycentrics of a clip-space triangle with vertex matrix
  ``M = [[x0 x1 x2], [y0 y1 y2], [w0 w1 w2]]`` are ``E = M^-1 p`` normalised to sum 1, and
  ``sum(E) = 1 / w``. This needs no explicit projection, so triangles crossing the near plane
  are handled exactly, and neither culling nor winding order matters (both sides are drawn,
  like nvdiffrast).
* Triangle-centric: each triangle gets a pixel bounding box (clipped against the near plane so
  the box stays finite), triangles are bucketed by power-of-two box size, and every bucket is
  evaluated as one dense ``(triangles, box_h, box_w)`` tensor in bounded-size chunks. Work is
  proportional to the covered area, not ``triangles x pixels``.
* The z-buffer is a ``scatter_reduce('amin')`` of ``z/w`` per pixel; the winning triangle id is
  then written for the fragments whose depth equals the buffer. Barycentrics are recomputed once
  for the winners, so ``(u, v)`` always belong to the stored triangle id even on depth ties.

The output layout matches nvdiffrast: ``(u, v, z/w, triangle_id + 1)``. Pixel centres follow the
usual convention (``x_ndc = (col + 0.5) * 2 / W - 1``, row 0 at ``y_ndc = -1``).
"""
from __future__ import annotations

import math

import torch

from v2d.rasterize.lib.rasterizer import TORCH_RASTER, Rasterization

_NEAR_TOL = 1e-3      # pixel slack on the bounding box
_W_EPS = 1e-6         # smallest w used when projecting bounding-box corners
_BARY_TOL = 1e-6      # inclusive edge test slack in barycentric units (keeps shared edges watertight)
_DEGENERATE = 1e-9    # relative determinant below which a triangle is dropped


class TorchRasterizer:
    """Chunked z-buffer rasterizer; see the module docstring.

    ``max_pairs`` bounds the number of (image, triangle) pairs set up at once and
    ``max_fragments`` the number of candidate pixels evaluated at once; both only trade
    memory for speed.
    """

    name = TORCH_RASTER

    def __init__(self, max_pairs: int = 1 << 22, max_fragments: int = 1 << 22) -> None:
        self.max_pairs = int(max_pairs)
        self.max_fragments = int(max_fragments)

    # ------------------------------------------------------------------ public API

    @torch.no_grad()
    def rasterize(
        self, pos_clip: torch.Tensor, faces: torch.Tensor, resolution: tuple[int, int]
    ) -> Rasterization:
        if pos_clip.ndim != 3 or pos_clip.shape[-1] != 4:
            raise ValueError(f"pos_clip must be (N, V, 4), got {tuple(pos_clip.shape)}")
        if faces.ndim != 2 or faces.shape[-1] != 3:
            raise ValueError(f"faces must be (F, 3), got {tuple(faces.shape)}")
        height, width = int(resolution[0]), int(resolution[1])
        pos_clip = pos_clip.to(torch.float32)
        faces = faces.to(torch.int64)
        n_img, n_faces = pos_clip.shape[0], faces.shape[0]
        device = pos_clip.device

        zbuf = torch.full((n_img * height * width,), math.inf, dtype=torch.float32, device=device)
        idbuf = torch.full((n_img * height * width,), -1, dtype=torch.int64, device=device)
        if n_img > 0 and n_faces > 0:
            imgs_per_chunk = max(1, self.max_pairs // n_faces)
            for i0 in range(0, n_img, imgs_per_chunk):
                clip = pos_clip[i0 : i0 + imgs_per_chunk]
                self._rasterize_chunk(clip, faces, height, width, i0, zbuf, idbuf)
        rast = self._finalize(pos_clip, faces, height, width, idbuf)
        return Rasterization(rast.reshape(n_img, height, width, 4))

    @torch.no_grad()
    def interpolate(
        self, attr: torch.Tensor, rasterization: Rasterization, faces: torch.Tensor
    ) -> torch.Tensor:
        rast = rasterization.rast
        n_img, height, width, _ = rast.shape
        out = torch.zeros((n_img, height, width, attr.shape[-1]), dtype=attr.dtype, device=attr.device)
        img, row, col = torch.nonzero(rast[..., 3] > 0, as_tuple=True)
        faces = faces.to(torch.int64)
        step = 1 << 21
        for s in range(0, img.shape[0], step):
            i, r, c = img[s : s + step], row[s : s + step], col[s : s + step]
            frag = rast[i, r, c]
            u, v = frag[:, 0:1], frag[:, 1:2]
            tri = faces[frag[:, 3].to(torch.int64) - 1]
            if attr.ndim == 2:
                a = attr[tri]
            else:
                a = attr[i[:, None], tri]
            out[i, r, c] = u * a[:, 0] + v * a[:, 1] + (1.0 - u - v) * a[:, 2]
        return out

    @torch.no_grad()
    def texture(self, tex: torch.Tensor, uv: torch.Tensor, filter_mode: str = "linear") -> torch.Tensor:
        if filter_mode not in ("linear", "nearest"):
            raise ValueError(f"filter_mode must be 'linear' or 'nearest', got {filter_mode!r}")
        n_tex, tex_h, tex_w, channels = tex.shape
        n_img, height, width, _ = uv.shape
        out = torch.empty((n_img, height, width, channels), dtype=tex.dtype, device=tex.device)
        per_image = max(1, (1 << 21) // (height * width))
        for i0 in range(0, n_img, per_image):
            uv_b = uv[i0 : i0 + per_image]
            nb = uv_b.shape[0]
            tex_b = tex[:1].expand(nb, -1, -1, -1) if n_tex == 1 else tex[i0 : i0 + nb]
            bidx = torch.arange(nb, device=uv.device)[:, None, None]
            fx = uv_b[..., 0] * tex_w - 0.5
            fy = uv_b[..., 1] * tex_h - 0.5
            if filter_mode == "nearest":
                x = torch.floor(fx + 0.5).to(torch.int64) % tex_w
                y = torch.floor(fy + 0.5).to(torch.int64) % tex_h
                out[i0 : i0 + nb] = tex_b[bidx, y, x]
                continue
            x0f, y0f = torch.floor(fx), torch.floor(fy)
            ax, ay = (fx - x0f)[..., None], (fy - y0f)[..., None]
            x0 = x0f.to(torch.int64) % tex_w
            y0 = y0f.to(torch.int64) % tex_h
            x1, y1 = (x0 + 1) % tex_w, (y0 + 1) % tex_h
            top = tex_b[bidx, y0, x0] * (1 - ax) + tex_b[bidx, y0, x1] * ax
            bottom = tex_b[bidx, y1, x0] * (1 - ax) + tex_b[bidx, y1, x1] * ax
            out[i0 : i0 + nb] = top * (1 - ay) + bottom * ay
        return out

    # --------------------------------------------------------------------- internals

    def _rasterize_chunk(
        self,
        clip: torch.Tensor,
        faces: torch.Tensor,
        height: int,
        width: int,
        img0: int,
        zbuf: torch.Tensor,
        idbuf: torch.Tensor,
    ) -> None:
        n_img = clip.shape[0]
        n_faces = faces.shape[0]
        tris = clip[:, faces]                                     # (n, F, 3, 4)
        x0, y0, x1, y1, live = _pixel_boxes(tris, height, width)  # each (n, F)
        pair = torch.nonzero(live.reshape(-1), as_tuple=True)[0]
        if pair.numel() == 0:
            return
        tris = tris.reshape(n_img * n_faces, 3, 4)[pair]
        x0, y0, x1, y1 = (t.reshape(-1)[pair] for t in (x0, y0, x1, y1))
        img = pair // n_faces + img0
        tid = pair % n_faces

        # Bucket by power-of-two box size so each bucket is one dense tensor.
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        lw = torch.ceil(torch.log2(bw.to(torch.float32))).to(torch.int64)
        lh = torch.ceil(torch.log2(bh.to(torch.float32))).to(torch.int64)
        cls = lw * 32 + lh
        order = torch.argsort(cls)
        classes, counts = torch.unique(cls[order], return_counts=True)
        start = 0
        for c, n in zip(classes.tolist(), counts.tolist()):
            sel = order[start : start + n]
            start += n
            kw, kh = 1 << (c // 32), 1 << (c % 32)
            step = max(1, self.max_fragments // (kw * kh))
            for s in range(0, n, step):
                b = sel[s : s + step]
                self._rasterize_bucket(
                    tris[b], x0[b], y0[b], x1[b], y1[b], img[b], tid[b], kw, kh, height, width, zbuf, idbuf
                )

    @staticmethod
    def _rasterize_bucket(
        tri, x0, y0, x1, y1, img, tid, kw, kh, height, width, zbuf, idbuf
    ) -> None:
        device = tri.device
        sx, sy = 2.0 / width, 2.0 / height
        # Origin: NDC centre of each triangle's first candidate pixel. Shifting x -> x - ox * w keeps
        # the barycentric solution exact and the numbers small.
        ox = (x0.to(torch.float32) + 0.5) * sx - 1.0
        oy = (y0.to(torch.float32) + 0.5) * sy - 1.0
        w = tri[..., 3]                                            # (B, 3)
        ax = tri[..., 0] - ox[:, None] * w
        ay = tri[..., 1] - oy[:, None] * w
        va = torch.stack((ax[:, 0], ay[:, 0], w[:, 0]), dim=-1)
        vb = torch.stack((ax[:, 1], ay[:, 1], w[:, 1]), dim=-1)
        vc = torch.stack((ax[:, 2], ay[:, 2], w[:, 2]), dim=-1)
        r0, r1, r2 = torch.linalg.cross(vb, vc), torch.linalg.cross(vc, va), torch.linalg.cross(va, vb)
        det = (va * r0).sum(-1)
        scale = va.norm(dim=-1) * vb.norm(dim=-1) * vc.norm(dim=-1)
        good = det.abs() > _DEGENERATE * scale
        if not bool(good.any()):
            return
        inv_det = torch.where(good, 1.0 / torch.where(good, det, torch.ones_like(det)), torch.zeros_like(det))
        z = tri[..., 2]
        rz = r0 * z[:, 0:1] + r1 * z[:, 1:2] + r2 * z[:, 2:3]      # z/w plane (rows of M^-1 weighted by z)
        rs = r0 + r1 + r2                                           # 1/w plane

        dxs = torch.arange(kw, device=device, dtype=torch.float32)
        dys = torch.arange(kh, device=device, dtype=torch.float32)
        px = (dxs * sx)[None, None, :]
        py = (dys * sy)[None, :, None]

        def plane(row):                                             # (B,3) -> (B,kh,kw), scaled by 1/det
            return (row[:, 0, None, None] * px + row[:, 1, None, None] * py + row[:, 2, None, None]) * inv_det[:, None, None]

        e0, e1, e2 = plane(r0), plane(r1), plane(r2)
        s = e0 + e1 + e2
        tol = -_BARY_TOL * s
        ok = (s > 0) & (e0 >= tol) & (e1 >= tol) & (e2 >= tol)
        zn = plane(rz)
        ok &= (zn >= -1.0) & (zn <= 1.0)
        ix = x0[:, None, None] + dxs.to(torch.int64)[None, None, :]
        iy = y0[:, None, None] + dys.to(torch.int64)[None, :, None]
        ok &= (ix <= x1[:, None, None]) & (iy <= y1[:, None, None])
        ok &= good[:, None, None]
        b, j, i = torch.nonzero(ok, as_tuple=True)
        if b.numel() == 0:
            return
        pix = (img[b] * height + (y0[b] + j)) * width + (x0[b] + i)
        zf = zn[b, j, i]
        zbuf.scatter_reduce_(0, pix, zf, reduce="amin", include_self=True)
        win = zf == zbuf[pix]
        idbuf[pix[win]] = tid[b[win]]

    def _finalize(
        self, pos_clip: torch.Tensor, faces: torch.Tensor, height: int, width: int, idbuf: torch.Tensor
    ) -> torch.Tensor:
        """Recompute ``(u, v, z/w)`` for the winning triangle at every covered pixel."""
        device = pos_clip.device
        rast = torch.zeros((idbuf.numel(), 4), dtype=torch.float32, device=device)
        covered = torch.nonzero(idbuf >= 0, as_tuple=True)[0]
        step = 1 << 21
        for s in range(0, covered.numel(), step):
            p = covered[s : s + step]
            img = p // (height * width)
            rem = p % (height * width)
            row, col = rem // width, rem % width
            tid = idbuf[p]
            tri = pos_clip[img[:, None], faces[tid]]               # (k, 3, 4)
            cx = (col.to(torch.float32) + 0.5) * (2.0 / width) - 1.0
            cy = (row.to(torch.float32) + 0.5) * (2.0 / height) - 1.0
            w = tri[..., 3]
            ax, ay = tri[..., 0] - cx[:, None] * w, tri[..., 1] - cy[:, None] * w
            va = torch.stack((ax[:, 0], ay[:, 0], w[:, 0]), dim=-1)
            vb = torch.stack((ax[:, 1], ay[:, 1], w[:, 1]), dim=-1)
            vc = torch.stack((ax[:, 2], ay[:, 2], w[:, 2]), dim=-1)
            # Third column of M^-1: only the z components of the cross products are needed.
            e = torch.stack(
                (
                    vb[:, 0] * vc[:, 1] - vb[:, 1] * vc[:, 0],
                    vc[:, 0] * va[:, 1] - vc[:, 1] * va[:, 0],
                    va[:, 0] * vb[:, 1] - va[:, 1] * vb[:, 0],
                ),
                dim=-1,
            )
            total = e.sum(-1, keepdim=True)
            total = torch.where(total.abs() > 0, total, torch.ones_like(total))
            bary = (e / total).clamp(0.0, 1.0)
            # sum(e * w) = det(M), so z/w = sum(E z) with E = e / det.
            det = (e * w).sum(-1)
            z_ndc = (e * tri[..., 2]).sum(-1) / torch.where(det.abs() > 0, det, torch.ones_like(det))
            rast[p, 0] = bary[:, 0]
            rast[p, 1] = bary[:, 1]
            rast[p, 2] = z_ndc.clamp(-1.0, 1.0)
            rast[p, 3] = (tid + 1).to(torch.float32)
        return rast


def _pixel_boxes(
    tris: torch.Tensor, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inclusive pixel bounding boxes of clip-space triangles ``(n, F, 3, 4)``.

    The triangle is clipped against the near plane ``z >= -w`` before projecting its corners, so
    the box is finite and conservative. Returns ``x0, y0, x1, y1`` (int64, clamped to the image)
    and a ``live`` mask (some pixel centre may be covered).
    """
    x, y, z, w = tris.unbind(-1)                                   # each (n, F, 3)
    dn = z + w
    inside = dn >= 0
    big = 1e30
    lo_x = torch.full_like(w[..., 0], big)
    lo_y, hi_x, hi_y = lo_x.clone(), -lo_x.clone(), -lo_x.clone()

    def project(px, py, pw):
        pw = pw.clamp(min=_W_EPS)
        return (px / pw + 1.0) * (0.5 * width), (py / pw + 1.0) * (0.5 * height)

    for k in range(3):
        sx_, sy_ = project(x[..., k], y[..., k], w[..., k])
        m = inside[..., k]
        lo_x = torch.where(m, torch.minimum(lo_x, sx_), lo_x)
        hi_x = torch.where(m, torch.maximum(hi_x, sx_), hi_x)
        lo_y = torch.where(m, torch.minimum(lo_y, sy_), lo_y)
        hi_y = torch.where(m, torch.maximum(hi_y, sy_), hi_y)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        cross = inside[..., a] != inside[..., b]
        denom = dn[..., a] - dn[..., b]
        t = torch.where(cross, dn[..., a] / torch.where(cross, denom, torch.ones_like(denom)), torch.zeros_like(denom))
        ix = x[..., a] + t * (x[..., b] - x[..., a])
        iy = y[..., a] + t * (y[..., b] - y[..., a])
        iw = w[..., a] + t * (w[..., b] - w[..., a])
        sx_, sy_ = project(ix, iy, iw)
        lo_x = torch.where(cross, torch.minimum(lo_x, sx_), lo_x)
        hi_x = torch.where(cross, torch.maximum(hi_x, sx_), hi_x)
        lo_y = torch.where(cross, torch.minimum(lo_y, sy_), lo_y)
        hi_y = torch.where(cross, torch.maximum(hi_y, sy_), hi_y)

    nonempty = (lo_x < big) & torch.isfinite(lo_x) & torch.isfinite(hi_x) & torch.isfinite(lo_y) & torch.isfinite(hi_y)
    x0 = torch.ceil(lo_x - 0.5 - _NEAR_TOL).clamp(0, width)
    x1 = torch.floor(hi_x - 0.5 + _NEAR_TOL).clamp(-1, width - 1)
    y0 = torch.ceil(lo_y - 0.5 - _NEAR_TOL).clamp(0, height)
    y1 = torch.floor(hi_y - 0.5 + _NEAR_TOL).clamp(-1, height - 1)
    live = nonempty & (x0 <= x1) & (y0 <= y1)
    return x0.to(torch.int64), y0.to(torch.int64), x1.to(torch.int64), y1.to(torch.int64), live
