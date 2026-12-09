# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral rendering of posed triangle meshes through a ``Rasterizer``.

Typed inputs (``TriangleMesh``, ``PinholeCamera``, object-to-camera poses) in, per-view
``RenderedViews`` (depth, mask, camera-frame xyz map, barycentrics, triangle ids) out. Cameras
follow the OpenCV convention (x right, y down, z forward); images are returned top row first.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from v2d.rasterize.lib.rasterizer import Rasterization, Rasterizer

# OpenCV camera frame -> OpenGL camera frame (flip y and z).
_GL_FROM_CV = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class TriangleMesh:
    """Mesh geometry on the rendering device: ``vertices`` ``(V, 3)`` float32, ``faces`` ``(F, 3)`` int32."""

    vertices: torch.Tensor
    faces: torch.Tensor


@dataclass(frozen=True)
class PinholeCamera:
    """Pinhole intrinsics ``K`` ``(3, 3)`` (pixels) for a ``height`` x ``width`` image."""

    K: torch.Tensor
    height: int
    width: int
    znear: float = 0.001
    zfar: float = 100.0


@dataclass(frozen=True)
class RenderedViews:
    """Batched render results, all ``(N, H, W, ...)`` in image order (row 0 = top).

    ``depth`` is camera-frame z (0 on background), ``xyz_map`` the camera-frame surface point,
    ``triangle_id`` is -1 on background, ``barycentric`` is ``(u, v)`` of the covering triangle.
    """

    depth: torch.Tensor
    mask: torch.Tensor
    xyz_map: torch.Tensor
    barycentric: torch.Tensor
    triangle_id: torch.Tensor
    rasterization: Rasterization


def camera_clip_matrix(camera: PinholeCamera) -> torch.Tensor:
    """OpenGL-style ``(4, 4)`` projection for ``camera`` (y-down window coordinates)."""
    K = camera.K.to(torch.float32)
    w, h = float(camera.width), float(camera.height)
    n, f = camera.znear, camera.zfar
    q = -(f + n) / (f - n)
    qn = -2.0 * f * n / (f - n)
    proj = torch.zeros((4, 4), dtype=torch.float32, device=K.device)
    proj[0, 0] = 2.0 * K[0, 0] / w
    proj[0, 1] = -2.0 * K[0, 1] / w
    proj[0, 2] = (-2.0 * K[0, 2] + w) / w
    proj[1, 1] = 2.0 * K[1, 1] / h
    proj[1, 2] = (2.0 * K[1, 2] - h) / h
    proj[2, 2] = q
    proj[2, 3] = qn
    proj[3, 2] = -1.0
    return proj


def mesh_clip_positions(mesh: TriangleMesh, camera: PinholeCamera, poses: torch.Tensor) -> torch.Tensor:
    """Clip-space vertex positions ``(N, V, 4)`` for object-to-camera ``poses`` ``(N, 4, 4)``."""
    gl_from_cv = torch.tensor(_GL_FROM_CV, dtype=torch.float32, device=poses.device)
    mtx = camera_clip_matrix(camera).to(poses.device) @ gl_from_cv @ poses.to(torch.float32)   # (N, 4, 4)
    verts = mesh.vertices.to(torch.float32)
    homo = torch.cat((verts, torch.ones_like(verts[:, :1])), dim=-1)                          # (V, 4)
    return torch.einsum("nij,vj->nvi", mtx, homo).contiguous()


def mesh_render_views(
    rasterizer: Rasterizer,
    mesh: TriangleMesh,
    camera: PinholeCamera,
    poses: torch.Tensor,
    views_per_batch: int = 64,
) -> RenderedViews:
    """Render ``mesh`` once per object-to-camera pose in ``poses`` ``(N, 4, 4)``."""
    faces = mesh.faces.to(torch.int32)
    verts = mesh.vertices.to(torch.float32)
    resolution = (int(camera.height), int(camera.width))
    parts: list[RenderedViews] = []
    for s in range(0, poses.shape[0], views_per_batch):
        batch = poses[s : s + views_per_batch].to(torch.float32)
        clip = mesh_clip_positions(mesh, camera, batch)
        rast = rasterizer.rasterize(clip, faces, resolution)
        pts_cam = verts @ batch[:, :3, :3].transpose(1, 2) + batch[:, None, :3, 3]            # (n, V, 3)
        xyz = rasterizer.interpolate(pts_cam, rast, faces)
        flipped = Rasterization(torch.flip(rast.rast, dims=[1]))
        xyz = torch.flip(xyz, dims=[1])
        parts.append(
            RenderedViews(
                depth=xyz[..., 2],
                mask=flipped.mask,
                xyz_map=xyz,
                barycentric=flipped.barycentric,
                triangle_id=flipped.triangle_id,
                rasterization=flipped,
            )
        )
    if len(parts) == 1:
        return parts[0]
    cat = torch.cat
    return RenderedViews(
        depth=cat([p.depth for p in parts]),
        mask=cat([p.mask for p in parts]),
        xyz_map=cat([p.xyz_map for p in parts]),
        barycentric=cat([p.barycentric for p in parts]),
        triangle_id=cat([p.triangle_id for p in parts]),
        rasterization=Rasterization(cat([p.rasterization.rast for p in parts])),
    )
