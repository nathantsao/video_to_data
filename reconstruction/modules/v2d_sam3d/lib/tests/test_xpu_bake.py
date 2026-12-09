# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Texture-bake and hole-fill rasterization against an OpenCV pinhole oracle.

The oracle back-projects every pixel centre (image order: row 0 is the top row) onto the z=0 plane with
the OpenCV model, so it does not depend on any rasterizer or on the flip conventions under test.
The camera and projection matrices are built with the same formulas as the utils3d functions
``extrinsics_to_view`` and ``intrinsics_to_perspective`` that sam-3d-objects passes in.
"""
import pytest

torch = pytest.importorskip("torch")

from v2d.sam3d.lib import _xpu_bake  # noqa: E402
from v2d.rasterize.lib.rasterizer import NVDIFFRAST, TORCH_RASTER  # noqa: E402

H, W = 48, 64
FX = FY = 40.0
CX, CY = W / 2, H / 2
DIST = 1.0
NEAR, FAR = 0.1, 10.0


def _plane():
    verts = torch.tensor(
        [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]], dtype=torch.float32
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
    uvs = verts[:, :2] + 0.5
    return verts, faces, uvs


def _camera():
    """OpenCV extrinsics (world->camera) and normalized intrinsics, as sam-3d-objects feeds them."""
    extr = torch.eye(4, dtype=torch.float32)
    extr[2, 3] = DIST
    intr = torch.tensor([[FX / W, 0, CX / W], [0, FY / H, CY / H], [0, 0, 1]], dtype=torch.float32)
    return extr, intr


def _utils3d_view(extr):
    # utils3d.torch.extrinsics_to_view: rows multiplied by [1, -1, -1, 1]
    return extr * torch.tensor([1, -1, -1, 1], dtype=extr.dtype)[:, None]


def _utils3d_projection(intr, near, far):
    # utils3d.torch.intrinsics_to_perspective
    m = torch.tensor([[2, 0, -1], [0, -2, 1], [0, 0, 1]], dtype=intr.dtype) @ intr @ torch.diag(
        torch.tensor([1, -1, -1], dtype=intr.dtype)
    )
    a = (near / far + 1) / (near / far - 1)
    b = 2.0 * near / (near / far - 1)
    return torch.tensor(
        [
            [m[0, 0].item(), m[0, 1].item(), m[0, 2].item(), 0.0],
            [m[1, 0].item(), m[1, 1].item(), m[1, 2].item(), 0.0],
            [0.0, 0.0, a, b],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=intr.dtype,
    )


def _oracle_uv_image_order():
    """Expected uv ``(H, W, 2)`` and inside mask ``(H, W)`` in image order from pinhole back-projection."""
    rows = torch.arange(H, dtype=torch.float64) + 0.5
    cols = torch.arange(W, dtype=torch.float64) + 0.5
    v_pix, u_pix = torch.meshgrid(rows, cols, indexing="ij")
    x = (u_pix - CX) * DIST / FX
    y = (v_pix - CY) * DIST / FY
    uv = torch.stack([x + 0.5, y + 0.5], dim=-1)
    inside_margin = (x.abs() <= 0.45) & (y.abs() <= 0.45)
    outside_margin = (x.abs() >= 0.55) | (y.abs() >= 0.55)
    return uv.float(), inside_margin, outside_margin


@pytest.mark.parametrize("name", [TORCH_RASTER, NVDIFFRAST])
def test_fast_uv_matches_pinhole_oracle(device, name):
    try:
        rasterizer = _xpu_bake.make_rasterizer(device) if name == TORCH_RASTER else _make(name, device)
    except Exception as exc:  # pragma: no cover - nvdiffrast not built for this device
        pytest.skip(f"{name} unavailable on {device}: {exc}")
    verts, faces, uvs = _plane()
    extr, intr = _camera()
    view = _utils3d_view(extr).to(device)
    proj = _utils3d_projection(intr, NEAR, FAR).to(device)

    uv, mask = _xpu_bake.rasterize_view_uv(
        rasterizer, verts.to(device), faces.to(device), uvs.to(device), view, proj, (H, W), image_order=True
    )
    uv, mask = uv.cpu(), mask.cpu()
    exp_uv, inside, outside = _oracle_uv_image_order()

    assert mask[inside].all(), "pixels inside the plane must be covered"
    assert not mask[outside].any(), "pixels outside the plane must not be covered"
    assert (uv[inside] - exp_uv[inside]).abs().max() <= 1e-3


def test_opt_raw_uv_is_fast_uv_flipped(device):
    rasterizer = _xpu_bake.make_rasterizer(device)
    verts, faces, uvs = _plane()
    extr, intr = _camera()
    view = _utils3d_view(extr).to(device)
    proj = _utils3d_projection(intr, NEAR, FAR).to(device)
    args = (rasterizer, verts.to(device), faces.to(device), uvs.to(device), view, proj, (H, W))
    uv_img, m_img = _xpu_bake.rasterize_view_uv(*args, image_order=True)
    uv_raw, m_raw = _xpu_bake.rasterize_view_uv(*args, image_order=False)
    assert torch.equal(uv_img, uv_raw.flip(0))
    assert torch.equal(m_img, m_raw.flip(0))


def test_visibility_counts_face_behind_camera_is_zero(device):
    rasterizer = _xpu_bake.make_rasterizer(device)
    verts, faces, _ = _plane()
    extr, intr = _camera()
    behind = verts.clone()
    behind[:, 2] = -3.0  # behind the camera at z_cam = DIST
    view = _utils3d_view(extr).to(device)
    proj = _utils3d_projection(intr, NEAR, FAR).to(device)
    views = torch.stack([view, view])
    front = _xpu_bake.face_visibility_counts(rasterizer, verts.to(device), faces.to(device), views, proj, H)
    back = _xpu_bake.face_visibility_counts(rasterizer, behind.to(device), faces.to(device), views, proj, H)
    assert (front.cpu() == 2).all()
    assert (back.cpu() == 0).all()


def test_uv_space_coverage_full_square(device):
    rasterizer = _xpu_bake.make_rasterizer(device)
    uvs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], device=device)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    cov = _xpu_bake.uv_space_coverage(rasterizer, uvs, faces, 32).cpu()
    assert cov.shape == (32, 32)
    assert (cov[1:-1, 1:-1] == 1).all()


def _make(name, device):
    from v2d.rasterize.lib.rasterizer import rasterizer_create

    return rasterizer_create(name, device)
