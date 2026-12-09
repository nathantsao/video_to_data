# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rasterize_uv against an analytic affine plane: uv at pixel centres is exactly (x+1)/2, (y+1)/2."""
import pytest

torch = pytest.importorskip("torch")

from v2d.rasterize.lib.rasterizer import NVDIFFRAST, TORCH_RASTER, rasterizer_create
from v2d.rasterize.lib.uv import rasterize_uv


def _plane(margin=0.0):
    # Two triangles covering NDC [-1+margin, 1-margin]^2 at z=0, w=1; uv = (x,y) mapped to [0,1].
    m = 1.0 - margin
    xy = torch.tensor([[-m, -m], [m, -m], [m, m], [-m, m]], dtype=torch.float32)
    pos = torch.cat((xy, torch.zeros(4, 1), torch.ones(4, 1)), dim=-1)[None]
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64)
    uvs = (xy + 1.0) * 0.5
    return pos, faces, uvs


@pytest.mark.parametrize("name", [TORCH_RASTER, NVDIFFRAST])
@pytest.mark.parametrize("resolution", [(32, 48), (48, 32)])
def test_uv_matches_analytic_plane(device, name, resolution):
    if name == NVDIFFRAST and device.type == "cpu":
        pytest.skip("nvdiffrast needs a CUDA or XPU device")
    H, W = resolution
    pos, faces, uvs = _plane(margin=0.05)
    rasterizer = rasterizer_create(name, device)
    uv, mask = rasterize_uv(rasterizer, pos.to(device), faces.to(device), uvs.to(device), resolution)
    uv, mask = uv.cpu(), mask.cpu()

    rows = torch.arange(H, dtype=torch.float32)
    cols = torch.arange(W, dtype=torch.float32)
    x = (cols + 0.5) * 2.0 / W - 1.0
    y = (rows + 0.5) * 2.0 / H - 1.0
    inside = (y[:, None].abs() <= 0.95) & (x[None, :].abs() <= 0.95)
    u = ((x + 1) * 0.5)[None, :].expand(H, W)
    v = ((y + 1) * 0.5)[:, None].expand(H, W)
    expected = torch.stack((u, v), dim=-1)

    assert mask.shape == (1, H, W)
    assert bool((mask[0] == inside).all()), f"coverage mismatch {(mask[0] != inside).sum().item()} px"
    err = (uv[0][inside] - expected[inside]).abs().max().item()
    assert err <= 1e-4, f"uv max error {err}"
