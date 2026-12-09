# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TorchRasterizer against a brute-force float64 reference and analytic cases (CPU and accelerators)."""
import math

import pytest

torch = pytest.importorskip("torch")

from v2d.rasterize.lib.mesh_render import PinholeCamera, TriangleMesh, mesh_render_views
from v2d.rasterize.lib.rasterizer import Rasterizer, rasterizer_create, rasterizer_name_resolve
from v2d.rasterize.lib.torch_raster import TorchRasterizer


def brute_force_rasterize(pos_clip, faces, resolution):
    """Per-pixel x per-face float64 reference (all w must be > 0). Returns (u, v, z, id+1)."""
    height, width = resolution
    n_img = pos_clip.shape[0]
    clip = pos_clip.detach().cpu().double()
    tri_ids = faces.detach().cpu().long()
    cols, rows = torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy")
    px = ((cols.double() + 0.5) * 2 / width - 1).reshape(-1)
    py = ((rows.double() + 0.5) * 2 / height - 1).reshape(-1)
    out = torch.zeros((n_img, height * width, 4), dtype=torch.float64)
    for n in range(n_img):
        v = clip[n][tri_ids]                                   # (F, 3, 4)
        w = v[..., 3]
        sx, sy, sz = v[..., 0] / w, v[..., 1] / w, v[..., 2] / w
        area = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0])
        valid = area.abs() > 1e-14
        # screen-space barycentrics for all (face, pixel)
        l0 = ((sx[:, 1, None] - px) * (sy[:, 2, None] - py) - (sx[:, 2, None] - px) * (sy[:, 1, None] - py)) / area[:, None]
        l1 = ((sx[:, 2, None] - px) * (sy[:, 0, None] - py) - (sx[:, 0, None] - px) * (sy[:, 2, None] - py)) / area[:, None]
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9) & valid[:, None]
        z = l0 * sz[:, 0, None] + l1 * sz[:, 1, None] + l2 * sz[:, 2, None]
        inside &= (z >= -1) & (z <= 1)
        z = torch.where(inside, z, torch.full_like(z, math.inf))
        zmin, fid = z.min(dim=0)
        hit = torch.isfinite(zmin)
        iw0, iw1, iw2 = l0 / w[:, 0, None], l1 / w[:, 1, None], l2 / w[:, 2, None]
        norm = iw0 + iw1 + iw2
        cols_idx = torch.arange(px.numel())
        u = (iw0 / norm)[fid, cols_idx]
        vv = (iw1 / norm)[fid, cols_idx]
        out[n, :, 0] = torch.where(hit, u, torch.zeros_like(u))
        out[n, :, 1] = torch.where(hit, vv, torch.zeros_like(vv))
        out[n, :, 2] = torch.where(hit, zmin, torch.zeros_like(zmin))
        out[n, :, 3] = torch.where(hit, fid.double() + 1, torch.zeros_like(zmin))
    return out.reshape(n_img, height, width, 4)


def icosphere(subdivisions: int, radius: float = 1.0):
    t = (1 + 5 ** 0.5) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [tuple(c / math.sqrt(sum(x * x for x in v)) for c in v) for v in verts]
    for _ in range(subdivisions):
        cache, new_faces = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = tuple((verts[a][i] + verts[b][i]) / 2 for i in range(3))
                n = math.sqrt(sum(x * x for x in m))
                verts.append(tuple(x / n for x in m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return torch.tensor(verts, dtype=torch.float32) * radius, torch.tensor(faces, dtype=torch.int32)


def cube(half: float = 0.5):
    v = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=torch.float32) * half
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return v, torch.tensor(f, dtype=torch.int32)


def camera_for(height, width, device, focal=None, znear=0.01, zfar=100.0):
    f = focal or 1.2 * max(height, width)
    K = torch.tensor([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=torch.float32, device=device)
    return PinholeCamera(K=K, height=height, width=width, znear=znear, zfar=zfar)


def pose_translate(device, x=0.0, y=0.0, z=3.0, rot=None):
    pose = torch.eye(4, dtype=torch.float32, device=device)
    if rot is not None:
        pose[:3, :3] = rot.to(device)
    pose[:3, 3] = torch.tensor([x, y, z], device=device)
    return pose


def rotation(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (Rz @ Ry @ Rx).float()


def test_protocol_and_factory(device):
    r = rasterizer_create("torch_raster")
    assert isinstance(r, Rasterizer) and r.name == "torch_raster"
    assert rasterizer_name_resolve("torch_raster") == "torch_raster"
    with pytest.raises(ValueError):
        rasterizer_name_resolve("bogus")


def test_triangle_matches_analytic(device):
    # One ndc triangle with w=1: barycentrics are the affine coordinates, z is constant.
    H, W = 16, 16
    clip = torch.tensor([[[-1, -1, 0.25, 1], [1, -1, 0.25, 1], [-1, 1, 0.25, 1]]], dtype=torch.float32, device=device)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    rast = TorchRasterizer().rasterize(clip, faces, (H, W)).rast[0].cpu()
    cols, rows = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
    x = (cols + 0.5) * 2 / W - 1
    y = (rows + 0.5) * 2 / H - 1
    u = (x + 1) / 2        # barycentric weight of vertex 1
    v = (y + 1) / 2        # barycentric weight of vertex 2
    inside = (u + v) <= 1
    inside_expected = inside & (u + v < 1 - 1e-6)   # diagonal pixels lie exactly on the hypotenuse
    covered = rast[..., 3] > 0
    assert covered[inside_expected].all()
    assert not covered[~inside].any()
    sel = covered & inside_expected
    # rast channels are the weights of vertices 0 and 1.
    torch.testing.assert_close(rast[..., 0][sel], (1 - u - v)[sel], atol=1e-5, rtol=0)
    torch.testing.assert_close(rast[..., 1][sel], u[sel], atol=1e-5, rtol=0)
    torch.testing.assert_close(rast[..., 2][covered], torch.full_like(rast[..., 2][covered], 0.25), atol=1e-6, rtol=0)
    assert (rast[..., 3][covered] == 1).all()


def test_quad_exact_coverage_and_uv_interpolation(device):
    # Quad covering exactly the central half of the image: pixel counts and uv are analytic.
    H, W = 32, 48
    pos = torch.tensor([[[-0.5, -0.5, 0, 1], [0.5, -0.5, 0, 1], [0.5, 0.5, 0, 1], [-0.5, 0.5, 0, 1]]], dtype=torch.float32, device=device)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    uv_attr = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=torch.float32, device=device)
    rz = TorchRasterizer()
    rast = rz.rasterize(pos, faces, (H, W))
    assert int(rast.mask.sum()) == (W // 2) * (H // 2)
    uv = rz.interpolate(uv_attr, rast, faces)[0].cpu()
    cols, rows = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
    exp_u = ((cols + 0.5) / W * 2 - 1 + 0.5)
    exp_v = ((rows + 0.5) / H * 2 - 1 + 0.5)
    m = rast.mask[0].cpu()
    torch.testing.assert_close(uv[..., 0][m], exp_u[m], atol=1e-5, rtol=0)
    torch.testing.assert_close(uv[..., 1][m], exp_v[m], atol=1e-5, rtol=0)
    assert (uv[~m] == 0).all()


def test_depth_order_independent_of_face_order(device):
    pos = torch.tensor([[[-1, -1, 0.5, 1], [1, -1, 0.5, 1], [0, 1, 0.5, 1],      # far
                         [-1, -1, -0.5, 1], [1, -1, -0.5, 1], [0, 1, -0.5, 1]]], dtype=torch.float32, device=device)  # near
    for order in ([[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]]):
        faces = torch.tensor(order, dtype=torch.int32, device=device)
        rast = TorchRasterizer().rasterize(pos, faces, (8, 8))
        z = rast.depth_ndc[rast.mask]
        torch.testing.assert_close(z, torch.full_like(z, -0.5), atol=1e-6, rtol=0)
        near_id = order.index([3, 4, 5])
        assert (rast.triangle_id[rast.mask] == near_id).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_matches_bruteforce_on_icosphere(device, seed):
    H, W = 48, 64
    verts, faces = icosphere(2, 0.6)
    poses = torch.stack([
        pose_translate("cpu", 0.1 * seed, -0.05, 2.0 + 0.3 * seed, rotation(0.3 * seed, 0.7, 0.1)),
        pose_translate("cpu", -0.2, 0.1, 1.6, rotation(1.0, 0.2 * seed, 0.5)),
    ])
    cam = camera_for(H, W, "cpu")
    from v2d.rasterize.lib.mesh_render import mesh_clip_positions
    clip = mesh_clip_positions(TriangleMesh(verts, faces), cam, poses)
    ref = brute_force_rasterize(clip, faces, (H, W))
    got = TorchRasterizer().rasterize(clip.to(device), faces.to(device), (H, W)).rast.cpu().double()
    ref_mask, got_mask = ref[..., 3] > 0, got[..., 3] > 0
    # Pixel-centre-on-edge ties can legitimately differ; allow a handful of boundary pixels.
    assert (ref_mask != got_mask).sum() <= 4
    both = ref_mask & got_mask
    assert both.sum() > 500
    same_tri = both & (ref[..., 3] == got[..., 3])
    assert same_tri.sum() >= both.sum() - 4
    for ch, tol in ((0, 2e-4), (1, 2e-4), (2, 2e-5)):
        assert (ref[..., ch][same_tri] - got[..., ch][same_tri]).abs().max() < tol


def test_cube_depth_and_mask_analytic(device):
    H, W = 64, 64
    verts, faces = cube(0.5)
    cam = camera_for(H, W, device)
    pose = pose_translate(device, 0, 0, 3.0)
    out = mesh_render_views(TorchRasterizer(), TriangleMesh(verts.to(device), faces.to(device)), cam, pose[None])
    f = float(cam.K[0, 0])
    cols = torch.arange(W, device=device) + 0.5
    rows = torch.arange(H, device=device) + 0.5
    xs = (cols - W / 2) / f * 2.5   # front face at z = 2.5
    ys = (rows - H / 2) / f * 2.5
    expect = (xs.abs()[None, :] <= 0.5) & (ys.abs()[:, None] <= 0.5)
    got = out.mask[0]
    assert int((got != expect).sum()) <= 4
    d = out.depth[0][got & expect]
    torch.testing.assert_close(d, torch.full_like(d, 2.5), atol=1e-4, rtol=0)
    assert (out.depth[0][~got] == 0).all()
    assert out.xyz_map.shape == (1, H, W, 3)


def test_plane_crossing_near_plane_has_analytic_depth(device):
    # A huge ground plane Y=1 (camera y down) with vertices behind the camera: the triangle is clipped
    # by the near plane and must still give depth = 1 / ((v - cy) / fy) below the horizon.
    H, W = 48, 64
    big = 200.0
    verts = torch.tensor([[-big, 1, -50], [big, 1, -50], [0, 1, big]], dtype=torch.float32, device=device)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    cam = camera_for(H, W, device, znear=0.1, zfar=1000.0)
    out = mesh_render_views(TorchRasterizer(), TriangleMesh(verts, faces), cam, torch.eye(4, device=device)[None])
    f = float(cam.K[1, 1])
    rows = torch.arange(H, device=device).float() + 0.5
    below = (rows - H / 2) > 0.0
    depth = out.depth[0]
    expect = 1.0 / ((rows - H / 2) / f)
    ok = below & (expect > 0.1) & (expect < 100)   # farther rows leave the triangle's side edges
    cover = out.mask[0][ok]
    assert cover.float().mean() > 0.99
    got = depth[ok][cover]
    exp_full = expect[ok][:, None].expand(-1, W)[cover]
    torch.testing.assert_close(got, exp_full, rtol=2e-3, atol=1e-3)
    assert not out.mask[0][~below].any()


def test_perspective_correct_interpolation_on_tilted_plane(device):
    # Interpolated camera-space xyz must satisfy the plane equation (needs perspective-correct weights).
    H, W = 40, 40
    verts = torch.tensor([[-1, -1, 2.0], [1, -1, 4.0], [1, 1, 4.0], [-1, 1, 2.0]], dtype=torch.float32, device=device)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    cam = camera_for(H, W, device, focal=40.0)
    out = mesh_render_views(TorchRasterizer(), TriangleMesh(verts, faces), cam, torch.eye(4, device=device)[None])
    m = out.mask[0]
    assert m.sum() > 100
    xyz = out.xyz_map[0][m]
    # Plane: z = 3 + x   (z=2 at x=-1, z=4 at x=1)
    torch.testing.assert_close(xyz[:, 2], 3 + xyz[:, 0], atol=2e-4, rtol=0)
    # Ray consistency: x / z must equal (u - cx) / f for the pixel centre.
    cols = (torch.arange(W, device=device).float() + 0.5 - W / 2) / 40.0
    exp = cols[None, :].expand(H, -1)[m]
    torch.testing.assert_close(xyz[:, 0] / xyz[:, 2], exp, atol=2e-4, rtol=0)


def test_chunking_does_not_change_result(device):
    H, W = 40, 56
    verts, faces = icosphere(2, 0.5)
    cam = camera_for(H, W, device)
    poses = torch.stack([pose_translate(device, 0.05 * i, 0.0, 1.8 + 0.1 * i, rotation(0.2 * i, 0.4, 0.0)) for i in range(5)])
    mesh = TriangleMesh(verts.to(device), faces.to(device))
    a = mesh_render_views(TorchRasterizer(), mesh, cam, poses)
    b = mesh_render_views(TorchRasterizer(max_pairs=50, max_fragments=64), mesh, cam, poses, views_per_batch=2)
    assert torch.equal(a.mask, b.mask)
    torch.testing.assert_close(a.depth, b.depth, atol=1e-5, rtol=0)


def test_degenerate_and_empty_inputs(device):
    rz = TorchRasterizer()
    clip = torch.tensor([[[0, 0, 0, 1], [0.5, 0.5, 0, 1], [1, 1, 0, 1]]], dtype=torch.float32, device=device)  # collinear
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    assert not rz.rasterize(clip, faces, (8, 8)).mask.any()
    empty = torch.zeros((0, 3), dtype=torch.int32, device=device)
    assert rz.rasterize(clip, empty, (8, 8)).rast.shape == (1, 8, 8, 4)
    behind = torch.tensor([[[0, 0, 0, -1], [1, 0, 0, -1], [0, 1, 0, -1]]], dtype=torch.float32, device=device)
    assert not rz.rasterize(behind, faces, (8, 8)).mask.any()


def test_texture_bilinear_matches_grid_sample(device):
    torch.manual_seed(0)
    tex = torch.rand(1, 12, 16, 3, device=device)
    uv = torch.rand(2, 10, 14, 2, device=device) * 0.9 + 0.05
    got = TorchRasterizer().texture(tex, uv, "linear")
    grid = uv * 2 - 1
    ref = torch.nn.functional.grid_sample(
        tex.permute(0, 3, 1, 2).expand(2, -1, -1, -1), grid, mode="bilinear", padding_mode="border", align_corners=False
    ).permute(0, 2, 3, 1)
    # Border handling differs only within half a texel of the edge; compare the interior.
    inner = (uv[..., 0] > 0.04 + 0.5 / 16) & (uv[..., 0] < 0.96 - 0.5 / 16) & (uv[..., 1] > 0.04 + 0.5 / 12) & (uv[..., 1] < 0.96 - 0.5 / 12)
    torch.testing.assert_close(got[inner], ref[inner], atol=1e-5, rtol=0)
    wrapped = TorchRasterizer().texture(tex, uv + 1.0, "linear")
    torch.testing.assert_close(wrapped, got, atol=1e-4, rtol=0)
