# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch rasterizer vs an independent, simple reference splatter (float64, CPU, per-Gaussian loop).

The reference shares no code with ``raster.py`` or gsplat: EWA projection, depth sort and front-to-back
compositing are re-derived here, and 2DGS uses the geometric ray/plane intersection. Opacities are kept
<= 0.3 so no Gaussian contributes beyond the 3-sigma tile bounds the real rasterizer uses.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")

from v2d.gsplat_refinement.lib import raster  # noqa: E402

W, H = 52, 36  # not multiples of the 16 px tile on purpose


def _devices():
    devs = ["cpu"]
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devs.append("xpu")
    return devs


def _quat_to_R(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def _scene(n=24, seed=0, max_opacity=0.3):
    g = torch.Generator().manual_seed(seed)
    means = torch.cat([(torch.rand(n, 2, generator=g) - 0.5) * 0.9, 2.0 + torch.rand(n, 1, generator=g)], 1)
    quats = torch.randn(n, 4, generator=g)
    scales = 0.03 + 0.07 * torch.rand(n, 3, generator=g)
    opac = 0.05 + (max_opacity - 0.05) * torch.rand(n, generator=g)
    colors = torch.rand(n, 3, generator=g)
    th = 0.08
    R = torch.tensor([[1, 0, 0], [0, torch.cos(torch.tensor(th)), -torch.sin(torch.tensor(th))],
                      [0, torch.sin(torch.tensor(th)), torch.cos(torch.tensor(th))]])
    V1 = torch.eye(4)
    V2 = torch.eye(4)
    V2[:3, :3] = R
    V2[:3, 3] = torch.tensor([0.05, -0.03, 0.1])
    viewmats = torch.stack([V1, V2])
    K = torch.tensor([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])
    return means, quats, scales, opac, colors, viewmats, torch.stack([K, K])


def _px_grid(dtype):
    ys, xs = torch.meshgrid(torch.arange(H, dtype=dtype) + 0.5, torch.arange(W, dtype=dtype) + 0.5, indexing="ij")
    return xs, ys


def _composite_ref(order, sigma_fn, alpha_op, feats, bg):
    """Front-to-back compositing with the kernel's rules, vectorised over pixels."""
    T = torch.ones(H, W, dtype=feats.dtype)
    out = torch.zeros(H, W, feats.shape[-1], dtype=feats.dtype)
    for i in order:
        sigma = sigma_fn(i)
        alpha = torch.clamp(alpha_op[i] * torch.exp(-sigma), max=0.999)
        ok = (sigma >= 0) & (alpha >= 1.0 / 255.0) & (T * (1 - alpha) >= 1e-4)
        a = torch.where(ok, alpha, torch.zeros_like(alpha))
        out = out + (a * T)[..., None] * feats[i]
        T = T * (1 - a)
    return out + T[..., None] * bg, 1 - T


def reference_3dgs(means, quats, scales, opac, colors, viewmat, K, eps2d=0.3, extra_depth=False, bg=None):
    means, quats, scales, opac, colors, viewmat, K = (x.double() for x in (means, quats, scales, opac, colors, viewmat, K))
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    xc = means @ R.T + t
    depth = xc[:, 2]
    Rq = _quat_to_R(quats)
    cov3 = Rq @ torch.diag_embed(scales ** 2) @ Rq.transpose(-1, -2)
    fx, fy = K[0, 0], K[1, 1]
    z = xc[:, 2]
    J = torch.zeros(len(z), 2, 3, dtype=torch.float64)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * xc[:, 0] / z ** 2
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * xc[:, 1] / z ** 2
    cov2 = J @ R @ cov3 @ R.T @ J.transpose(-1, -2) + eps2d * torch.eye(2, dtype=torch.float64)
    m2 = torch.stack([fx * xc[:, 0] / z + K[0, 2], fy * xc[:, 1] / z + K[1, 2]], -1)
    inv = torch.linalg.inv(cov2)
    xs, ys = _px_grid(torch.float64)
    feats = torch.cat([colors, depth[:, None]], -1) if extra_depth else colors

    def sigma_fn(i):
        dx, dy = xs - m2[i, 0], ys - m2[i, 1]
        return 0.5 * (inv[i, 0, 0] * dx * dx + inv[i, 1, 1] * dy * dy) + inv[i, 0, 1] * dx * dy

    bgv = torch.zeros(feats.shape[-1], dtype=torch.float64) if bg is None else bg.double()
    order = torch.argsort(depth).tolist()
    return _composite_ref(order, sigma_fn, opac, feats, bgv)


def reference_2dgs(means, quats, scales, opac, colors, viewmat, K):
    means, quats, scales, opac, colors, viewmat, K = (x.double() for x in (means, quats, scales, opac, colors, viewmat, K))
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    xc = means @ R.T + t
    Rc = R @ _quat_to_R(quats)                       # [N, 3, 3] columns = local axes in camera frame
    tu, tv = Rc[:, :, 0] * scales[:, 0:1], Rc[:, :, 1] * scales[:, 1:2]
    n = torch.cross(tu, tv, dim=-1)
    xs, ys = _px_grid(torch.float64)
    rays = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], -1)   # [H, W, 3]
    # 2DGS measures the pixel low-pass filter from the centre of the projected ellipse's bounding box
    # (not the projection of the 3D centre): sample the unit circle u^2 + v^2 = 1 on the surfel plane.
    ang = torch.linspace(0, 2 * torch.pi, 20001, dtype=torch.float64)[:-1]
    ring = xc[:, None, :] + torch.cos(ang)[None, :, None] * tu[:, None, :] + torch.sin(ang)[None, :, None] * tv[:, None, :]
    pix = torch.stack([K[0, 0] * ring[..., 0] / ring[..., 2] + K[0, 2], K[1, 1] * ring[..., 1] / ring[..., 2] + K[1, 2]], -1)
    m2 = 0.5 * (pix.amax(dim=1) + pix.amin(dim=1))

    def sigma_fn(i):
        lam = (n[i] @ xc[i]) / (rays @ n[i])
        d = lam[..., None] * rays - xc[i]
        u = (d @ tu[i]) / (tu[i] @ tu[i])
        v = (d @ tv[i]) / (tv[i] @ tv[i])
        s3 = u * u + v * v
        s2 = 2.0 * ((xs - m2[i, 0]) ** 2 + (ys - m2[i, 1]) ** 2)
        return 0.5 * torch.minimum(s3, s2)

    order = torch.argsort(xc[:, 2]).tolist()
    return _composite_ref(order, sigma_fn, opac, colors, torch.zeros(3, dtype=torch.float64))


@pytest.mark.parametrize("dev", _devices())
def test_3dgs_matches_reference(dev):
    means, quats, scales, opac, colors, viewmats, Ks = _scene()
    bg = torch.tensor([[0.1, 0.2, 0.3, 0.0]] * 2)
    out, alphas, meta = raster.torch_rasterization(
        *(x.to(dev) for x in (means, quats, scales, opac, colors, viewmats, Ks)), W, H,
        near_plane=0.01, far_plane=100.0, render_mode="RGB+D", backgrounds=bg[:, :3].to(dev))
    assert out.shape == (2, H, W, 4) and alphas.shape == (2, H, W, 1)
    for c in range(2):
        ref, ref_a = reference_3dgs(means, quats, scales, opac, colors, viewmats[c], Ks[c], extra_depth=True,
                                    bg=bg[c])
        assert (out[c].cpu() - ref.float()).abs().max() < 2e-4
        assert (alphas[c, ..., 0].cpu() - ref_a.float()).abs().max() < 2e-4
    assert alphas.max() > 0.3


@pytest.mark.parametrize("dev", _devices())
def test_3dgs_transmittance_cutoff_many_layers(dev):
    # 40 stacked Gaussians at 0.3 opacity: 0.7**40 << 1e-4, exercises the early-termination rule.
    n = 40
    means = torch.zeros(n, 3)
    means[:, 2] = 2.0 + 0.01 * torch.arange(n)
    quats = torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)
    scales = torch.full((n, 3), 0.08)
    opac = torch.full((n,), 0.3)
    colors = torch.rand(n, 3, generator=torch.Generator().manual_seed(1))
    V = torch.eye(4)[None]
    K = torch.tensor([[[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]]])
    out, alphas, _ = raster.torch_rasterization(
        *(x.to(dev) for x in (means, quats, scales, opac, colors, V, K)), W, H, far_plane=100.0)
    ref, ref_a = reference_3dgs(means, quats, scales, opac, colors, V[0], K[0])
    assert (out[0].cpu() - ref.float()).abs().max() < 2e-4
    assert alphas.max() > 0.999


@pytest.mark.parametrize("dev", _devices())
def test_3dgs_gradients_match_reference(dev):
    means, quats, scales, opac, colors, viewmats, Ks = _scene(n=16, seed=3)
    leaves = [x.clone().requires_grad_(True) for x in (means, quats, scales, opac, colors)]
    out, _, _ = raster.torch_rasterization(
        *(x.to(dev) for x in leaves), viewmats.to(dev), Ks.to(dev), W, H, far_plane=100.0)
    target = torch.rand(out.shape, generator=torch.Generator().manual_seed(5))
    ((out.cpu() - target) ** 2).sum().backward()

    ref_leaves = [x.detach().double().requires_grad_(True) for x in (means, quats, scales, opac, colors)]
    loss = 0
    for c in range(2):
        r, _ = reference_3dgs(*ref_leaves, viewmats[c], Ks[c])
        loss = loss + ((r - target[c].double()) ** 2).sum()
    loss.backward()
    for name, leaf, ref_leaf in zip(["means", "quats", "scales", "opac", "colors"], leaves, ref_leaves):
        got, want = leaf.grad.float(), ref_leaf.grad.float()
        scale = want.abs().max().clamp_min(1e-6)
        assert (got - want).abs().max() / scale < 2e-2, name


@pytest.mark.parametrize("dev", _devices())
def test_2dgs_matches_reference(dev):
    means, quats, scales, opac, colors, viewmats, Ks = _scene(n=20, seed=7)
    scales = scales.clone()
    scales[:, 2] = 1e-4                                   # surfel: third axis unused
    result = raster.torch_rasterization_2dgs(
        *(x.to(dev) for x in (means, quats, scales, opac, colors, viewmats, Ks)), W, H, far_plane=100.0,
        backgrounds=torch.zeros(2, 3, device=dev))
    out, alphas = result[0], result[1]
    assert len(result) == 7 and result[2].shape == (2, H, W, 3)
    for c in range(2):
        ref, ref_a = reference_2dgs(means, quats, scales, opac, colors, viewmats[c], Ks[c])
        assert (out[c].cpu() - ref.float()).abs().max() < 5e-4
        assert (alphas[c, ..., 0].cpu() - ref_a.float()).abs().max() < 5e-4
    assert alphas.max() > 0.2


def test_empty_scene_returns_background():
    means = torch.tensor([[0.0, 0.0, -5.0]])               # behind the camera
    out, alphas, _ = raster.torch_rasterization(
        means, torch.tensor([[1.0, 0, 0, 0]]), torch.full((1, 3), 0.1), torch.tensor([0.5]),
        torch.ones(1, 3), torch.eye(4)[None], torch.tensor([[[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]]]), W, H,
        backgrounds=torch.tensor([[0.25, 0.5, 0.75]]))
    assert torch.allclose(out[0, 3, 3], torch.tensor([0.25, 0.5, 0.75]))
    assert alphas.sum() == 0


def test_impl_selection(monkeypatch):
    monkeypatch.setenv("V2D_DEVICE", "cpu")
    monkeypatch.delenv("V2D_GSPLAT_IMPL", raising=False)
    assert raster.gsplat_impl() == "torch"
    monkeypatch.setenv("V2D_GSPLAT_IMPL", "torch")
    assert raster.gsplat_impl() == "torch"
    monkeypatch.setenv("V2D_GSPLAT_IMPL", "gsplat")
    with pytest.raises(raster.UnsupportedBackendError, match="CUDA"):
        raster.gsplat_impl()
    monkeypatch.setenv("V2D_GSPLAT_IMPL", "bogus")
    with pytest.raises(ValueError):
        raster.gsplat_impl()
