# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch depth filters against loop-for-loop transcriptions of the Warp kernels (CPU and accelerators)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from v2d.foundation_pose.lib.depth_filters import depth_bilateral_filter, depth_erode


@pytest.fixture(params=["cpu", "xpu", "cuda"])
def device(request):
    if request.param == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("no xpu")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no cuda")
    return torch.device(request.param)


def _random_depth(seed: int, h: int = 23, w: int = 31) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = 0.8 + 0.05 * rng.random((h, w)) + 0.3 * np.linspace(0, 1, w)[None, :]
    depth = base.astype(np.float32)
    depth[rng.random((h, w)) < 0.15] = 0.0                 # holes
    depth[rng.random((h, w)) < 0.03] = 150.0               # beyond zfar
    depth[rng.random((h, w)) < 0.05] += 0.5                # flying pixels
    depth[:3, :4] = 0.0                                    # hole touching the border
    return depth


def reference_erode(depth, radius, depth_diff_thres, ratio_thres, zfar):
    h_, w_ = depth.shape
    out = np.zeros_like(depth)
    for h in range(h_):
        for w in range(w_):
            d_ori = depth[h, w]
            bad = total = 0.0
            for u in range(w - radius, w + radius + 1):
                if u < 0 or u >= w_:
                    continue
                for v in range(h - radius, h + radius + 1):
                    if v < 0 or v >= h_:
                        continue
                    cur = depth[v, u]
                    total += 1.0
                    if cur < 0.001 or cur >= zfar or abs(cur - d_ori) > depth_diff_thres:
                        bad += 1.0
            out[h, w] = 0.0 if bad / total > ratio_thres else d_ori
    return out


def reference_bilateral(depth, radius, zfar, sigma_d, sigma_r):
    h_, w_ = depth.shape
    out = np.zeros_like(depth)
    for h in range(h_):
        for w in range(w_):
            mean, n = 0.0, 0
            for u in range(w - radius, w + radius + 1):
                if u < 0 or u >= w_:
                    continue
                for v in range(h - radius, h + radius + 1):
                    if v < 0 or v >= h_:
                        continue
                    cur = depth[v, u]
                    if 0.001 <= cur < zfar:
                        n += 1
                        mean += cur
            if n == 0:
                continue
            mean /= n
            center = depth[h, w]
            sw = sv = 0.0
            for u in range(w - radius, w + radius + 1):
                if u < 0 or u >= w_:
                    continue
                for v in range(h - radius, h + radius + 1):
                    if v < 0 or v >= h_:
                        continue
                    cur = depth[v, u]
                    if 0.001 <= cur < zfar and abs(cur - mean) < 0.01:
                        wt = math.exp(-((u - w) ** 2 + (h - v) ** 2) / (2 * sigma_d**2)
                                      - (center - cur) ** 2 / (2 * sigma_r**2))
                        sw += wt
                        sv += wt * cur
            if sw > 0 and n > 0:
                out[h, w] = sv / sw
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("radius", [1, 2])
def test_erode_matches_reference(device, seed, radius):
    depth = _random_depth(seed)
    got = depth_erode(torch.from_numpy(depth).to(device), radius=radius, zfar=100.0).cpu().numpy()
    ref = reference_erode(depth, radius, 0.001, 0.8, 100.0)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bilateral_matches_reference(device, seed):
    depth = _random_depth(seed)
    got = depth_bilateral_filter(torch.from_numpy(depth).to(device), radius=2, zfar=100.0).cpu().numpy()
    ref = reference_bilateral(depth.astype(np.float64), 2, 100.0, 2.0, 100000.0).astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_bilateral_fills_isolated_hole(device):
    depth = np.full((9, 9), 1.0, dtype=np.float32)
    depth[4, 4] = 0.0
    got = depth_bilateral_filter(torch.from_numpy(depth).to(device)).cpu().numpy()
    assert got[4, 4] == pytest.approx(1.0, abs=1e-5)
    erode = depth_erode(torch.from_numpy(depth).to(device)).cpu().numpy()
    assert erode[4, 4] == 0.0 and erode[0, 0] == 1.0


def test_erode_removes_isolated_flying_pixel(device):
    depth = np.full((9, 9), 1.0, dtype=np.float32)
    depth[4, 4] = 1.5
    assert depth_erode(torch.from_numpy(depth).to(device)).cpu().numpy()[4, 4] == 0.0
