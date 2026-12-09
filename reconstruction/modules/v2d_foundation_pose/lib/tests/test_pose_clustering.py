# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""poses_cluster against a direct transcription of the original C++ ``cluster_poses`` loop."""
import math

import numpy as np
import pytest

pytest.importorskip("torch")

from v2d.foundation_pose.lib.pose_clustering import poses_cluster


def reference_cluster(angle_diff, dist_diff, poses, symmetry_tfs):
    out = [poses[0]]
    thres = angle_diff / 180.0 * math.pi
    for i in range(1, len(poses)):
        cur = poses[i]
        is_new = True
        for cluster in out:
            if np.linalg.norm(cluster[:3, 3] - cur[:3, 3]) >= dist_diff:
                continue
            for tf in symmetry_tfs:
                r1 = (cur @ tf)[:3, :3]
                r2 = cluster[:3, :3]
                cos = np.clip((np.trace(r1 @ r2.T) - 1) / 2.0, -1.0, 1.0)
                if math.acos(cos) < thres:
                    is_new = False
                    break
            if not is_new:
                break
        if is_new:
            out.append(cur)
    return np.stack(out)


def _random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def _poses(n, seed, spread=0.0):
    rng = np.random.default_rng(seed)
    poses = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    poses[:, :3, :3] = _random_rotations(n, rng)
    poses[:, :3, 3] = rng.normal(size=(n, 3)) * spread
    return poses


def _yaw(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    tf = np.eye(4, dtype=np.float32)
    tf[:2, :2] = [[c, -s], [s, c]]
    return tf


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("sym", ["none", "yaw180", "yaw90"])
def test_matches_reference(seed, sym):
    poses = _poses(300, seed)
    tfs = {"none": [np.eye(4)], "yaw180": [np.eye(4), _yaw(180)], "yaw90": [_yaw(a) for a in (0, 90, 180, 270)]}[sym]
    tfs = np.asarray(tfs, dtype=np.float32)
    got = poses_cluster(30, 99999, poses, tfs)
    ref = reference_cluster(30, 99999, poses, tfs)
    np.testing.assert_array_equal(got, ref.astype(np.float32))
    assert 1 < len(got) < len(poses)


def test_distance_threshold_keeps_far_duplicates():
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    poses[1, :3, 3] = [0.01, 0, 0]
    poses[2, :3, 3] = [1.0, 0, 0]
    got = poses_cluster(30, 0.05, poses, np.eye(4, dtype=np.float32)[None])
    assert len(got) == 2
    np.testing.assert_array_equal(got[1], poses[2])
    np.testing.assert_array_equal(poses_cluster(30, 99999, poses, np.eye(4, dtype=np.float32)[None]), poses[:1])


def test_empty_input():
    assert poses_cluster(30, 1.0, np.zeros((0, 4, 4), np.float32), np.eye(4, dtype=np.float32)[None]).shape == (0, 4, 4)


def test_accelerator_default_device_does_not_break_numpy_conversion():
    """The pipeline runs with an accelerator as the default device; ``.numpy()`` rejects those tensors."""
    import torch

    devices = [d for d in ("xpu", "cuda") if getattr(torch, d).is_available()]
    if not devices:
        pytest.skip("no accelerator to set as the default device")
    poses = _poses(200, seed=5)
    tfs = np.asarray([np.eye(4), _yaw(180)], dtype=np.float32)
    expected = poses_cluster(30, 99999, poses, tfs)
    with torch.device(devices[0]):
        got = poses_cluster(30, 99999, poses, tfs)
    np.testing.assert_array_equal(got, expected)
