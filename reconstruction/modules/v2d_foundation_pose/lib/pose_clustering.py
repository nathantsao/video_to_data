# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy pose de-duplication (replacement for ``mycpp.cluster_poses``), no compiled extension."""
from __future__ import annotations

import math

import numpy as np
import torch


def poses_cluster(
    angle_diff_deg: float,
    dist_diff: float,
    poses: np.ndarray,
    symmetry_tfs: np.ndarray,
) -> np.ndarray:
    """Keep a pose only if no earlier kept pose is within ``dist_diff`` metres and, for some symmetry
    transform, within ``angle_diff_deg`` degrees. Equivalent to the original C++ greedy loop.

    ``poses`` is ``(N, 4, 4)`` and ``symmetry_tfs`` ``(S, 4, 4)``; returns the kept poses ``(M, 4, 4)``
    float32 in input order. The pairwise tests are done as dense ``(N, N)`` matrices.
    """
    # Host-side numpy work: pin every tensor to CPU, since the pipeline may set an accelerator as the
    # default device (and ``.numpy()`` rejects accelerator tensors).
    poses_t = torch.as_tensor(np.ascontiguousarray(poses), dtype=torch.float32, device="cpu")
    sym_t = torch.as_tensor(np.ascontiguousarray(symmetry_tfs), dtype=torch.float32, device="cpu")
    n = poses_t.shape[0]
    if n == 0:
        return poses_t.numpy()

    trans = poses_t[:, :3, 3]
    near = torch.cdist(trans, trans) < dist_diff                                  # (N, N)
    rot = poses_t[:, :3, :3].reshape(n, 9)
    radian_thres = angle_diff_deg / 180.0 * math.pi
    similar = torch.zeros((n, n), dtype=torch.bool, device="cpu")
    for tf in sym_t:
        rot_i = (poses_t[:, :3, :3] @ tf[:3, :3]).reshape(n, 9)                   # R_i * R_sym
        cos = ((rot_i @ rot.T) - 1.0) / 2.0                                        # trace(R_i R_j^T) = <R_i, R_j>
        angle = torch.acos(cos.clamp(-1.0, 1.0))
        similar |= angle < radian_thres
    duplicate = (near & similar).numpy()                                           # [i, j]: i duplicates j

    kept: list[int] = [0]
    for i in range(1, n):
        if not duplicate[i, kept].any():
            kept.append(i)
    return poses_t[kept].numpy()
