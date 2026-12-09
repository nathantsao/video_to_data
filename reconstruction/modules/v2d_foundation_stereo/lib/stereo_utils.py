# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral stereo helpers shared by the TensorRT and OpenVINO paths.

Kept free of tensorrt / cuda / openvino imports so either container can use it.
"""

import numpy as np


# Stereo depth conversion constants
MIN_DISPARITY_THRESHOLD = 0.01
MAX_DEPTH_METERS = 655.35  # clip before inverse-depth encoding; beyond this quantization error grows large


def disparity_to_depth(disparity_px: np.ndarray, fx_px: float, baseline_m: float) -> np.ndarray:
    """Convert a disparity map to metric depth in meters.

    Formula: depth_m = fx_px * baseline_m / disparity_px

    Args:
        disparity_px: float32 disparity map (H×W) in pixels, at original image resolution
        fx_px: focal length in pixels (x-axis)
        baseline_m: stereo baseline in meters

    Returns:
        float32 depth map in meters (H×W); invalid/zero-disparity pixels are 0.
    """
    depth_m = np.zeros_like(disparity_px, dtype=np.float32)
    valid = disparity_px > MIN_DISPARITY_THRESHOLD
    if np.any(valid):
        depth_m_vals = (fx_px * baseline_m) / disparity_px[valid]
        depth_m_vals = np.clip(depth_m_vals, 0.0, MAX_DEPTH_METERS)
        depth_m[valid] = depth_m_vals
    return depth_m
