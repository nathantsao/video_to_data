# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch FlashSAC training on Intel XPU, built on rsl_rl_flashsac. The JAX `flash_sac` package is unchanged."""

from flash_chord.training.flash_sac_xpu.config import default_flash_sac_cfg
from flash_chord.training.flash_sac_xpu.runner import train_flash_sac

UPSTREAM_REPOSITORY = "https://github.com/Holiday-Robot/FlashSAC"
UPSTREAM_COMMIT = "87edc9061150ae9e962dd84e6544e27a1554b3ab"

__all__ = [
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPOSITORY",
    "default_flash_sac_cfg",
    "train_flash_sac",
]
