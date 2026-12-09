# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch PPO on Intel XPU, built on rsl-rl-lib."""

from flash_chord.training.ppo_xpu.runner import default_ppo_cfg, train_ppo

__all__ = ["default_ppo_cfg", "train_ppo"]
