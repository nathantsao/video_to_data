# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed PPO config for the XPU path. Re-exports the JAX-free ``ppo.config`` defaults."""

from flash_chord.training.ppo.config import NetworkConfig, PPOConfig, TrainingConfig

__all__ = ["NetworkConfig", "PPOConfig", "TrainingConfig"]
