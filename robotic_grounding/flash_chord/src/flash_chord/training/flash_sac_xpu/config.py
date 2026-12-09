# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashSAC train configuration (torch, XPU). Defaults follow the official FlashSAC IsaacLab settings."""

from __future__ import annotations

import copy
from typing import Any


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def default_flash_sac_cfg(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the rsl_rl_flashsac OffPolicyRunner config matching the JAX flash_sac defaults."""
    cfg: dict[str, Any] = {
        "class_name": "OffPolicyRunner",
        "seed": 42,
        "num_steps_per_env": 1,
        "max_iterations": 48_829,
        "save_interval": -1,
        "log_interval": 20,
        "start_training": 0,
        "experiment_name": "flash_chord_flash_sac_xpu",
        "run_name": "",
        "logger": "tensorboard",
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "clip_actions": None,
        "action_bound": "scalar",
        "action_bound_scale": 1.0,
        "check_for_nan": True,
        "actor": {
            "class_name": "FlashSACActor",
            "num_blocks": 2,
            "hidden_dim": 128,
            "log_std_min": -10.0,
            "log_std_max": 2.0,
        },
        "critic": {
            "class_name": "FlashSACCritic",
            "num_blocks": 2,
            "hidden_dim": 256,
            "num_bins": 101,
            "min_v": -5.0,
            "max_v": 5.0,
        },
        "algorithm": {
            "class_name": "FlashSAC",
            "replay_buffer_size": 1_000_000,
            "buffer_min_length": 100_000,
            "buffer_optimize_memory_usage": True,
            "buffer_device": None,
            "buffer_obs_dtype": None,
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "mini_batch_size": 2048,
            "learning_rate_init": 3.0e-4,
            "learning_rate_peak": 3.0e-4,
            "learning_rate_end": 1.5e-4,
            "learning_rate_warmup_steps": 0,
            "learning_rate_decay_steps": None,
            "actor_bc_alpha": 0.0,
            "actor_noise_zeta_mu": 2.0,
            "actor_noise_zeta_max": 16,
            "actor_update_period": 2,
            "critic_target_update_tau": 0.01,
            "temp_initial_value": 0.01,
            "temp_target_sigma": 0.15,
            "temp_target_entropy": None,
            "gamma": 0.99,
            "n_steps": 3,
            "normalize_reward": True,
            "normalized_G_max": 5.0,
            "use_compile": False,
            "compile_mode": "auto",
            "use_amp": True,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
    }
    if overrides:
        _deep_update(cfg, copy.deepcopy(overrides))
    return cfg
