# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-policy inference shared by interactive and headless evaluation on Intel CPU and XPU.

Port of ``flash_chord.training.ppo.evaluation`` (JAX). Deviations:

- ``jax.jit`` is dropped; the helpers are plain calls under ``torch.no_grad()``.
- ``policy.sample(seed=key)`` becomes ``mean + stddev * noise``. The noise is drawn from the CPU
  ``torch.Generator`` passed as ``key``, which advances in place, so sampled values differ from JAX.
- ``torch.distributions`` provides ``mean`` and ``stddev`` as properties, not methods.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from flash_chord.training.ppo_xpu.config import TrainingConfig
from flash_chord.training.ppo_xpu.learner import LearnerState
from flash_chord.training.ppo_xpu.normalization import normalize_observation


@dataclass(frozen=True)
class EvaluationConfig:
    """Policy sampling and checkpoint settings for evaluation."""

    checkpoint: str
    deterministic: bool = True
    use_checkpoint_config: bool = True
    validate_policy_schema: bool = True

    def __post_init__(self) -> None:
        if not self.checkpoint:
            raise ValueError("evaluation checkpoint must be specified")


@torch.no_grad()
def _policy_mean(state, observation: Tensor) -> Tensor:
    policy, _ = state.apply_fn(state.params, observation)
    return policy.mean


@torch.no_grad()
def _policy_sample(state, observation: Tensor, key: torch.Generator) -> Tensor:
    policy, _ = state.apply_fn(state.params, observation)
    noise = torch.randn(policy.mean.shape, dtype=policy.mean.dtype, generator=key).to(policy.mean.device)
    return policy.mean + policy.stddev * noise


def policy_action(
    learner: LearnerState,
    observation: Tensor,
    training: TrainingConfig,
    evaluation: EvaluationConfig,
    key: torch.Generator | None = None,
) -> Tensor:
    """Compute deterministic means by default, with optional checkpoint-policy sampling."""
    policy_observation = torch.as_tensor(observation)
    if training.observation_normalization:
        policy_observation = normalize_observation(
            learner.normalization,
            policy_observation,
            training.observation_normalization_epsilon,
        )
    if evaluation.deterministic:
        return _policy_mean(learner.train_state, policy_observation)
    if key is None:
        raise ValueError("stochastic evaluation requires a PRNG key")
    return _policy_sample(learner.train_state, policy_observation, key)
