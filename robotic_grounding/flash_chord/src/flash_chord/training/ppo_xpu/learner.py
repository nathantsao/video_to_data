# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Composable torch learner state and one-iteration training operation for Intel CPU and XPU.

Port of ``flash_chord.training.ppo.learner`` (JAX). Deviations:

- ``LearnerState`` and ``IterationMetrics`` are frozen dataclasses instead of flax dataclasses.
  ``learner.replace(...)`` becomes ``dataclasses.replace``.
- ``jax.random.split`` is not used. The network is initialized from the global torch RNG seeded
  with ``config.seed``, and rollouts use a CPU ``torch.Generator`` seeded with the same value.
  The two streams are not a JAX-style split and do not match JAX's values.
- ``key`` is the same stateful ``torch.Generator`` passed to ``collect_rollout`` and ``update``;
  there is no split.
- The bootstrap value is computed under ``torch.no_grad()``.
- ``jnp.array(x, copy=True)`` becomes ``Tensor.clone()``.
- The ``observation`` and ``learning_rate`` tensors are placed on the device of the first observation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from flash_chord.training.ppo_xpu.algorithm import PPOMetrics, TrainState, create_train_state, update
from flash_chord.training.ppo_xpu.config import TrainingConfig
from flash_chord.training.ppo_xpu.network import ActorCritic
from flash_chord.training.ppo_xpu.normalization import (
    NormalizationState,
    create_normalization_state,
    normalize_observation,
)
from flash_chord.training.ppo_xpu.rollout import RolloutMetrics, TorchVectorEnv, collect_rollout


@dataclass(frozen=True)
class LearnerState:
    """Complete device-resident learner state between iterations."""

    train_state: TrainState
    normalization: NormalizationState
    observation: Tensor
    key: torch.Generator
    learning_rate: Tensor
    iteration: Tensor


@dataclass(frozen=True)
class IterationMetrics:
    """Rollout and optimization metrics from one learner iteration."""

    rollout: RolloutMetrics
    optimization: PPOMetrics


def create_learner(env: TorchVectorEnv, config: TrainingConfig) -> LearnerState:
    """Initialize policy, optimizer, normalization, and the first environment observation."""
    if env.world_count != config.world_count:
        raise ValueError(f"environment has {env.world_count} worlds; config requests {config.world_count}")
    observation = env.reset().clone()
    device = observation.device
    key = torch.Generator().manual_seed(config.seed)
    torch.manual_seed(config.seed)
    model = ActorCritic(action_dim=env.action_dim, config=config.network).to(device)
    model(torch.zeros((1, env.observation_dim), dtype=torch.float32, device=device))
    train_state = create_train_state(model, dict(model.named_parameters()), config.ppo)
    return LearnerState(
        train_state=train_state,
        normalization=create_normalization_state(env.observation_dim).to(device),
        observation=observation,
        key=key,
        learning_rate=torch.as_tensor(config.ppo.learning_rate, dtype=torch.float32, device=device),
        iteration=torch.tensor(0, dtype=torch.int32, device=device),
    )


def train_iteration(
    env: TorchVectorEnv,
    learner: LearnerState,
    config: TrainingConfig,
) -> tuple[LearnerState, IterationMetrics]:
    """Collect one rollout and apply all configured PPO epochs and mini-batches."""
    batch, observation, normalization, key, rollout_metrics = collect_rollout(
        env,
        learner.train_state,
        learner.normalization,
        learner.observation,
        learner.key,
        config,
    )
    policy_observation = observation
    if config.observation_normalization:
        policy_observation = normalize_observation(
            normalization,
            observation,
            config.observation_normalization_epsilon,
        )
    with torch.no_grad():
        _, last_value = learner.train_state.apply_fn(
            learner.train_state.params,
            policy_observation,
        )
    train_state, learning_rate, optimization_metrics = update(
        learner.train_state,
        batch,
        last_value,
        key,
        learner.learning_rate,
        config.ppo,
    )
    learner = replace(
        learner,
        train_state=train_state,
        normalization=normalization,
        observation=observation,
        key=key,
        learning_rate=learning_rate,
        iteration=learner.iteration + 1,
    )
    return learner, IterationMetrics(
        rollout=rollout_metrics,
        optimization=optimization_metrics,
    )
