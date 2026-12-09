# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On-device rollout collection for the torch PPO path on Intel CPU and XPU.

Port of ``flash_chord.training.ppo.rollout`` (JAX). Deviations:

- ``jax.jit`` is dropped from ``sample_action``.
- ``jax.random.split`` is replaced by a stateful CPU ``torch.Generator`` that is passed as ``key``
  and advanced in place. Action noise is drawn on CPU and moved to the device, so the sampled
  actions do not match the JAX random stream.
- ``policy.sample(seed=key)`` is computed as ``mean + stddev * noise``, equivalent to
  ``Normal.rsample`` for the diagonal Gaussian.
- ``policy.mean()``/``policy.stddev()`` are properties.
- ``update_normalization`` mutates the running statistics in place. The returned normalization
  is the same object that was passed in, not a new state.
- ``RolloutMetrics`` and ``RolloutBatch`` are frozen dataclasses instead of flax dataclasses.
- ``jnp.array(x, copy=True)`` becomes ``Tensor.clone()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

from flash_chord.training.ppo_xpu.algorithm import RolloutBatch, TrainState
from flash_chord.training.ppo_xpu.config import TrainingConfig
from flash_chord.training.ppo_xpu.normalization import (
    NormalizationState,
    normalize_observation,
    update_normalization,
)

if TYPE_CHECKING:
    from flash_chord.training.torch_environment import TorchVectorStep


class TorchVectorEnv(Protocol):
    """Environment surface consumed by ``collect_rollout``."""

    world_count: int
    observation_dim: int
    action_dim: int

    def reset(self) -> Tensor: ...

    def step(self, action: Tensor) -> TorchVectorStep: ...


@dataclass(frozen=True)
class RolloutMetrics:
    """Device-resident aggregate rollout metrics."""

    mean_step_reward: Tensor
    reference_end_count: Tensor
    episode_return_sum: Tensor
    episode_length_sum: Tensor
    episode_reference_progress_sum: Tensor
    episode_count: Tensor
    action_mean_abs_mean: Tensor
    action_std_mean: Tensor
    objective_term_mean: Tensor | None = None
    termination_cause_count: Tensor | None = None
    tracking_error_mean: Tensor | None = None


@torch.no_grad()
def sample_action(state: TrainState, observation: Tensor, key: torch.Generator):
    """Sample one action batch and return its behavior-policy statistics."""
    policy, value = state.apply_fn(state.params, observation)
    mean = policy.mean
    stddev = policy.stddev
    noise = torch.randn(tuple(mean.shape), generator=key).to(device=mean.device, dtype=mean.dtype)
    action = mean + stddev * noise
    return action, policy.log_prob(action), value, mean, stddev


def collect_rollout(
    env: TorchVectorEnv,
    state: TrainState,
    normalization: NormalizationState,
    observation: Tensor,
    key: torch.Generator,
    config: TrainingConfig,
) -> tuple[RolloutBatch, Tensor, NormalizationState, torch.Generator, RolloutMetrics]:
    """Collect one time-major on-policy rollout without host array transfers."""
    observations: list[Tensor] = []
    actions: list[Tensor] = []
    log_probabilities: list[Tensor] = []
    values: list[Tensor] = []
    rewards: list[Tensor] = []
    dones: list[Tensor] = []
    action_means: list[Tensor] = []
    action_stds: list[Tensor] = []
    raw_rewards: list[Tensor] = []
    reference_end_counts: list[Tensor] = []
    episode_returns: list[Tensor] = []
    episode_lengths: list[Tensor] = []
    episode_reference_progress: list[Tensor] = []
    episode_counts: list[Tensor] = []
    objective_terms: list[Tensor] = []
    termination_causes: list[Tensor] = []
    tracking_errors: list[Tensor] = []

    for _ in range(config.rollout_steps):
        raw_observation = observation.clone()
        policy_observation = raw_observation
        if config.observation_normalization:
            policy_observation = normalize_observation(
                normalization,
                raw_observation,
                config.observation_normalization_epsilon,
            )
        action, log_probability, value, action_mean, action_std = sample_action(
            state,
            policy_observation,
            key,
        )
        transition = env.step(action)
        next_observation = transition.observation.clone()
        reward = transition.reward.clone()
        terminated = transition.terminated.clone()
        truncated = transition.truncated.clone()
        done = torch.maximum(terminated, truncated).to(torch.float32)
        reference_end = torch.logical_and(truncated.bool(), torch.logical_not(terminated.bool()))
        reward = reward + config.ppo.discount * value * reference_end.to(torch.float32)

        observations.append(policy_observation)
        actions.append(action)
        log_probabilities.append(log_probability)
        values.append(value)
        rewards.append(reward)
        dones.append(done)
        action_means.append(action_mean)
        action_stds.append(action_std)
        raw_rewards.append(transition.reward.mean())
        reference_end_counts.append(reference_end.sum())
        completed = transition.episode_length > 0
        episode_returns.append(torch.where(completed, transition.episode_return, 0.0).sum())
        episode_lengths.append(torch.where(completed, transition.episode_length, 0).sum())
        episode_reference_progress.append(torch.where(completed, transition.episode_reference_progress, 0.0).sum())
        episode_counts.append(completed.sum())
        if transition.objective_terms is not None:
            objective_terms.append(transition.objective_terms.clone())
        if transition.termination_causes is not None:
            remaining = terminated.bool()
            exclusive_causes: list[Tensor] = []
            for cause in torch.movedim(transition.termination_causes.clone(), -1, 0):
                selected = torch.logical_and(remaining, cause.bool())
                exclusive_causes.append(selected)
                remaining = torch.logical_and(remaining, torch.logical_not(selected))
            termination_causes.append(torch.stack(exclusive_causes, dim=-1))
        if transition.tracking_errors is not None:
            tracking_errors.append(transition.tracking_errors.clone())

        if config.observation_normalization:
            normalization = update_normalization(normalization, next_observation)
        observation = next_observation

    batch = RolloutBatch(
        observation=torch.stack(observations),
        action=torch.stack(actions),
        log_probability=torch.stack(log_probabilities),
        value=torch.stack(values),
        reward=torch.stack(rewards),
        done=torch.stack(dones),
        action_mean=torch.stack(action_means),
        action_std=torch.stack(action_stds),
    )
    stacked_action_means = torch.stack(action_means)
    stacked_action_stds = torch.stack(action_stds)
    metrics = RolloutMetrics(
        mean_step_reward=torch.stack(raw_rewards).mean(),
        reference_end_count=torch.stack(reference_end_counts).sum(),
        episode_return_sum=torch.stack(episode_returns).sum(),
        episode_length_sum=torch.stack(episode_lengths).sum(),
        episode_reference_progress_sum=torch.stack(episode_reference_progress).sum(),
        episode_count=torch.stack(episode_counts).sum(),
        action_mean_abs_mean=torch.abs(stacked_action_means).mean(),
        action_std_mean=stacked_action_stds.mean(),
        objective_term_mean=torch.stack(objective_terms).mean(dim=(0, 1)) if objective_terms else None,
        termination_cause_count=(torch.stack(termination_causes).sum(dim=(0, 1)) if termination_causes else None),
        tracking_error_mean=torch.stack(tracking_errors).mean(dim=(0, 1)) if tracking_errors else None,
    )
    return batch, observation, normalization, key, metrics
