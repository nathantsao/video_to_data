# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive FlashSAC reward scaling with upstream running-moment semantics.

Port of ``flash_chord.training.flash_sac.reward_normalization``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class RunningMomentsState:
    """Float32 running population moments."""

    mean: torch.Tensor
    variance: torch.Tensor
    count: torch.Tensor


@dataclass(frozen=True)
class RewardNormalizerState:
    """Per-world discounted-return state and global scaling statistics."""

    discounted_return: torch.Tensor
    maximum_absolute_return: torch.Tensor
    moments: RunningMomentsState


def create_reward_normalizer(world_count: int, device: torch.device | None = None) -> RewardNormalizerState:
    """Create fixed-shape float32 state on ``device``."""
    if world_count <= 0:
        raise ValueError(f"world_count must be positive, got {world_count}")
    return RewardNormalizerState(
        discounted_return=torch.zeros((world_count,), dtype=torch.float32, device=device),
        maximum_absolute_return=torch.zeros((), dtype=torch.float32, device=device),
        moments=RunningMomentsState(
            mean=torch.zeros((), dtype=torch.float32, device=device),
            variance=torch.ones((), dtype=torch.float32, device=device),
            count=torch.zeros((), dtype=torch.float32, device=device),
        ),
    )


def update_running_moments(
    state: RunningMomentsState,
    samples: torch.Tensor,
    epsilon: float = 1.0e-4,
) -> RunningMomentsState:
    """Merge one vector batch using biased variance and upstream's epsilon ordering."""
    if samples.dim() != 1 or samples.shape[0] == 0:
        raise ValueError(f"running-moment samples must be a non-empty vector, got {tuple(samples.shape)}")
    if samples.dtype != torch.float32:
        raise TypeError(f"running-moment samples must be float32, got {samples.dtype}")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(f"epsilon must be finite and positive, got {epsilon}")

    sample_mean = samples.mean()
    sample_variance = samples.var(unbiased=False)
    sample_count = torch.tensor(float(samples.shape[0]), dtype=torch.float32, device=samples.device)
    delta = sample_mean - state.mean
    total_count = state.count + sample_count
    ratio = sample_count / total_count
    mean = state.mean + delta * ratio
    previous_moment = state.variance * (state.count + epsilon)
    sample_moment = sample_variance * sample_count
    combined_moment = previous_moment + sample_moment + torch.square(delta) * state.count * ratio
    variance = combined_moment / total_count
    return RunningMomentsState(mean=mean, variance=variance, count=total_count)


def update_reward_normalizer(
    state: RewardNormalizerState,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    *,
    discount: float,
    moments_epsilon: float = 1.0e-4,
) -> RewardNormalizerState:
    """Update once from one collected vector transition, including replay warm-up."""
    expected = tuple(state.discounted_return.shape)
    for name, value, dtype in (
        ("reward", reward, torch.float32),
        ("terminated", terminated, torch.bool),
        ("truncated", truncated, torch.bool),
    ):
        if tuple(value.shape) != expected:
            raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {expected}")
        if value.dtype != dtype:
            raise TypeError(f"{name} has dtype {value.dtype}; expected {dtype}")
    if not math.isfinite(discount) or not 0.0 < discount <= 1.0:
        raise ValueError(f"discount must be finite and in (0, 1], got {discount}")

    done = terminated | truncated
    discounted_return = discount * (~done).float() * state.discounted_return + reward
    maximum_absolute_return = torch.maximum(state.maximum_absolute_return, discounted_return.abs().max())
    moments = update_running_moments(state.moments, discounted_return, moments_epsilon)
    return RewardNormalizerState(
        discounted_return=discounted_return,
        maximum_absolute_return=maximum_absolute_return,
        moments=moments,
    )


def reward_scale_denominator(
    state: RewardNormalizerState,
    *,
    bound: float,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Return the larger of variance scaling and the lifetime return bound."""
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"bound must be finite and positive, got {bound}")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(f"epsilon must be finite and positive, got {epsilon}")
    variance_denominator = torch.sqrt(state.moments.variance + epsilon)
    bound_denominator = state.maximum_absolute_return / bound
    return torch.maximum(variance_denominator, bound_denominator)


def normalize_rewards(
    state: RewardNormalizerState,
    rewards: torch.Tensor,
    *,
    bound: float,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Scale replay rewards without clipping, matching upstream FlashSAC."""
    if rewards.dtype != torch.float32:
        raise TypeError(f"rewards must be float32, got {rewards.dtype}")
    return rewards / reward_scale_denominator(state, bound=bound, epsilon=epsilon)
