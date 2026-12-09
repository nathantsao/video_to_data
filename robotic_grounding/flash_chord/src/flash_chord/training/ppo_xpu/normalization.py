# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch observation normalization matching RSL-RL semantics on CPU and XPU.

Port of ``flash_chord.training.ppo.normalization`` (Flax + JAX). Deviations:

- The state is an ``nn.Module`` with buffers ``running_mean``, ``running_variance``
  and ``count`` instead of an immutable Flax dataclass.
- ``update_normalization`` updates the buffers in place and returns the same state.
  The JAX version returned a new state.
- ``count`` is ``torch.int64`` (torch's convention) instead of ``int32``.
- ``torch.var`` is called with ``unbiased=False`` to match ``jnp.var`` (population variance).
- The ``jax.jit`` wrappers are dropped.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class NormalizationState(nn.Module):
    """Device-resident running population moments."""

    running_mean: Tensor
    running_variance: Tensor
    count: Tensor

    def __init__(self, observation_dim: int) -> None:
        super().__init__()
        self.register_buffer("running_mean", torch.zeros((observation_dim,), dtype=torch.float32))
        self.register_buffer("running_variance", torch.ones((observation_dim,), dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))


def create_normalization_state(observation_dim: int) -> NormalizationState:
    """Create the zero-mean, unit-variance state used by RSL-RL."""
    if observation_dim <= 0:
        raise ValueError(f"observation_dim must be positive, got {observation_dim}")
    return NormalizationState(observation_dim)


@torch.no_grad()
def update_normalization(state: NormalizationState, observation: Tensor) -> NormalizationState:
    """Merge one observation batch into the running population moments in place."""
    batch_count = observation.shape[0]
    count = state.count + batch_count
    rate = batch_count / count.to(observation.dtype)
    batch_mean = observation.mean(dim=0)
    batch_variance = observation.var(dim=0, unbiased=False)
    delta_mean = batch_mean - state.running_mean
    mean = state.running_mean + rate * delta_mean
    variance = state.running_variance + rate * (
        batch_variance - state.running_variance + delta_mean * (batch_mean - mean)
    )
    state.running_mean.copy_(mean)
    state.running_variance.copy_(variance)
    state.count.copy_(count)
    return state


def normalize_observation(
    state: NormalizationState,
    observation: Tensor,
    epsilon: float = 1.0e-2,
) -> Tensor:
    """Normalize observations with RSL-RL's standard-deviation epsilon."""
    return (observation - state.running_mean) / (torch.sqrt(state.running_variance) + epsilon)
