# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch actor-critic model for continuous residual actions on CPU and XPU.

Port of ``flash_chord.training.ppo.network`` (Flax + distrax). Deviations:

- ``distrax.MultivariateNormalDiag`` is replaced by
  ``torch.distributions.Independent(Normal(...), 1)``. Its ``mean`` and
  ``stddev`` are properties, not methods.
- Flax infers the input width of ``nn.Dense`` at call time. The torch ``Dense``
  uses ``LazyModuleMixin`` for the same behaviour.
- Parameter layout follows Flax: ``kernel`` has shape ``(in, out)`` and ``bias``
  has shape ``(out,)``. Submodules are named ``Dense_0``, ``Dense_1``, ... in the
  same call order Flax uses, and the state dict keys match the Flax parameter
  tree (``Dense_i.kernel``, ``Dense_i.bias``, ``log_std``).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Independent, Normal
from torch.nn.parameter import UninitializedParameter
from torch.nn.modules.lazy import LazyModuleMixin

from flash_chord.training.ppo.config import NetworkConfig


class Dense(LazyModuleMixin, nn.Module):
    """Flax-layout dense layer: ``y = x @ kernel + bias`` with ``kernel`` ``(in, out)``."""

    kernel: UninitializedParameter
    bias: UninitializedParameter

    def __init__(self, out_features: int, kernel_init: Callable[[Tensor], None]) -> None:
        super().__init__()
        self.out_features = out_features
        self._kernel_init = kernel_init
        self.kernel = UninitializedParameter()
        self.bias = UninitializedParameter()

    def initialize_parameters(self, x: Tensor) -> None:
        if self.has_uninitialized_params():
            in_features = x.shape[-1]
            self.kernel.materialize((in_features, self.out_features), device=x.device, dtype=x.dtype)
            self.bias.materialize((self.out_features,), device=x.device, dtype=x.dtype)
            self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.has_uninitialized_params():
            return
        with torch.no_grad():
            self._kernel_init(self.kernel)
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.kernel + self.bias


def _orthogonal(gain: float) -> Callable[[Tensor], None]:
    def init(weight: Tensor) -> None:
        nn.init.orthogonal_(weight, gain)

    return init


def _zeros(weight: Tensor) -> None:
    nn.init.zeros_(weight)


class ActorCritic(nn.Module):
    """Separate actor/critic trunks with a state-independent diagonal Gaussian."""

    def __init__(self, action_dim: int, config: NetworkConfig) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.config = config
        trunk_gain = math.sqrt(2.0)

        index = 0
        self._actor_names: list[str] = []
        for width in config.actor_hidden_dims:
            name = f"Dense_{index}"
            setattr(self, name, Dense(width, _orthogonal(trunk_gain)))
            self._actor_names.append(name)
            index += 1

        if config.actor_output_gain > 0.0:
            action_init = _orthogonal(config.actor_output_gain)
        else:
            action_init = _zeros
        self._action_mean_name = f"Dense_{index}"
        setattr(self, self._action_mean_name, Dense(action_dim, action_init))
        index += 1

        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(config.initial_noise_std)))

        self._critic_names: list[str] = []
        for width in config.critic_hidden_dims:
            name = f"Dense_{index}"
            setattr(self, name, Dense(width, _orthogonal(trunk_gain)))
            self._critic_names.append(name)
            index += 1

        self._value_name = f"Dense_{index}"
        setattr(self, self._value_name, Dense(1, _orthogonal(1.0)))

    def forward(self, observation: Tensor) -> tuple[Independent, Tensor]:
        actor = observation
        for name in self._actor_names:
            actor = F.elu(getattr(self, name)(actor))
        action_mean = getattr(self, self._action_mean_name)(actor)
        policy = Independent(Normal(action_mean, torch.exp(self.log_std)), 1)

        critic = observation
        for name in self._critic_names:
            critic = F.elu(getattr(self, name)(critic))
        value = getattr(self, self._value_name)(critic)[..., 0]
        return policy, value
