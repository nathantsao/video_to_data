# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch FlashSAC actor, categorical double critic, and constrained layers.

Mirrors ``flash_chord.training.flash_sac.network`` (Flax). Parameter and buffer names
match the Flax tree (``unit_kernel`` stored as ``(in, out)``, ``running_mean`` and
``running_variance`` buffers), so a Flax ``params`` plus ``batch_stats`` tree loads into
these modules with ``load_state_dict`` and no renaming.

Configuration objects are duck-typed: any object exposing the ``NetworkConfig`` field names
of the JAX package (``actor_blocks``, ``critic_hidden_dim``, ...) is accepted.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
from torch import nn
import torch.nn.functional as F


class ActorDistribution(NamedTuple):
    """Parameters of the actor's unsquashed diagonal Gaussian."""

    mean: torch.Tensor
    log_std: torch.Tensor
    std: torch.Tensor


class PolicySample(NamedTuple):
    """One reparameterized sample."""

    action: torch.Tensor
    raw_action: torch.Tensor
    log_probability: torch.Tensor


class CategoricalCriticOutput(NamedTuple):
    """Expected values and categorical distributions for every critic."""

    q: torch.Tensor
    logits: torch.Tensor
    log_probability: torch.Tensor


def _orthogonal_(tensor: torch.Tensor) -> None:
    with torch.no_grad():
        nn.init.orthogonal_(tensor)


class UnitLinear(nn.Module):
    """Bias-free low-precision matrix multiply with a float32 residual output."""

    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dtype = dtype
        self.unit_kernel = nn.Parameter(torch.empty(in_features, out_features))
        _orthogonal_(self.unit_kernel)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.matmul(value.to(self.dtype), self.unit_kernel.to(self.dtype)).float()


class GainedUnitLinear(nn.Module):
    """Unit-direction projection with an independent trainable gain per output."""

    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dtype = dtype
        self.unit_kernel = nn.Parameter(torch.empty(in_features, out_features))
        _orthogonal_(self.unit_kernel)
        self.gain = nn.Parameter(torch.zeros(out_features))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        direction = torch.matmul(value.to(self.dtype), self.unit_kernel.to(self.dtype)).float()
        return direction * self.gain


class DenseNoBias(nn.Module):
    """Zero-initialized bias-free linear head matching ``flax.linen.Dense(use_bias=False)``."""

    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dtype = dtype
        self.kernel = nn.Parameter(torch.zeros(in_features, out_features))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.matmul(value.to(self.dtype), self.kernel.to(self.dtype)).float()


class EnsembleUnitLinear(nn.Module):
    """Independent low-precision projections with float32 residual outputs."""

    def __init__(
        self,
        ensemble_size: int,
        in_features: int,
        out_features: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.dtype = dtype
        self.unit_kernel = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        with torch.no_grad():
            for member in range(ensemble_size):
                nn.init.orthogonal_(self.unit_kernel[member])

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.dim() != 3 or value.shape[0] != self.ensemble_size:
            raise ValueError(
                f"ensemble linear input must have shape ({self.ensemble_size}, batch, features), got {tuple(value.shape)}"
            )
        return torch.einsum("qbi,qio->qbo", value.to(self.dtype), self.unit_kernel.to(self.dtype)).float()


def _batch_norm(
    value: torch.Tensor,
    module: nn.Module,
    *,
    batch_dim: int,
    training: bool,
) -> torch.Tensor:
    """Batch normalization with biased batch variance and unbiased running variance (JAX semantics)."""
    value_f32 = value.float()
    if training:
        batch_size = value.shape[batch_dim]
        if batch_size <= 1:
            raise ValueError("training batch normalization requires at least two samples")
        mean = value_f32.mean(dim=batch_dim)
        variance = value_f32.var(dim=batch_dim, unbiased=False)
        unbiased_variance = variance * (batch_size / (batch_size - 1))
        keep_rate = 1.0 - module.update_rate
        with torch.no_grad():
            module.running_mean.mul_(keep_rate).add_(mean.detach(), alpha=module.update_rate)
            module.running_variance.mul_(keep_rate).add_(unbiased_variance.detach(), alpha=module.update_rate)
    else:
        mean = module.running_mean
        variance = module.running_variance
    mean = mean.unsqueeze(batch_dim)
    variance = variance.unsqueeze(batch_dim)
    normalized = (value_f32 - mean) * torch.rsqrt(variance + module.epsilon)
    return normalized * module.unit_scale.unsqueeze(batch_dim) + module.unit_bias.unsqueeze(batch_dim)


class UnitBatchNorm(nn.Module):
    """Batch normalization whose affine pair is projected to norm ``sqrt(features)``."""

    def __init__(
        self,
        features: int,
        update_rate: float = 0.01,
        epsilon: float = 1.0e-5,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.update_rate = update_rate
        self.epsilon = epsilon
        self.dtype = dtype
        self.unit_scale = nn.Parameter(torch.ones(features))
        self.unit_bias = nn.Parameter(torch.zeros(features))
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_variance", torch.ones(features))

    def forward(self, value: torch.Tensor, *, training: bool) -> torch.Tensor:
        if value.dim() != 2:
            raise ValueError(f"actor batch normalization expects rank two, got {tuple(value.shape)}")
        return _batch_norm(value, self, batch_dim=0, training=training)


class EnsembleUnitBatchNorm(nn.Module):
    """Per-critic batch normalization without cross-critic statistics."""

    def __init__(
        self,
        ensemble_size: int,
        features: int,
        update_rate: float = 0.01,
        epsilon: float = 1.0e-5,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.update_rate = update_rate
        self.epsilon = epsilon
        self.dtype = dtype
        self.unit_scale = nn.Parameter(torch.ones(ensemble_size, features))
        self.unit_bias = nn.Parameter(torch.zeros(ensemble_size, features))
        self.register_buffer("running_mean", torch.zeros(ensemble_size, features))
        self.register_buffer("running_variance", torch.ones(ensemble_size, features))

    def forward(self, value: torch.Tensor, *, training: bool) -> torch.Tensor:
        if value.dim() != 3 or value.shape[0] != self.ensemble_size:
            raise ValueError(
                f"critic batch normalization expects ({self.ensemble_size}, batch, features), "
                f"got {tuple(value.shape)}"
            )
        return _batch_norm(value, self, batch_dim=1, training=training)


class UnitRMSNorm(nn.Module):
    """RMS normalization with a projected scale vector."""

    def __init__(self, features: int, epsilon: float = 1.0e-6, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.dtype = dtype
        self.rms_scale = nn.Parameter(torch.ones(features))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value_f32 = value.float()
        rms = torch.sqrt(torch.mean(torch.square(value_f32), dim=-1, keepdim=True) + self.epsilon)
        return value_f32 / rms * self.rms_scale


class EnsembleUnitRMSNorm(nn.Module):
    """Per-critic RMS normalization with projected scale vectors."""

    def __init__(
        self,
        ensemble_size: int,
        features: int,
        epsilon: float = 1.0e-6,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.epsilon = epsilon
        self.dtype = dtype
        self.rms_scale = nn.Parameter(torch.ones(ensemble_size, features))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.dim() != 3 or value.shape[0] != self.ensemble_size:
            raise ValueError(f"critic RMS normalization received invalid shape {tuple(value.shape)}")
        value_f32 = value.float()
        rms = torch.sqrt(torch.mean(torch.square(value_f32), dim=-1, keepdim=True) + self.epsilon)
        return value_f32 / rms * self.rms_scale.unsqueeze(1)


class Block(nn.Module):
    """Actor inverted residual block."""

    def __init__(self, hidden_dim: int, expansion: int, config: Any, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        expanded = hidden_dim * expansion
        self.expand = UnitLinear(hidden_dim, expanded, dtype)
        self.expand_norm = UnitBatchNorm(expanded, config.batch_norm_update_rate, config.batch_norm_epsilon, dtype)
        self.contract = UnitLinear(expanded, hidden_dim, dtype)
        self.contract_norm = UnitBatchNorm(hidden_dim, config.batch_norm_update_rate, config.batch_norm_epsilon, dtype)

    def forward(self, value: torch.Tensor, *, training: bool) -> torch.Tensor:
        residual = value
        value = self.expand(value)
        value = self.expand_norm(value, training=training)
        value = F.relu(value)
        value = self.contract(value)
        value = self.contract_norm(value, training=training)
        return F.relu(value) + residual


class EnsembleBlock(nn.Module):
    """Fused distributional-critic inverted residual block."""

    def __init__(self, config: Any, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        hidden = config.critic_hidden_dim
        expanded = hidden * config.expansion
        count = config.critic_count
        self.expand = EnsembleUnitLinear(count, hidden, expanded, dtype)
        self.expand_norm = EnsembleUnitBatchNorm(
            count, expanded, config.batch_norm_update_rate, config.batch_norm_epsilon, dtype
        )
        self.contract = EnsembleUnitLinear(count, expanded, hidden, dtype)
        self.contract_norm = EnsembleUnitBatchNorm(
            count, hidden, config.batch_norm_update_rate, config.batch_norm_epsilon, dtype
        )

    def forward(self, value: torch.Tensor, *, training: bool) -> torch.Tensor:
        residual = value
        value = self.expand(value)
        value = self.expand_norm(value, training=training)
        value = F.relu(value)
        value = self.contract(value)
        value = self.contract_norm(value, training=training)
        return F.relu(value) + residual


class Actor(nn.Module):
    """Tanh-Gaussian FlashSAC actor."""

    def __init__(self, observation_dim: int, action_dim: int, config: Any, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.config = config
        self.action_dim = action_dim
        self.dtype = dtype
        hidden = config.actor_hidden_dim
        self.input_norm = UnitBatchNorm(observation_dim, config.batch_norm_update_rate, config.batch_norm_epsilon, dtype)
        self.embed = UnitLinear(observation_dim, hidden, dtype)
        for block_index in range(config.actor_blocks):
            setattr(self, f"block_{block_index}", Block(hidden, config.expansion, config, dtype))
        self.block_count = config.actor_blocks
        self.post_norm = UnitRMSNorm(hidden, config.rms_norm_epsilon, dtype)

        if config.actor_head_mode == "upstream":
            self.mean = UnitLinear(hidden, action_dim, dtype)
            self.log_std = UnitLinear(hidden, action_dim, dtype)
            self.head_bias_dtype = dtype
            log_std_bias_value = 0.0
        else:
            if config.residual_mean_head == "unit_gain":
                self.mean = GainedUnitLinear(hidden, action_dim, dtype)
            else:
                self.mean = DenseNoBias(hidden, action_dim, dtype)
            self.log_std = GainedUnitLinear(hidden, action_dim, dtype)
            self.head_bias_dtype = torch.float32
            initial_log_std = math.log(config.initial_normalized_std)
            normalized_log_std = (
                2.0 * (initial_log_std - config.log_std_min) / (config.log_std_max - config.log_std_min) - 1.0
            )
            log_std_bias_value = math.atanh(normalized_log_std)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.log_std_bias = nn.Parameter(torch.full((action_dim,), float(log_std_bias_value)))

    def forward(self, observation: torch.Tensor, *, training: bool) -> ActorDistribution:
        config = self.config
        value = self.input_norm(observation, training=training)
        value = self.embed(value)
        for block_index in range(self.block_count):
            value = getattr(self, f"block_{block_index}")(value, training=training)
        value = self.post_norm(value)
        mean = self.mean(value)
        raw_log_std = self.log_std(value)
        mean = mean + self.mean_bias.to(self.head_bias_dtype)
        raw_log_std = raw_log_std + self.log_std_bias.to(self.head_bias_dtype)
        log_std = config.log_std_min + (
            (config.log_std_max - config.log_std_min) * 0.5 * (1.0 + torch.tanh(raw_log_std))
        )
        return ActorDistribution(mean=mean, log_std=log_std, std=torch.exp(log_std))


class Critic(nn.Module):
    """Fused ensemble of categorical action-value critics."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        value_min: float,
        value_max: float,
        config: Any,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.config = config
        self.value_min = value_min
        self.value_max = value_max
        input_dim = observation_dim + action_dim
        count = config.critic_count
        hidden = config.critic_hidden_dim
        self.input_norm = EnsembleUnitBatchNorm(
            count, input_dim, config.batch_norm_update_rate, config.batch_norm_epsilon, dtype
        )
        self.embed = EnsembleUnitLinear(count, input_dim, hidden, dtype)
        for block_index in range(config.critic_blocks):
            setattr(self, f"block_{block_index}", EnsembleBlock(config, dtype))
        self.block_count = config.critic_blocks
        self.post_norm = EnsembleUnitRMSNorm(count, hidden, config.rms_norm_epsilon, dtype)
        self.categorical = EnsembleUnitLinear(count, hidden, config.atom_count, dtype)
        self.categorical_bias = nn.Parameter(torch.zeros(count, config.atom_count))

    def forward(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        *,
        training: bool,
    ) -> CategoricalCriticOutput:
        if observation.dim() != 2 or action.dim() != 2 or observation.shape[0] != action.shape[0]:
            raise ValueError(
                "critic expects matching rank-two observation/action batches, "
                f"got {tuple(observation.shape)}/{tuple(action.shape)}"
            )
        value = torch.cat((observation, action), dim=-1)
        value = value.unsqueeze(0).expand(self.config.critic_count, -1, -1)
        value = self.input_norm(value, training=training)
        value = self.embed(value)
        for block_index in range(self.block_count):
            value = getattr(self, f"block_{block_index}")(value, training=training)
        value = self.post_norm(value)
        logits = self.categorical(value) + self.categorical_bias.unsqueeze(1)
        log_probability = F.log_softmax(logits, dim=-1)
        atom_width = (self.value_max - self.value_min) / (self.config.atom_count - 1)
        support = self.value_min + atom_width * torch.arange(
            self.config.atom_count, dtype=torch.float32, device=logits.device
        )
        q = torch.sum(torch.exp(log_probability) * support, dim=-1)
        return CategoricalCriticOutput(q=q, logits=logits, log_probability=log_probability)


def safe_tanh_log_det_jacobian(raw_action: torch.Tensor) -> torch.Tensor:
    """Stable elementwise log absolute determinant of the tanh Jacobian."""
    return 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))


def policy_sample_from_noise(
    distribution: ActorDistribution,
    noise: torch.Tensor,
    *,
    action_transform: str,
    action_scale: float,
) -> PolicySample:
    """Transform an explicit Gaussian sample into the environment's action coordinates."""
    if noise.shape != distribution.mean.shape:
        raise ValueError(f"noise has shape {tuple(noise.shape)}; expected {tuple(distribution.mean.shape)}")
    if action_transform not in {"tanh", "identity"}:
        raise ValueError(f"unsupported action transform {action_transform!r}")
    if not math.isfinite(action_scale) or action_scale <= 0.0:
        raise ValueError(f"action_scale must be positive and finite, got {action_scale}")
    raw_action = distribution.mean + distribution.std * noise
    normal_log_probability = -0.5 * (torch.square(noise) + 2.0 * distribution.log_std + math.log(2.0 * math.pi))
    if action_transform == "tanh":
        action = torch.tanh(raw_action) * action_scale
        log_jacobian = safe_tanh_log_det_jacobian(raw_action) + math.log(action_scale)
    else:
        action = raw_action * action_scale
        log_jacobian = torch.full_like(raw_action, math.log(action_scale))
    log_probability = torch.sum(normal_log_probability - log_jacobian, dim=-1)
    return PolicySample(action=action, raw_action=raw_action, log_probability=log_probability)


def sample_policy(
    distribution: ActorDistribution,
    *,
    action_transform: str,
    action_scale: float,
    generator: torch.Generator | None = None,
) -> PolicySample:
    """Draw one reparameterized action using the configured environment transform."""
    noise = torch.randn(
        distribution.mean.shape,
        dtype=distribution.mean.dtype,
        device=distribution.mean.device,
        generator=generator,
    )
    return policy_sample_from_noise(
        distribution,
        noise,
        action_transform=action_transform,
        action_scale=action_scale,
    )


def deterministic_action(
    distribution: ActorDistribution,
    *,
    action_transform: str = "tanh",
    action_scale: float = 1.0,
) -> torch.Tensor:
    """Return the transformed actor mean in environment action coordinates."""
    if action_transform == "tanh":
        return torch.tanh(distribution.mean) * action_scale
    if action_transform == "identity":
        return distribution.mean * action_scale
    raise ValueError(f"unsupported action transform {action_transform!r}")


@torch.no_grad()
def project_unit_parameters(module: nn.Module, epsilon: float = 1.0e-8) -> None:
    """Project unit-linear and normalization parameters onto their constraints, in place."""
    for submodule in module.modules():
        if hasattr(submodule, "unit_kernel"):
            kernel = submodule.unit_kernel
            norm = torch.linalg.norm(kernel, dim=-2, keepdim=True)
            kernel.div_(torch.clamp(norm, min=epsilon))
        if hasattr(submodule, "unit_scale") and hasattr(submodule, "unit_bias"):
            scale = submodule.unit_scale
            bias = submodule.unit_bias
            feature_count = scale.shape[-1]
            squared_norm = torch.sum(torch.square(scale) + torch.square(bias), dim=-1, keepdim=True)
            factor = math.sqrt(feature_count) * torch.rsqrt(squared_norm + epsilon)
            scale.mul_(factor)
            bias.mul_(factor)
        if hasattr(submodule, "rms_scale"):
            scale = submodule.rms_scale
            feature_count = scale.shape[-1]
            squared_norm = torch.sum(torch.square(scale), dim=-1, keepdim=True)
            scale.mul_(math.sqrt(feature_count) * torch.rsqrt(squared_norm + epsilon))
