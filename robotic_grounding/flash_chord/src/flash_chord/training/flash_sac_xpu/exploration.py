# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Global zeta-repeated action noise used by FlashSAC collection.

Port of ``flash_chord.training.flash_sac.exploration``. The repeat counters are host-side ints;
the noise tensor stays on device.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from flash_chord.training.flash_sac_xpu.network import Actor, deterministic_action


@dataclass
class ExplorationState:
    """Cached vector-batch noise and its shared repeat counters."""

    noise: torch.Tensor
    repeat_count: int
    repeat_length: int


def create_exploration(
    world_count: int,
    action_dim: int,
    device: torch.device | None = None,
) -> ExplorationState:
    """Create fixed-shape exploration state; the first stochastic call renews it."""
    if world_count <= 0 or action_dim <= 0:
        raise ValueError(f"world_count and action_dim must be positive, got {world_count} and {action_dim}")
    return ExplorationState(
        noise=torch.zeros((world_count, action_dim), dtype=torch.float32, device=device),
        repeat_count=0,
        repeat_length=0,
    )


def truncated_zeta_cdf(exponent: float, maximum_repeat: int, device: torch.device | None = None) -> torch.Tensor:
    """Return the normalized float32 CDF for repeat lengths ``1..maximum_repeat``."""
    if not math.isfinite(exponent) or exponent <= 0.0:
        raise ValueError(f"exponent must be finite and positive, got {exponent}")
    if maximum_repeat <= 0:
        raise ValueError(f"maximum_repeat must be positive, got {maximum_repeat}")
    lengths = torch.arange(1, maximum_repeat + 1, dtype=torch.float32, device=device)
    probability = lengths ** (-exponent)
    return torch.cumsum(probability / probability.sum(), dim=0)


def repeat_length_from_uniform(cdf: torch.Tensor, uniform: torch.Tensor) -> int:
    """Match upstream's literal first-true argmax, including its all-false fallback."""
    if cdf.dim() != 1 or cdf.shape[0] == 0:
        raise ValueError(f"cdf must be a non-empty vector, got {tuple(cdf.shape)}")
    if cdf.dtype != torch.float32:
        raise TypeError(f"cdf must be float32, got {cdf.dtype}")
    return int(torch.argmax((uniform < cdf).to(torch.int32)).item()) + 1


def apply_repeated_noise(
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
    state: ExplorationState,
    candidate_noise: torch.Tensor,
    candidate_repeat_length: int,
    *,
    noise_scale: float,
    action_transform: str = "tanh",
    action_scale: float = 1.0,
) -> tuple[torch.Tensor, ExplorationState]:
    """Select or retain one global noise tensor and return transformed actions."""
    expected = tuple(mean.shape)
    for name, value in (
        ("standard_deviation", standard_deviation),
        ("state.noise", state.noise),
        ("candidate_noise", candidate_noise),
    ):
        if tuple(value.shape) != expected:
            raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {expected}")
        if value.dtype != torch.float32:
            raise TypeError(f"{name} has dtype {value.dtype}; expected float32")
    if mean.dtype != torch.float32:
        raise TypeError(f"mean has dtype {mean.dtype}; expected float32")
    if not math.isfinite(noise_scale) or noise_scale < 0.0:
        raise ValueError(f"noise_scale must be finite and non-negative, got {noise_scale}")

    renew = state.repeat_count == 0 or state.repeat_count >= state.repeat_length
    noise = candidate_noise if renew else state.noise
    repeat_length = candidate_repeat_length if renew else state.repeat_length
    repeat_count = (0 if renew else state.repeat_count) + 1
    raw_action = mean + standard_deviation * noise * noise_scale
    if action_transform == "tanh":
        action = torch.tanh(raw_action) * action_scale
    elif action_transform == "identity":
        action = raw_action * action_scale
    else:
        raise ValueError(f"unsupported action transform {action_transform!r}")
    return action, ExplorationState(noise=noise, repeat_count=repeat_count, repeat_length=repeat_length)


@torch.no_grad()
def collection_action(
    actor: Actor,
    observation: torch.Tensor,
    state: ExplorationState,
    cdf: torch.Tensor,
    *,
    stochastic: bool,
    generator: torch.Generator | None = None,
    noise_scale: float = 1.0,
    action_transform: str = "tanh",
    action_scale: float = 1.0,
) -> tuple[torch.Tensor, ExplorationState]:
    """Run actor inference and the complete global repetition state transition."""
    distribution = actor(observation, training=False)
    if not stochastic:
        return deterministic_action(distribution, action_transform=action_transform, action_scale=action_scale), state

    device = distribution.mean.device
    candidate_noise = torch.randn(
        distribution.mean.shape, dtype=torch.float32, device=device, generator=generator
    )
    uniform = torch.rand((), dtype=torch.float32, device=device, generator=generator)
    candidate_repeat_length = repeat_length_from_uniform(cdf, uniform)
    return apply_repeated_noise(
        distribution.mean.float(),
        distribution.std.float(),
        state,
        candidate_noise,
        candidate_repeat_length,
        noise_scale=noise_scale,
        action_transform=action_transform,
        action_scale=action_scale,
    )
