# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch FlashSAC objectives, categorical projection, schedules, and target updates.

Port of ``flash_chord.training.flash_sac.update``. Tensor functions are pure; the loss-scale
state is a plain Python dataclass so the caller owns device synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class ActorLoss:
    """Actor objective and interpretable component metrics."""

    loss: torch.Tensor
    entropy: torch.Tensor
    mean_action: torch.Tensor
    behavior_cloning_loss: torch.Tensor


@dataclass(frozen=True)
class TemperatureLoss:
    """Direct-temperature objective and its pre-update value."""

    loss: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class LossScaleState:
    """Dynamic loss scale shared by actor and critic, matching the JAX learner's growth and backoff."""

    scale: float
    finite_steps: int


def create_loss_scale(initial_scale: float, *, enabled: bool) -> LossScaleState:
    """Create the shared scaler, or an inert unit scale when loss scaling is disabled."""
    return LossScaleState(scale=float(initial_scale if enabled else 1.0), finite_steps=0)


def unscale_gradients(state: LossScaleState, gradients: list[torch.Tensor]) -> list[torch.Tensor]:
    """Convert scaled gradients to float32 before the finite check."""
    return [gradient.float() / state.scale for gradient in gradients]


def gradients_are_finite(gradients: list[torch.Tensor]) -> bool:
    """Return whether every gradient tensor is finite."""
    return all(bool(torch.isfinite(gradient).all()) for gradient in gradients)


def update_loss_scale(
    state: LossScaleState,
    finite: bool,
    *,
    growth_interval: int,
    growth_factor: float,
    backoff_factor: float,
    enabled: bool,
) -> LossScaleState:
    """Match PyTorch GradScaler growth and backoff timing after one optimizer attempt."""
    if not enabled:
        return state
    next_finite_steps = state.finite_steps + 1
    grow = next_finite_steps >= growth_interval
    finite_scale = state.scale * growth_factor if grow else state.scale
    scale = finite_scale if finite else state.scale * backoff_factor
    finite_steps = 0 if (not finite or grow) else next_finite_steps
    return LossScaleState(scale=scale, finite_steps=finite_steps)


def select_min_q_log_probability(q: torch.Tensor, log_probability: torch.Tensor) -> torch.Tensor:
    """Select the whole categorical distribution from the lower expected-Q critic."""
    if q.dim() != 2 or q.shape[0] != 2:
        raise ValueError(f"q must have shape (2, batch), got {tuple(q.shape)}")
    if log_probability.dim() != 3 or log_probability.shape[:2] != q.shape:
        raise ValueError(
            f"log_probability must have shape (2, batch, atoms), got {tuple(log_probability.shape)} "
            f"for q {tuple(q.shape)}"
        )
    minimum_index = torch.argmin(q, dim=0)
    gather_index = minimum_index.view(1, -1, 1).expand(1, q.shape[1], log_probability.shape[2])
    return torch.gather(log_probability, 0, gather_index)[0]


def categorical_td_target(
    target_log_probability: torch.Tensor,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    temperature_log_probability: torch.Tensor,
    *,
    bootstrap_discount: float,
    value_min: float,
    value_max: float,
) -> torch.Tensor:
    """Project the stopped distributional Bellman target onto fixed support atoms."""
    if target_log_probability.dim() != 2:
        raise ValueError(
            f"target_log_probability must have shape (batch, atoms), got {tuple(target_log_probability.shape)}"
        )
    batch_size, atom_count = target_log_probability.shape
    if atom_count < 2:
        raise ValueError(f"categorical target requires at least two atoms, got {atom_count}")
    expected = (batch_size,)
    for name, value in (
        ("reward", reward),
        ("terminated", terminated),
        ("temperature_log_probability", temperature_log_probability),
    ):
        if tuple(value.shape) != expected:
            raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {expected}")
    if not math.isfinite(bootstrap_discount) or not 0.0 < bootstrap_discount <= 1.0:
        raise ValueError(f"bootstrap_discount must be finite and in (0, 1], got {bootstrap_discount}")
    if not math.isfinite(value_min) or not math.isfinite(value_max) or value_min >= value_max:
        raise ValueError(f"value support must be finite and increasing, got {value_min} and {value_max}")

    dtype = target_log_probability.dtype
    atom_width = (value_max - value_min) / (atom_count - 1)
    support = value_min + atom_width * torch.arange(atom_count, dtype=dtype, device=target_log_probability.device)
    bootstrap_mask = 1.0 - terminated.to(dtype)
    target_value = (
        reward[:, None]
        + bootstrap_discount * (support[None, :] - temperature_log_probability[:, None]) * bootstrap_mask[:, None]
    )
    target_value = target_value.clamp(value_min, value_max)
    fractional_index = (target_value - value_min) * (1.0 / atom_width)
    lower = torch.floor(fractional_index).to(torch.long)
    upper = torch.clamp(lower + 1, max=atom_count - 1)
    upper_weight = fractional_index - lower.to(dtype)
    probability = torch.exp(target_log_probability)
    target_probability = torch.zeros_like(target_log_probability)
    target_probability.scatter_add_(1, lower, probability * (1.0 - upper_weight))
    target_probability.scatter_add_(1, upper, probability * upper_weight)
    return target_probability.detach()


def categorical_cross_entropy(target_probability: torch.Tensor, predicted_log_probability: torch.Tensor) -> torch.Tensor:
    """Mean categorical cross-entropy across both critics and the replay batch."""
    if predicted_log_probability.dim() != 3 or predicted_log_probability.shape[0] != 2:
        raise ValueError(
            "predicted_log_probability must have shape (2, batch, atoms), "
            f"got {tuple(predicted_log_probability.shape)}"
        )
    if tuple(target_probability.shape) != tuple(predicted_log_probability.shape[1:]):
        raise ValueError(
            f"target_probability has shape {tuple(target_probability.shape)}; "
            f"expected {tuple(predicted_log_probability.shape[1:])}"
        )
    return -(target_probability.unsqueeze(0) * predicted_log_probability).sum(dim=-1).mean()


def actor_loss(
    log_probability: torch.Tensor,
    minimum_q: torch.Tensor,
    action: torch.Tensor,
    replay_action: torch.Tensor,
    temperature: torch.Tensor,
    *,
    behavior_cloning_coefficient: float,
) -> ActorLoss:
    """Compute the squashed-policy objective with optional upstream behavior-cloning regularization."""
    if log_probability.shape != minimum_q.shape:
        raise ValueError(
            f"log_probability and minimum_q shapes differ: {tuple(log_probability.shape)} and {tuple(minimum_q.shape)}"
        )
    if action.shape != replay_action.shape or action.shape[0] != log_probability.shape[0]:
        raise ValueError(
            "action/replay shapes must match the batch: "
            f"{tuple(action.shape)}, {tuple(replay_action.shape)}, {tuple(log_probability.shape)}"
        )
    if not math.isfinite(behavior_cloning_coefficient) or behavior_cloning_coefficient < 0.0:
        raise ValueError(
            f"behavior_cloning_coefficient must be finite and non-negative, got {behavior_cloning_coefficient}"
        )

    temperature = temperature.detach()
    loss = (temperature * log_probability - minimum_q).mean()
    behavior_cloning_loss = torch.mean(torch.square(action - replay_action))
    if behavior_cloning_coefficient > 0.0:
        q_scale = minimum_q.abs().mean().detach()
        loss = loss + behavior_cloning_coefficient * q_scale * behavior_cloning_loss
    return ActorLoss(
        loss=loss,
        entropy=-log_probability.mean(),
        mean_action=action.mean(),
        behavior_cloning_loss=behavior_cloning_loss,
    )


def temperature_loss(log_temperature: torch.Tensor, entropy: torch.Tensor, target_entropy: float) -> TemperatureLoss:
    """Optimize ``exp(log_temperature)`` directly, matching upstream FlashSAC."""
    if not math.isfinite(target_entropy):
        raise ValueError(f"target_entropy must be finite, got {target_entropy}")
    if log_temperature.numel() != 1:
        raise ValueError(f"log_temperature must contain one scalar, got {tuple(log_temperature.shape)}")
    value = torch.exp(log_temperature).reshape(())
    loss = torch.mean(value * (entropy.detach() - target_entropy))
    return TemperatureLoss(loss=loss, value=value)


def schedule_steps(total_optimizer_updates: int, warmup_fraction: float, decay_fraction: float) -> tuple[int, int]:
    """Return integer warm-up and decay step counts for one optimizer clock."""
    if total_optimizer_updates <= 0:
        raise ValueError(f"total_optimizer_updates must be positive, got {total_optimizer_updates}")
    warmup_steps = int(warmup_fraction * total_optimizer_updates)
    decay_steps = int(decay_fraction * total_optimizer_updates)
    if decay_steps <= warmup_steps:
        raise ValueError(f"schedule resolves to non-positive decay span: warmup={warmup_steps}, decay={decay_steps}")
    return warmup_steps, decay_steps


def learning_rate(
    step: torch.Tensor | int,
    *,
    warmup_steps: int,
    decay_steps: int,
    initial: float,
    peak: float,
    end: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Linear warm-up, cosine decay, then constant end rate for one optimizer clock."""
    step_f32 = torch.as_tensor(step, dtype=torch.float32, device=device)
    if warmup_steps > 0:
        warmup = initial + (peak - initial) * step_f32 / warmup_steps
    else:
        warmup = torch.full_like(step_f32, peak)
    progress = (step_f32 - warmup_steps) / (decay_steps - warmup_steps)
    cosine = end + (peak - end) * 0.5 * (1.0 + torch.cos(math.pi * progress))
    return torch.where(
        step_f32 < warmup_steps,
        warmup,
        torch.where(step_f32 < decay_steps, cosine, torch.full_like(step_f32, end)),
    )


@torch.no_grad()
def ema_update_(target_parameters: list[torch.Tensor], source_parameters: list[torch.Tensor], tau: float) -> None:
    """Move target parameters toward source parameters in place; BatchNorm state is handled separately."""
    if not math.isfinite(tau) or not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be finite and in (0, 1], got {tau}")
    for target, source in zip(target_parameters, source_parameters, strict=True):
        target.lerp_(source, tau)
