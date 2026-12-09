# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch PPO math and update for Intel XPU rollouts.

Port of ``flash_chord.training.ppo.algorithm`` (JAX, Flax, optax, distrax). Deviations:

- ``jax.jit``, ``jax.lax.scan`` and ``jax.value_and_grad`` are replaced by plain Python loops and
  ``torch.autograd.grad``. The jit is dropped; no ``torch.compile`` is applied.
- The Flax ``TrainState`` and the optax chain are replaced by a functional ``TrainState`` whose
  parameters and Adam moments are dicts of tensors. ``tx`` reproduces
  ``optax.chain(clip_by_global_norm, scale_by_adam)`` with optax's formulas. Like the JAX state,
  the input state is never mutated; ``update`` returns new tensors.
- ``jax.lax.cond`` for the non-finite skip becomes per-leaf ``torch.where`` on a device scalar, so
  the skip does not synchronize with the host.
- ``jax.random`` keys are replaced by a CPU ``torch.Generator`` used for the mini-batch permutation.
  The stream does not match JAX's.
- ``policy.mean()`` and ``policy.stddev()`` are properties on ``torch.distributions``.
- Standard deviations use population statistics (``correction=0``) to match ``jnp.std``/``jnp.var``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import partial

import torch
from torch import Tensor, nn
from torch.distributions import Independent
from torch.func import functional_call

from flash_chord.training.ppo_xpu.config import PPOConfig

ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1.0e-8


@dataclass(frozen=True)
class RolloutBatch:
    """Time-major on-policy data plus the behavior Gaussian parameters."""

    observation: Tensor
    action: Tensor
    log_probability: Tensor
    value: Tensor
    reward: Tensor
    done: Tensor
    action_mean: Tensor
    action_std: Tensor


@dataclass(frozen=True)
class PPOMetrics:
    """Mean optimization metrics over all epochs and mini-batches."""

    policy_loss: Tensor
    value_loss: Tensor
    entropy: Tensor
    kl: Tensor
    clip_fraction: Tensor
    learning_rate: Tensor
    explained_variance: Tensor
    skipped_update_fraction: Tensor


@dataclass(frozen=True)
class OptimizerState:
    """Adam step count and moments, matching ``optax.scale_by_adam``."""

    count: Tensor
    mu: dict[str, Tensor]
    nu: dict[str, Tensor]


@dataclass(frozen=True)
class TrainState:
    """Functional training state, mirroring ``flax.training.train_state.TrainState``."""

    apply_fn: Callable[[dict[str, Tensor], Tensor], tuple[Independent, Tensor]]
    params: dict[str, Tensor]
    tx: Callable[[dict[str, Tensor], OptimizerState], tuple[dict[str, Tensor], OptimizerState]]
    opt_state: OptimizerState
    step: Tensor

    def replace(self, **changes) -> TrainState:
        """Return a copy with the given fields replaced; the original is unchanged."""
        return dataclasses.replace(self, **changes)


def _apply(model: nn.Module, parameters: dict[str, Tensor], observation: Tensor):
    """Run ``model`` with ``parameters`` substituted, leaving the module's own parameters untouched."""
    return functional_call(model, parameters, (observation,))


def _adam_update(
    gradients: dict[str, Tensor],
    optimizer_state: OptimizerState,
    max_grad_norm: float,
) -> tuple[dict[str, Tensor], OptimizerState]:
    """Clip by global norm, then scale by Adam, as ``optax.chain(clip_by_global_norm, scale_by_adam)``."""
    global_norm = torch.sqrt(sum(torch.sum(torch.square(gradient)) for gradient in gradients.values()))
    clipped = {
        name: torch.where(
            global_norm < max_grad_norm,
            gradient,
            (gradient / global_norm) * max_grad_norm,
        )
        for name, gradient in gradients.items()
    }
    count = optimizer_state.count + 1
    mu = {name: ADAM_B1 * optimizer_state.mu[name] + (1.0 - ADAM_B1) * gradient for name, gradient in clipped.items()}
    nu = {
        name: ADAM_B2 * optimizer_state.nu[name] + (1.0 - ADAM_B2) * torch.square(gradient)
        for name, gradient in clipped.items()
    }
    count_float = count.to(torch.float32)
    bias_correction_mu = 1.0 - ADAM_B1**count_float
    bias_correction_nu = 1.0 - ADAM_B2**count_float
    updates = {
        name: (mu[name] / bias_correction_mu) / (torch.sqrt(nu[name] / bias_correction_nu) + ADAM_EPS)
        for name in clipped
    }
    return updates, OptimizerState(count=count, mu=mu, nu=nu)


def create_train_state(model: nn.Module, parameters: dict[str, Tensor], config: PPOConfig) -> TrainState:
    """Create Adam state with clipping but a separately controlled live learning rate.

    ``parameters`` is a name-to-tensor mapping such as ``dict(model.named_parameters())``. The
    state holds detached copies, so later updates never alias the caller's tensors.
    """
    params = {name: value.detach().clone() for name, value in parameters.items()}
    device = next(iter(params.values())).device
    opt_state = OptimizerState(
        count=torch.zeros((), dtype=torch.int32, device=device),
        mu={name: torch.zeros_like(value) for name, value in params.items()},
        nu={name: torch.zeros_like(value) for name, value in params.items()},
    )
    return TrainState(
        apply_fn=partial(_apply, model),
        params=params,
        tx=partial(_adam_update, max_grad_norm=config.max_grad_norm),
        opt_state=opt_state,
        step=torch.zeros((), dtype=torch.int32, device=device),
    )


def compute_gae(
    reward: Tensor,
    value: Tensor,
    done: Tensor,
    last_value: Tensor,
    discount: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Compute time-major generalized advantages and value targets."""

    def step(carry, transition):
        advantage, next_value = carry
        transition_reward, transition_value, transition_done = transition
        not_done = 1.0 - transition_done
        delta = transition_reward + discount * next_value * not_done - transition_value
        advantage = delta + discount * gae_lambda * not_done * advantage
        return (advantage, transition_value), advantage

    carry = (torch.zeros_like(last_value), last_value)
    reversed_advantages: list[Tensor] = []
    for index in reversed(range(reward.shape[0])):
        carry, advantage = step(carry, (reward[index], value[index], done[index]))
        reversed_advantages.append(advantage)
    advantage = torch.stack(reversed_advantages[::-1])
    return advantage, advantage + value


def explained_variance(value_target: Tensor, value_prediction: Tensor) -> Tensor:
    """Fraction of rollout target variance explained by pre-update value predictions."""
    target_variance = torch.var(value_target, correction=0)
    residual_variance = torch.var(value_target - value_prediction, correction=0)
    return torch.where(
        target_variance > 1.0e-8,
        1.0 - residual_variance / target_variance,
        torch.zeros_like(target_variance),
    )


def gaussian_kl(
    old_mean: Tensor,
    old_std: Tensor,
    new_mean: Tensor,
    new_std: Tensor,
) -> Tensor:
    """Mean KL(old || new) for diagonal Gaussian policies."""
    old_std = old_std.clamp(min=1.0e-8)
    new_std = new_std.clamp(min=1.0e-8)
    per_dimension = (
        torch.log(new_std / old_std)
        + (torch.square(old_std) + torch.square(old_mean - new_mean)) / (2.0 * torch.square(new_std))
        - 0.5
    )
    return per_dimension.sum(dim=-1).mean()


def adapt_learning_rate(learning_rate: Tensor, kl: Tensor, config: PPOConfig) -> Tensor:
    """Apply the RSL-RL adaptive-KL learning-rate rule."""
    if config.schedule == "fixed":
        return learning_rate
    lower = config.desired_kl * 0.5
    upper = config.desired_kl * 2.0
    decreased = torch.clamp(learning_rate / config.adaptive_schedule_factor, min=config.minimum_learning_rate)
    increased = torch.clamp(learning_rate * config.adaptive_schedule_factor, max=config.maximum_learning_rate)
    return torch.where(kl > upper, decreased, torch.where((kl > 0.0) & (kl < lower), increased, learning_rate))


def probability_ratio(
    new_log_probability: Tensor,
    old_log_probability: Tensor,
    log_ratio_clip: float | None = None,
) -> Tensor:
    """Exponentiate the PPO log ratio, with an optional symmetric numerical bound."""
    log_ratio = new_log_probability - old_log_probability
    if log_ratio_clip is not None:
        log_ratio = torch.clamp(log_ratio, -log_ratio_clip, log_ratio_clip)
    return torch.exp(log_ratio)


def _tree_all_finite(tree: dict[str, Tensor]) -> Tensor:
    """Return one device scalar describing every leaf without a host synchronization."""
    return torch.stack([torch.isfinite(leaf).all() for leaf in tree.values()]).all()


def _select_tree(finite: Tensor, candidate: dict[str, Tensor], current: dict[str, Tensor]) -> dict[str, Tensor]:
    return {name: torch.where(finite, candidate[name], current[name]) for name in current}


def _select_state(finite: Tensor, candidate: TrainState, current: TrainState) -> TrainState:
    """Keep the candidate only when the update is finite, mirroring ``jax.lax.cond`` without a host sync."""
    return current.replace(
        params=_select_tree(finite, candidate.params, current.params),
        opt_state=OptimizerState(
            count=torch.where(finite, candidate.opt_state.count, current.opt_state.count),
            mu=_select_tree(finite, candidate.opt_state.mu, current.opt_state.mu),
            nu=_select_tree(finite, candidate.opt_state.nu, current.opt_state.nu),
        ),
        step=torch.where(finite, candidate.step, current.step),
    )


def _mean_metrics(outputs: list[PPOMetrics]) -> PPOMetrics:
    """Average each metric over all epochs and mini-batches."""
    return PPOMetrics(
        **{
            field.name: torch.stack([getattr(output, field.name) for output in outputs]).mean()
            for field in fields(PPOMetrics)
        }
    )


def update(
    state: TrainState,
    batch: RolloutBatch,
    last_value: Tensor,
    key: torch.Generator,
    learning_rate: Tensor,
    config: PPOConfig,
) -> tuple[TrainState, Tensor, PPOMetrics]:
    """Run all configured PPO epochs and mini-batches.

    ``key`` is a CPU ``torch.Generator``; it is advanced in place by the mini-batch permutations.
    """
    advantage, value_target = compute_gae(
        batch.reward,
        batch.value,
        batch.done,
        last_value,
        config.discount,
        config.gae_lambda,
    )
    rollout_explained_variance = explained_variance(value_target, batch.value)
    if not config.normalize_advantage_per_mini_batch:
        advantage = (advantage - advantage.mean()) / (torch.std(advantage, correction=0) + 1.0e-8)

    sample_count = batch.reward.shape[0] * batch.reward.shape[1]
    data = (
        batch.observation.reshape(sample_count, -1),
        batch.action.reshape(sample_count, -1),
        batch.log_probability.reshape(sample_count),
        batch.value.reshape(sample_count),
        value_target.reshape(sample_count),
        advantage.reshape(sample_count),
        batch.action_mean.reshape(sample_count, -1),
        batch.action_std.reshape(sample_count, -1),
    )

    def mini_batch(carry, mini_batch_data):
        current_state, current_learning_rate = carry
        observation, action, old_log_probability, old_value, target, mini_advantage, old_mean, old_std = mini_batch_data
        if config.normalize_advantage_per_mini_batch:
            mini_advantage = (mini_advantage - mini_advantage.mean()) / (
                torch.std(mini_advantage, correction=0) + 1.0e-8
            )

        trainable = {name: value.detach().requires_grad_(True) for name, value in current_state.params.items()}

        def loss(parameters):
            policy, value = current_state.apply_fn(parameters, observation)
            new_log_probability = policy.log_prob(action)
            ratio = probability_ratio(
                new_log_probability,
                old_log_probability,
                config.log_ratio_clip,
            )
            unclipped = ratio * mini_advantage
            clipped = torch.clamp(ratio, 1.0 - config.clip_parameter, 1.0 + config.clip_parameter) * mini_advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            clip_fraction = (torch.abs(ratio - 1.0) > config.clip_parameter).to(torch.float32).mean()

            if config.use_clipped_value_loss:
                clipped_value = old_value + torch.clamp(
                    value - old_value,
                    -config.clip_parameter,
                    config.clip_parameter,
                )
                value_loss = torch.maximum(torch.square(value - target), torch.square(clipped_value - target)).mean()
            else:
                value_loss = torch.square(value - target).mean()
            entropy = policy.entropy().mean()
            kl = gaussian_kl(old_mean, old_std, policy.mean, policy.stddev)
            total = policy_loss + config.value_loss_coefficient * value_loss - config.entropy_coefficient * entropy
            return total, (policy_loss, value_loss, entropy, kl, clip_fraction)

        total, (policy_loss, value_loss, entropy, kl, clip_fraction) = loss(trainable)
        gradient_values = torch.autograd.grad(total, list(trainable.values()))
        gradients = dict(zip(trainable.keys(), gradient_values, strict=True))
        policy_loss, value_loss, entropy, kl, clip_fraction = (
            policy_loss.detach(),
            value_loss.detach(),
            entropy.detach(),
            kl.detach(),
            clip_fraction.detach(),
        )

        candidate_learning_rate = adapt_learning_rate(current_learning_rate, kl, config)
        updates, optimizer_state = current_state.tx(gradients, current_state.opt_state)
        update_is_finite = _tree_all_finite(updates)
        updates = {name: -candidate_learning_rate * value for name, value in updates.items()}
        parameters = {name: value + updates[name] for name, value in current_state.params.items()}
        candidate_state = current_state.replace(
            step=current_state.step + 1,
            params=parameters,
            opt_state=optimizer_state,
        )
        current_state = _select_state(update_is_finite, candidate_state, current_state)
        current_learning_rate = torch.where(update_is_finite, candidate_learning_rate, current_learning_rate)
        output = PPOMetrics(
            policy_loss=policy_loss,
            value_loss=value_loss,
            entropy=entropy,
            kl=kl,
            clip_fraction=clip_fraction,
            learning_rate=current_learning_rate,
            explained_variance=rollout_explained_variance,
            skipped_update_fraction=1.0 - update_is_finite.to(torch.float32),
        )
        return (current_state, current_learning_rate), output

    current_state = state
    current_learning_rate = learning_rate
    outputs: list[PPOMetrics] = []
    for _ in range(config.learning_epochs):
        permutation = torch.randperm(sample_count, generator=key).to(batch.reward.device)
        shuffled = tuple(value[permutation] for value in data)
        mini_batches = tuple(value.reshape((config.mini_batches, -1) + value.shape[1:]) for value in shuffled)
        for index in range(config.mini_batches):
            mini_batch_data = tuple(value[index] for value in mini_batches)
            (current_state, current_learning_rate), output = mini_batch(
                (current_state, current_learning_rate),
                mini_batch_data,
            )
            outputs.append(output)

    metrics = _mean_metrics(outputs)
    metrics = dataclasses.replace(metrics, learning_rate=current_learning_rate)
    return current_state, current_learning_rate, metrics
