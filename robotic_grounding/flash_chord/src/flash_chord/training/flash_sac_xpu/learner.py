# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch FlashSAC learner: actor, fused critic, temperature, replay, and per-collection updates.

Port of ``flash_chord.training.flash_sac.learner``. The JAX learner compiles one donated
executable; this port runs the same control flow eagerly on the device. Gradient finiteness
gates each Adam step on the host, so ``consume_transition`` synchronizes once per optimizer
attempt. Metrics stay on device until the caller reads them.
"""

from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass, fields, replace
import math

import numpy as np
import torch

from flash_chord.lifecycle.reset import RESET_CONTEXT_NAMES
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac_xpu.exploration import (
    ExplorationState,
    collection_action,
    create_exploration,
    truncated_zeta_cdf,
)
from flash_chord.training.flash_sac_xpu.network import Actor, Critic, project_unit_parameters, sample_policy
from flash_chord.training.flash_sac_xpu.replay import (
    ReplayInsert,
    ReplaySpec,
    ReplayState,
    can_sample,
    clear_replay,
    create_replay,
    flush_pending,
    insert_replay,
    relabel_rewards,
    sample_replay,
)
from flash_chord.training.flash_sac_xpu.reward_normalization import (
    RewardNormalizerState,
    create_reward_normalizer,
    normalize_rewards,
    reward_scale_denominator,
    update_reward_normalizer,
)
from flash_chord.training.flash_sac_xpu.update import (
    ActorLoss,
    LossScaleState,
    TemperatureLoss,
    actor_loss,
    categorical_cross_entropy,
    categorical_td_target,
    create_loss_scale,
    ema_update_,
    gradients_are_finite,
    learning_rate,
    select_min_q_log_probability,
    temperature_loss,
    unscale_gradients,
    update_loss_scale,
)

_RESIDUAL_MEAN_PARAMETER = {"unit_gain": "mean.gain", "zero_dense": "mean.kernel"}


def reset_context_indices(context_names: tuple[str, ...]) -> tuple[int, int, int]:
    """Validate the critic context prefix and return its applied/target/settling scalar indices."""
    names = tuple(context_names)
    if names[: len(RESET_CONTEXT_NAMES)] != RESET_CONTEXT_NAMES:
        raise ValueError(f"critic context must begin with {RESET_CONTEXT_NAMES}, got {names}")
    if len(names) != len(set(names)):
        raise ValueError(f"critic context names must be unique, got {names}")
    return names.index(RESET_CONTEXT_NAMES[0]), names.index(RESET_CONTEXT_NAMES[1]), names.index(RESET_CONTEXT_NAMES[2])


def compute_dtype(config: TrainingConfig) -> torch.dtype:
    """Return the network compute dtype selected by the mixed-precision settings."""
    if not config.mixed_precision:
        return torch.float32
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[config.compute_dtype]


@dataclass
class AdamState:
    """Optax-compatible ``scale_by_adam`` moments and the count used for bias correction."""

    count: int
    first_moment: list[torch.Tensor]
    second_moment: list[torch.Tensor]


def create_adam_state(parameters: list[torch.Tensor]) -> AdamState:
    """Zero moments with the same shapes, dtype, and device as the parameters."""
    return AdamState(
        count=0,
        first_moment=[torch.zeros_like(parameter) for parameter in parameters],
        second_moment=[torch.zeros_like(parameter) for parameter in parameters],
    )


@torch.no_grad()
def adam_direction(
    state: AdamState,
    gradients: list[torch.Tensor],
    *,
    beta1: float,
    beta2: float,
    epsilon: float,
) -> list[torch.Tensor]:
    """Advance the moments and return the Adam direction. Call only when the update is applied."""
    count = state.count + 1
    first_correction = 1.0 - beta1**count
    second_correction = 1.0 - beta2**count
    directions = []
    for index, gradient in enumerate(gradients):
        first = state.first_moment[index].mul_(beta1).add_(gradient, alpha=1.0 - beta1)
        second = state.second_moment[index].mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
        directions.append((first / first_correction) / (torch.sqrt(second / second_correction) + epsilon))
    state.count = count
    return directions


@dataclass
class OptimizerMetrics:
    """Sums over the optimizer attempts that ran during one collection step."""

    actor_loss: torch.Tensor
    actor_entropy: torch.Tensor
    actor_attempts: int
    actor_skips: int
    critic_loss: torch.Tensor
    critic_attempts: int
    critic_skips: int
    temperature_loss: torch.Tensor
    temperature_value: torch.Tensor
    temperature_attempts: int


def zero_optimizer_metrics(device: torch.device) -> OptimizerMetrics:
    """Return zero accumulators on the learner device."""
    zero = torch.zeros((), dtype=torch.float32, device=device)
    return OptimizerMetrics(
        actor_loss=zero.clone(),
        actor_entropy=zero.clone(),
        actor_attempts=0,
        actor_skips=0,
        critic_loss=zero.clone(),
        critic_attempts=0,
        critic_skips=0,
        temperature_loss=zero.clone(),
        temperature_value=zero.clone(),
        temperature_attempts=0,
    )


def add_optimizer_metrics(left: OptimizerMetrics, right: OptimizerMetrics) -> OptimizerMetrics:
    """Element-wise sum of two accumulators."""
    return OptimizerMetrics(**{field.name: getattr(left, field.name) + getattr(right, field.name) for field in fields(left)})


@dataclass
class LoggingState:
    """Device-resident episode state and sums for the current external logging window."""

    running_episode_return: torch.Tensor
    running_episode_length: torch.Tensor
    objective_contribution_sum: torch.Tensor
    environment_step_count: torch.Tensor
    episode_return_sum: torch.Tensor
    episode_length_sum: torch.Tensor
    episode_reference_progress_sum: torch.Tensor
    episode_count: torch.Tensor
    reference_end_count: torch.Tensor
    termination_cause_count: torch.Tensor
    tracking_error_sum: torch.Tensor
    action_abs_sum: torch.Tensor
    optimizer: OptimizerMetrics


def zero_logging_state(
    world_count: int,
    objective_term_count: int,
    termination_cause_count: int,
    tracking_error_count: int,
    device: torch.device,
) -> LoggingState:
    """Create empty logging state for one learner."""
    f32 = dict(dtype=torch.float32, device=device)
    i64 = dict(dtype=torch.int64, device=device)
    return LoggingState(
        running_episode_return=torch.zeros(world_count, **f32),
        running_episode_length=torch.zeros(world_count, **i64),
        objective_contribution_sum=torch.zeros(objective_term_count, **f32),
        environment_step_count=torch.zeros((), **i64),
        episode_return_sum=torch.zeros((), **f32),
        episode_length_sum=torch.zeros((), **f32),
        episode_reference_progress_sum=torch.zeros((), **f32),
        episode_count=torch.zeros((), **i64),
        reference_end_count=torch.zeros((), **i64),
        termination_cause_count=torch.zeros(termination_cause_count, **i64),
        tracking_error_sum=torch.zeros(tracking_error_count, **f32),
        action_abs_sum=torch.zeros((), **f32),
        optimizer=zero_optimizer_metrics(device),
    )


def reset_logging_window(state: LoggingState) -> LoggingState:
    """Clear completed-window sums while preserving in-progress episode state."""
    return replace(
        state,
        objective_contribution_sum=torch.zeros_like(state.objective_contribution_sum),
        environment_step_count=torch.zeros_like(state.environment_step_count),
        episode_return_sum=torch.zeros_like(state.episode_return_sum),
        episode_length_sum=torch.zeros_like(state.episode_length_sum),
        episode_reference_progress_sum=torch.zeros_like(state.episode_reference_progress_sum),
        episode_count=torch.zeros_like(state.episode_count),
        reference_end_count=torch.zeros_like(state.reference_end_count),
        termination_cause_count=torch.zeros_like(state.termination_cause_count),
        tracking_error_sum=torch.zeros_like(state.tracking_error_sum),
        action_abs_sum=torch.zeros_like(state.action_abs_sum),
        optimizer=zero_optimizer_metrics(state.objective_contribution_sum.device),
    )


@dataclass
class Transition:
    """One vector environment result, including terminal-aware and post-reset state."""

    action: torch.Tensor
    objective_terms: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    episode_reference_progress: torch.Tensor
    termination_diagnostics: torch.Tensor
    next_observation: torch.Tensor
    next_critic_context: torch.Tensor
    post_reset_observation: torch.Tensor
    post_reset_critic_context: torch.Tensor


@dataclass
class LearnerMetrics:
    """Small fixed-shape diagnostics; tensors stay on device until the caller reads them."""

    actor_loss_mean_per_update: torch.Tensor
    actor_entropy_mean_per_update: torch.Tensor
    actor_skipped_fraction: torch.Tensor
    critic_loss_mean_per_update: torch.Tensor
    critic_skipped_fraction: torch.Tensor
    temperature_loss_mean_per_update: torch.Tensor
    temperature_value_mean_per_update: torch.Tensor
    actor_update_count: int
    critic_update_count: int
    reward_mean_per_env_step: torch.Tensor
    objective_contribution_mean_per_env_step: torch.Tensor
    episode_return_mean_per_completed_episode: torch.Tensor
    episode_length_mean_per_completed_episode: torch.Tensor
    episode_reference_progress_mean_per_completed_episode: torch.Tensor
    episode_count: torch.Tensor
    reference_end_count: torch.Tensor
    termination_cause_count: torch.Tensor
    tracking_error_mean_per_env_step: torch.Tensor
    action_abs_mean_per_env_action: torch.Tensor
    replay_size: int
    reward_scale_denominator: torch.Tensor
    loss_scale: float


def _mean(total: torch.Tensor, count: torch.Tensor | int) -> torch.Tensor:
    count_value = torch.as_tensor(count, dtype=torch.float32, device=total.device)
    return total / count_value.clamp(min=1.0)


def accumulate_logging(
    state: LoggingState,
    optimizer_metrics: OptimizerMetrics,
    transition: Transition,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    one_step_reward: torch.Tensor,
    objective_weights: torch.Tensor,
    frame_dt: float,
) -> LoggingState:
    """Accumulate one vector transition into the logging window."""
    completed = terminated | truncated
    next_episode_return = state.running_episode_return + one_step_reward
    next_episode_length = state.running_episode_length + 1

    cause_count = state.termination_cause_count.shape[0]
    raw_causes = transition.termination_diagnostics[:, :cause_count] != 0
    remaining = terminated
    increments = []
    for index in range(cause_count):
        selected = remaining & raw_causes[:, index]
        increments.append(selected.sum())
        remaining = remaining & ~selected
    if increments:
        cause_increment = torch.stack(increments).to(state.termination_cause_count.dtype)
    else:
        cause_increment = torch.zeros_like(state.termination_cause_count)

    reference_end = truncated & ~terminated
    tracking_errors = transition.termination_diagnostics[:, cause_count:]
    return LoggingState(
        running_episode_return=torch.where(completed, torch.zeros_like(next_episode_return), next_episode_return),
        running_episode_length=torch.where(completed, torch.zeros_like(next_episode_length), next_episode_length),
        objective_contribution_sum=(
            state.objective_contribution_sum + frame_dt * transition.objective_terms.sum(dim=0) * objective_weights
        ),
        environment_step_count=state.environment_step_count + one_step_reward.numel(),
        episode_return_sum=state.episode_return_sum
        + torch.where(completed, next_episode_return, torch.zeros_like(next_episode_return)).sum(),
        episode_length_sum=state.episode_length_sum
        + torch.where(completed, next_episode_length, torch.zeros_like(next_episode_length)).float().sum(),
        episode_reference_progress_sum=state.episode_reference_progress_sum
        + torch.where(
            completed,
            transition.episode_reference_progress,
            torch.zeros_like(transition.episode_reference_progress),
        ).sum(),
        episode_count=state.episode_count + completed.sum(),
        reference_end_count=state.reference_end_count + reference_end.sum(),
        termination_cause_count=state.termination_cause_count + cause_increment,
        tracking_error_sum=state.tracking_error_sum + tracking_errors.sum(dim=0),
        action_abs_sum=state.action_abs_sum + transition.action.abs().sum(),
        optimizer=add_optimizer_metrics(state.optimizer, optimizer_metrics),
    )


class FlashSACLearner:
    """Stateful torch FlashSAC learner; one instance per task shape."""

    def __init__(
        self,
        config: TrainingConfig,
        initial_observation: torch.Tensor,
        initial_critic_context: torch.Tensor,
        *,
        action_dim: int,
        objective_term_count: int,
        termination_cause_count: int = 0,
        tracking_error_count: int = 0,
        critic_context_names: tuple[str, ...] = RESET_CONTEXT_NAMES,
        device: torch.device | str | None = None,
    ) -> None:
        if action_dim <= 0 or objective_term_count <= 0:
            raise ValueError(
                f"action_dim and objective_term_count must be positive, got {action_dim} and {objective_term_count}"
            )
        if termination_cause_count < 0 or tracking_error_count < 0:
            raise ValueError(
                "termination_cause_count and tracking_error_count must be non-negative, got "
                f"{termination_cause_count} and {tracking_error_count}"
            )
        if initial_observation.dim() != 2 or initial_observation.shape[0] != config.world_count:
            raise ValueError(
                f"initial_observation must have shape ({config.world_count}, observation_dim), "
                f"got {tuple(initial_observation.shape)}"
            )
        if initial_critic_context.dim() != 2 or initial_critic_context.shape[0] != config.world_count:
            raise ValueError(
                f"initial_critic_context must have shape ({config.world_count}, context_dim), "
                f"got {tuple(initial_critic_context.shape)}"
            )
        context_names = tuple(critic_context_names)
        self.context_indices = reset_context_indices(context_names)
        if initial_critic_context.shape[1] != len(context_names):
            raise ValueError(
                f"initial_critic_context width {initial_critic_context.shape[1]} does not match "
                f"critic context names {context_names}"
            )
        if initial_observation.dtype != torch.float32 or initial_critic_context.dtype != torch.float32:
            raise TypeError("initial observation and critic context must be float32")

        self.config = config
        self.device = torch.device(device) if device is not None else initial_observation.device
        dtype = compute_dtype(config)
        self.loss_scaling = config.mixed_precision and dtype == torch.float16
        observation_dim = initial_observation.shape[1]
        critic_context_dim = initial_critic_context.shape[1]

        torch.manual_seed(config.seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(config.seed)

        value_min, value_max = config.reward_normalization.value_support
        self.actor = Actor(observation_dim, action_dim, config.network, dtype).to(self.device)
        self.critic = Critic(
            observation_dim + critic_context_dim,
            action_dim,
            value_min,
            value_max,
            config.network,
            dtype,
        ).to(self.device)
        project_unit_parameters(self.actor, config.network.projection_epsilon)
        project_unit_parameters(self.critic, config.network.projection_epsilon)
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)

        self.actor_adam = create_adam_state(list(self.actor.parameters()))
        self.critic_adam = create_adam_state(list(self.critic.parameters()))
        self.log_temperature = torch.tensor(
            math.log(config.exploration.initial_temperature),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.temperature_adam = create_adam_state([self.log_temperature])
        self.actor_schedule_step = 0
        self.critic_schedule_step = 0
        self.temperature_schedule_step = 0
        self.warmup_steps, self.decay_steps = config.schedule_steps

        self.replay_spec = ReplaySpec(
            capacity=config.replay.capacity,
            world_count=config.world_count,
            observation_dim=observation_dim,
            action_dim=action_dim,
            objective_term_count=objective_term_count,
            critic_context_dim=critic_context_dim,
            n_step=config.replay.n_step,
            discount=config.discount,
            batch_size=config.replay.batch_size,
            minimum_size=config.replay.minimum_size,
            observation_storage_dtype=config.replay.observation_storage_dtype,
        )
        self.replay: ReplayState = create_replay(self.replay_spec, device=self.device)
        self.reward_normalizer: RewardNormalizerState = create_reward_normalizer(
            config.world_count, device=self.device
        )
        self.exploration: ExplorationState = create_exploration(config.world_count, action_dim, device=self.device)
        self.cdf = truncated_zeta_cdf(
            config.exploration.zeta_exponent,
            config.exploration.maximum_noise_repeat,
            device=self.device,
        )
        self.loss_scale: LossScaleState = create_loss_scale(
            config.optimization.loss_scale_initial,
            enabled=self.loss_scaling,
        )
        self.logging = zero_logging_state(
            config.world_count,
            objective_term_count,
            termination_cause_count,
            tracking_error_count,
            self.device,
        )
        self.observation = initial_observation.detach().clone().to(self.device)
        self.critic_context = initial_critic_context.detach().clone().to(self.device)
        self.update_credit = np.float32(0.0)
        self.environment_steps = 0
        self.global_update_step = 0
        self.maximum_updates = math.ceil(config.updates_per_collection)

    # Schedules and gradient application.

    def _learning_rate(self, step: int) -> float:
        rate = learning_rate(
            step,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            initial=self.config.optimization.learning_rate_initial,
            peak=self.config.optimization.learning_rate_peak,
            end=self.config.optimization.learning_rate_end,
        )
        return float(rate)

    @torch.no_grad()
    def _apply_adam_if_finite(
        self,
        parameters: list[torch.Tensor],
        adam_state: AdamState,
        gradients: list[torch.Tensor],
        rate: float,
        finite: bool,
        direction_transform: Callable[[list[torch.Tensor]], list[torch.Tensor]] | None = None,
    ) -> None:
        """Apply one Adam step only when gradients are finite; moments and parameters are untouched otherwise."""
        if not finite:
            return
        directions = adam_direction(
            adam_state,
            gradients,
            beta1=self.config.optimization.adam_beta1,
            beta2=self.config.optimization.adam_beta2,
            epsilon=self.config.optimization.adam_epsilon,
        )
        if direction_transform is not None:
            directions = direction_transform(directions)
        for parameter, direction in zip(parameters, directions, strict=True):
            parameter.add_(direction, alpha=-rate)

    def _residual_mean_transform(self) -> Callable[[list[torch.Tensor]], list[torch.Tensor]] | None:
        network = self.config.network
        multiplier = self.config.optimization.residual_mean_learning_rate_multiplier
        if network.actor_head_mode != "residual" or multiplier == 1.0:
            return None
        scaled_names = {_RESIDUAL_MEAN_PARAMETER[network.residual_mean_head], "mean_bias"}
        names = [name for name, _ in self.actor.named_parameters()]
        if not scaled_names.issubset(names):
            raise ValueError(f"residual actor parameters {sorted(scaled_names)} not found in {names}")
        scaled_indices = [index for index, name in enumerate(names) if name in scaled_names]

        def transform(directions: list[torch.Tensor]) -> list[torch.Tensor]:
            for index in scaled_indices:
                directions[index] = directions[index] * multiplier
            return directions

        return transform

    @staticmethod
    def _gradients(objective: torch.Tensor, parameters: list[torch.Tensor]) -> list[torch.Tensor]:
        gradients = torch.autograd.grad(objective, parameters, allow_unused=True)
        return [
            torch.zeros_like(parameter) if gradient is None else gradient
            for parameter, gradient in zip(parameters, gradients, strict=True)
        ]

    # Optimizer attempts.

    def _actor_temperature_update(
        self,
        batch,
        metrics: OptimizerMetrics,
    ) -> OptimizerMetrics:
        config = self.config
        batch_size = batch.observation.shape[0]
        actor_observation = torch.cat((batch.observation, batch.next_observation), dim=0)
        critic_observation = torch.cat((batch.observation, batch.critic_context), dim=-1)

        distribution = self.actor(actor_observation, training=True)
        sample = sample_policy(
            distribution,
            action_transform=config.network.action_transform,
            action_scale=config.network.action_scale,
            generator=self.generator,
        )
        action = sample.action[:batch_size]
        log_probability = sample.log_probability[:batch_size]
        q = self.critic(critic_observation, action, training=False).q
        result: ActorLoss = actor_loss(
            log_probability,
            torch.minimum(q[0], q[1]),
            action,
            batch.action,
            self.log_temperature.detach().exp(),
            behavior_cloning_coefficient=config.optimization.behavior_cloning_coefficient,
        )
        actor_parameters = list(self.actor.parameters())
        scaled_gradients = self._gradients(result.loss * self.loss_scale.scale, actor_parameters)
        actor_gradients = unscale_gradients(self.loss_scale, scaled_gradients)
        actor_finite = gradients_are_finite(actor_gradients)
        actor_rate = self._learning_rate(self.actor_schedule_step) * config.optimization.actor_learning_rate_multiplier
        self._apply_adam_if_finite(
            actor_parameters,
            self.actor_adam,
            actor_gradients,
            actor_rate,
            actor_finite,
            self._residual_mean_transform(),
        )
        project_unit_parameters(self.actor, config.network.projection_epsilon)
        self.loss_scale = update_loss_scale(
            self.loss_scale,
            actor_finite,
            growth_interval=config.optimization.loss_scale_growth_interval,
            growth_factor=config.optimization.loss_scale_growth_factor,
            backoff_factor=config.optimization.loss_scale_backoff_factor,
            enabled=self.loss_scaling,
        )
        self.actor_schedule_step += 1

        temperature_result: TemperatureLoss = temperature_loss(
            self.log_temperature,
            result.entropy,
            config.exploration.target_entropy(batch.action.shape[-1], config.network.action_scale),
        )
        (temperature_gradient,) = self._gradients(temperature_result.loss, [self.log_temperature])
        temperature_rate = self._learning_rate(self.temperature_schedule_step)
        self._apply_adam_if_finite(
            [self.log_temperature],
            self.temperature_adam,
            [temperature_gradient],
            temperature_rate,
            True,
        )
        self.temperature_schedule_step += 1

        return _record_actor(metrics, result, temperature_result, actor_finite)

    def _critic_update(
        self,
        batch,
        rewards: torch.Tensor,
        metrics: OptimizerMetrics,
    ) -> OptimizerMetrics:
        config = self.config
        batch_size = batch.observation.shape[0]
        with torch.no_grad():
            next_distribution = self.actor(batch.next_observation, training=False)
            next_sample = sample_policy(
                next_distribution,
                action_transform=config.network.action_transform,
                action_scale=config.network.action_scale,
                generator=self.generator,
            )
            current_observation = torch.cat((batch.observation, batch.critic_context), dim=-1)
            next_observation = torch.cat((batch.next_observation, batch.next_critic_context), dim=-1)
            observation = torch.cat((current_observation, next_observation), dim=0)
            action = torch.cat((batch.action, next_sample.action), dim=0)

            target_output = self.target_critic(observation, action, training=True)
            next_q = target_output.q[:, batch_size:]
            next_log_probability = target_output.log_probability[:, batch_size:]
            selected_log_probability = select_min_q_log_probability(next_q, next_log_probability)
            temperature_value = self.log_temperature.detach().exp()
            temperature_log_probability = temperature_value * next_sample.log_probability
            target_probability = categorical_td_target(
                selected_log_probability,
                rewards,
                batch.terminated,
                temperature_log_probability,
                bootstrap_discount=self.replay_spec.bootstrap_discount,
                value_min=-config.reward_normalization.normalized_return_bound,
                value_max=config.reward_normalization.normalized_return_bound,
            )

        critic_output = self.critic(observation, action, training=True)
        predicted_log_probability = critic_output.log_probability[:, :batch_size]
        critic_loss = categorical_cross_entropy(target_probability, predicted_log_probability)

        critic_parameters = list(self.critic.parameters())
        scaled_gradients = self._gradients(critic_loss * self.loss_scale.scale, critic_parameters)
        critic_gradients = unscale_gradients(self.loss_scale, scaled_gradients)
        critic_finite = gradients_are_finite(critic_gradients)
        critic_rate = self._learning_rate(self.critic_schedule_step)
        self._apply_adam_if_finite(critic_parameters, self.critic_adam, critic_gradients, critic_rate, critic_finite)
        project_unit_parameters(self.critic, config.network.projection_epsilon)
        self.loss_scale = update_loss_scale(
            self.loss_scale,
            critic_finite,
            growth_interval=config.optimization.loss_scale_growth_interval,
            growth_factor=config.optimization.loss_scale_growth_factor,
            backoff_factor=config.optimization.loss_scale_backoff_factor,
            enabled=self.loss_scaling,
        )
        self.critic_schedule_step += 1

        with torch.no_grad():
            ema_update_(
                list(self.target_critic.parameters()),
                list(self.critic.parameters()),
                config.optimization.target_tau,
            )
        self.global_update_step += 1
        return _record_critic(metrics, critic_loss.detach(), critic_finite)

    def _optimizer_attempt(
        self,
        metrics: OptimizerMetrics,
        objective_weights: torch.Tensor,
        frame_dt: float,
    ) -> OptimizerMetrics:
        config = self.config
        batch = sample_replay(self.replay, generator=self.generator)
        rewards = relabel_rewards(batch, objective_weights, frame_dt)
        if config.reward_normalization.enabled:
            rewards = normalize_rewards(
                self.reward_normalizer,
                rewards,
                bound=config.reward_normalization.normalized_return_bound,
                epsilon=config.reward_normalization.epsilon,
            )
        if self.global_update_step % config.optimization.actor_update_period == 0:
            metrics = self._actor_temperature_update(batch, metrics)
        return self._critic_update(batch, rewards, metrics)

    # Collection.

    @torch.no_grad()
    def _collection_action(self, observation: torch.Tensor) -> torch.Tensor:
        config = self.config
        if config.exploration.warmup_action == "policy" or self.replay.size >= self.replay_spec.minimum_size:
            action, self.exploration = collection_action(
                self.actor,
                observation,
                self.exploration,
                self.cdf,
                stochastic=True,
                generator=self.generator,
                action_transform=config.network.action_transform,
                action_scale=config.network.action_scale,
            )
            return action
        action = torch.empty(
            self.exploration.noise.shape,
            dtype=torch.float32,
            device=self.device,
        )
        action.uniform_(-config.network.action_scale, config.network.action_scale, generator=self.generator)
        return action

    @torch.no_grad()
    def initial_action(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the first action for the reset observation."""
        return self._collection_action(observation)

    def _validate_transition(self, transition: Transition, objective_weights: torch.Tensor) -> None:
        spec = self.replay_spec
        diagnostic_width = self.logging.termination_cause_count.numel() + self.logging.tracking_error_sum.numel()
        float_expected = {
            "action": (spec.world_count, spec.action_dim),
            "objective_terms": (spec.world_count, spec.objective_term_count),
            "episode_reference_progress": (spec.world_count,),
            "termination_diagnostics": (spec.world_count, diagnostic_width),
            "next_observation": (spec.world_count, spec.observation_dim),
            "next_critic_context": (spec.world_count, spec.critic_context_dim),
            "post_reset_observation": (spec.world_count, spec.observation_dim),
            "post_reset_critic_context": (spec.world_count, spec.critic_context_dim),
        }
        for name, shape in float_expected.items():
            value = getattr(transition, name)
            if tuple(value.shape) != shape:
                raise ValueError(f"transition {name} has shape {tuple(value.shape)}; expected {shape}")
            if value.dtype != torch.float32:
                raise TypeError(f"transition {name} has dtype {value.dtype}; expected float32")
        for name in ("terminated", "truncated"):
            value = getattr(transition, name)
            expected_shape = (spec.world_count,)
            if tuple(value.shape) != expected_shape:
                raise ValueError(f"transition {name} has shape {tuple(value.shape)}; expected {expected_shape}")
            if value.dtype != torch.bool and value.dtype.is_floating_point:
                raise TypeError(f"transition {name} must be bool or integer, got {value.dtype}")
        expected_weights = (spec.objective_term_count,)
        if tuple(objective_weights.shape) != expected_weights:
            raise ValueError(f"objective_weights has shape {tuple(objective_weights.shape)}; expected {expected_weights}")
        if objective_weights.dtype != torch.float32:
            raise TypeError(f"objective_weights must be float32, got {objective_weights.dtype}")

    def consume_transition(
        self,
        transition: Transition,
        objective_weights: torch.Tensor,
        frame_dt: float,
        target_voc_scale: float,
        stage_changed: bool,
        reset_logging: bool,
    ) -> tuple[torch.Tensor, LearnerMetrics]:
        """Consume one vector transition, run its scheduled updates, and return the next action."""
        config = self.config
        self._validate_transition(transition, objective_weights)
        frame_dt = float(frame_dt)
        target_voc_scale = float(target_voc_scale)
        stage_changed = bool(stage_changed)
        reset_logging = bool(reset_logging)

        if stage_changed:
            if config.replay.clear_on_stage_change:
                self.replay = clear_replay(self.replay)
            else:
                self.replay = flush_pending(self.replay)
            applied_index, target_index, settling_index = self.context_indices
            settling_complete = self.critic_context[:, settling_index] >= 1.0
            applied = torch.where(
                settling_complete,
                torch.full_like(self.critic_context[:, applied_index], target_voc_scale),
                self.critic_context[:, applied_index],
            )
            self.critic_context[:, applied_index] = applied
            self.critic_context[:, target_index] = target_voc_scale

        terminated = transition.terminated.to(torch.bool)
        truncated = transition.truncated.to(torch.bool)
        one_step_reward = frame_dt * torch.einsum("wt,t->w", transition.objective_terms, objective_weights)
        if config.reward_normalization.enabled:
            self.reward_normalizer = update_reward_normalizer(
                self.reward_normalizer,
                one_step_reward,
                terminated,
                truncated,
                discount=config.discount,
                moments_epsilon=config.reward_normalization.running_moments_epsilon,
            )
        self.replay = insert_replay(
            self.replay,
            ReplayInsert(
                observation=self.observation,
                action=transition.action,
                objective_terms=transition.objective_terms,
                terminated=terminated,
                truncated=truncated,
                next_observation=transition.next_observation,
                critic_context=self.critic_context,
                next_critic_context=transition.next_critic_context,
            ),
        )
        self.environment_steps += config.world_count

        ready = can_sample(self.replay)
        accrued_credit = self.update_credit
        if ready:
            accrued_credit = np.float32(accrued_credit + np.float32(config.updates_per_collection))
        update_count = int(math.floor(float(accrued_credit)))
        if update_count > self.maximum_updates:
            raise RuntimeError(f"update_count {update_count} exceeds maximum_updates {self.maximum_updates}")

        accumulator = zero_optimizer_metrics(self.device)
        for _ in range(update_count):
            accumulator = self._optimizer_attempt(accumulator, objective_weights, frame_dt)

        logging = accumulate_logging(
            self.logging,
            accumulator,
            transition,
            terminated,
            truncated,
            one_step_reward,
            objective_weights,
            frame_dt,
        )
        self.update_credit = np.float32(accrued_credit - np.float32(update_count))
        self.logging = reset_logging_window(logging) if reset_logging else logging
        self.observation.copy_(transition.post_reset_observation)
        self.critic_context.copy_(transition.post_reset_critic_context)

        action = self._collection_action(self.observation)
        return action, self._finalize_metrics(logging)

    def _finalize_metrics(self, logging: LoggingState) -> LearnerMetrics:
        config = self.config
        accumulator = logging.optimizer
        environment_step_count = logging.environment_step_count
        action_value_count = environment_step_count * self.exploration.noise.shape[1]
        episode_count = logging.episode_count
        return LearnerMetrics(
            actor_loss_mean_per_update=_mean(accumulator.actor_loss, accumulator.actor_attempts),
            actor_entropy_mean_per_update=_mean(accumulator.actor_entropy, accumulator.actor_attempts),
            actor_skipped_fraction=_mean(
                torch.as_tensor(float(accumulator.actor_skips), device=self.device), accumulator.actor_attempts
            ),
            critic_loss_mean_per_update=_mean(accumulator.critic_loss, accumulator.critic_attempts),
            critic_skipped_fraction=_mean(
                torch.as_tensor(float(accumulator.critic_skips), device=self.device), accumulator.critic_attempts
            ),
            temperature_loss_mean_per_update=_mean(accumulator.temperature_loss, accumulator.temperature_attempts),
            temperature_value_mean_per_update=_mean(accumulator.temperature_value, accumulator.temperature_attempts),
            actor_update_count=accumulator.actor_attempts,
            critic_update_count=accumulator.critic_attempts,
            reward_mean_per_env_step=_mean(logging.objective_contribution_sum.sum(), environment_step_count),
            objective_contribution_mean_per_env_step=_mean(logging.objective_contribution_sum, environment_step_count),
            episode_return_mean_per_completed_episode=_mean(logging.episode_return_sum, episode_count),
            episode_length_mean_per_completed_episode=_mean(logging.episode_length_sum, episode_count),
            episode_reference_progress_mean_per_completed_episode=_mean(
                logging.episode_reference_progress_sum, episode_count
            ),
            episode_count=episode_count,
            reference_end_count=logging.reference_end_count,
            termination_cause_count=logging.termination_cause_count,
            tracking_error_mean_per_env_step=_mean(logging.tracking_error_sum, environment_step_count),
            action_abs_mean_per_env_action=_mean(logging.action_abs_sum, action_value_count),
            replay_size=self.replay.size,
            reward_scale_denominator=reward_scale_denominator(
                self.reward_normalizer,
                bound=config.reward_normalization.normalized_return_bound,
            ),
            loss_scale=self.loss_scale.scale,
        )


def _record_actor(
    metrics: OptimizerMetrics,
    actor: ActorLoss,
    temperature: TemperatureLoss,
    finite: bool,
) -> OptimizerMetrics:
    return replace(
        metrics,
        actor_loss=metrics.actor_loss + actor.loss.detach(),
        actor_entropy=metrics.actor_entropy + actor.entropy.detach(),
        actor_attempts=metrics.actor_attempts + 1,
        actor_skips=metrics.actor_skips + (0 if finite else 1),
        temperature_loss=metrics.temperature_loss + temperature.loss.detach(),
        temperature_value=metrics.temperature_value + temperature.value.detach(),
        temperature_attempts=metrics.temperature_attempts + 1,
    )


def _record_critic(metrics: OptimizerMetrics, loss: torch.Tensor, finite: bool) -> OptimizerMetrics:
    return replace(
        metrics,
        critic_loss=metrics.critic_loss + loss,
        critic_attempts=metrics.critic_attempts + 1,
        critic_skips=metrics.critic_skips + (0 if finite else 1),
    )
