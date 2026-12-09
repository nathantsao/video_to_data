# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rsl_rl VecEnv adapter over the Warp RLEnv, for torch-based training on Intel XPU."""

from __future__ import annotations

from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from flash_chord.envs.rl import RLEnv
from flash_chord.lifecycle.curriculum import CurriculumStage
from flash_chord.lifecycle.termination import PackedTerminationDiagnostics, TerminationDiagnostics
from flash_chord.objectives.composition import CurriculumObjective, ObjectiveDiagnostics
from flash_chord.runtime.torch_interop import from_torch, to_torch, torch_device_for


class WarpTorchVecEnv(VecEnv):
    """Expose a Warp ``RLEnv`` through the rsl_rl ``VecEnv`` interface.

    Observations and rewards are zero-copy torch views of Warp buffers. Actions are copied from
    torch into the Warp action buffer by reference (``from_torch``) and consumed by ``RLEnv.step``.
    """

    def __init__(self, env: RLEnv, *, clip_actions: float | None = None) -> None:
        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = int(env.world_count)
        self.num_actions = int(env.action_input.size // self.num_envs)
        self.device = torch_device_for(env.device)
        self.obs_dim = int(env.observation_dim)
        # RLEnv publishes the reference frame count; episodes end at the last frame.
        self.max_episode_length = int(env.reference.num_frames - 1)
        # RLEnv keeps running (in-progress) episode counters; rsl_rl reads them as episode_length_buf.
        self.episode_length_buf = to_torch(env.running_length)
        self.cfg: dict = {}
        self._observation = to_torch(env.observation, (self.num_envs, self.obs_dim))
        self._reward = to_torch(env.reward)
        self._done = to_torch(env.done)
        self._truncation = to_torch(env.truncation)
        self._terminal_observation = (
            to_torch(env.terminal_observation, (self.num_envs, self.obs_dim))
            if env.terminal_observation is not None
            else None
        )
        self.env.reset()

    def get_observations(self) -> TensorDict:
        """Return the current policy observation as a TensorDict with the ``policy`` group."""
        return TensorDict({"policy": self._observation}, batch_size=[self.num_envs], device=self.device)

    def reset(self) -> tuple[TensorDict, dict]:
        """Reset all worlds and return the observation and an empty extras dict."""
        self.env.reset()
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Advance one RL step.

        Returns the post-step observation, reward ``(num_envs,)``, done ``(num_envs,)`` (terminated or
        truncated), and extras with ``time_outs`` (truncation) and, when terminal states are captured,
        ``time_outs_obs`` (the pre-reset observation of each world).
        """
        action = actions.to(device=self.device, dtype=torch.float32)
        if self.clip_actions is not None:
            action = action.clamp(-self.clip_actions, self.clip_actions)
        warp_action = from_torch(action.reshape(-1), dtype=wp.float32)
        self.env.step(warp_action)

        reward = self._reward.clone()
        truncated = self._truncation.bool()
        dones = self._done.bool() | truncated
        extras: dict = {"time_outs": truncated}
        if self._terminal_observation is not None:
            extras["time_outs_obs"] = TensorDict(
                {"policy": self._terminal_observation.clone()}, batch_size=[self.num_envs], device=self.device
            )
        return self.get_observations(), reward, dones, extras


@dataclass
class TorchVectorStep:
    """One vectorized environment transition and completed-episode metrics (torch mirror of ``VectorStep``)."""

    observation: torch.Tensor
    reward: torch.Tensor | None
    terminated: torch.Tensor
    truncated: torch.Tensor
    episode_return: torch.Tensor | None
    episode_length: torch.Tensor | None
    episode_reference_progress: torch.Tensor | None
    objective_terms: torch.Tensor | None = None
    termination_causes: torch.Tensor | None = None
    tracking_errors: torch.Tensor | None = None
    terminal_observation: torch.Tensor | None = None
    critic_context: torch.Tensor | None = None
    terminal_critic_context: torch.Tensor | None = None


class WarpTorchRLEnv:
    """Zero-copy torch view adapter for ``RLEnv``, mirroring ``WarpRLEnv`` for the torch FlashSAC runner.

    Kept separate from ``WarpTorchVecEnv`` because the rsl_rl ``VecEnv`` contract (tuple ``step``,
    ``(TensorDict, dict)`` ``reset``) is consumed by the PPO and rsl_rl FlashSAC runners.
    """

    def __init__(
        self,
        env: RLEnv,
        *,
        publish_diagnostics: bool = True,
        publish_step_metrics: bool = True,
    ) -> None:
        self.env = env
        self.publish_diagnostics = publish_diagnostics
        self.publish_step_metrics = publish_step_metrics
        self.world_count = int(env.world_count)
        self.observation_dim = int(env.observation_dim)
        self.action_dim = int(env.action.action_dim)
        self.device = torch_device_for(env.device)
        self.frame_dt = float(getattr(env, "frame_dt", 1.0))
        self.reset_to_first_frame_probability = getattr(env, "reset_to_first_frame_probability", None)
        self.immediate_first_frame_probability = getattr(env, "immediate_first_frame_probability", None)
        objective = getattr(env, "objective", None)
        if isinstance(objective, ObjectiveDiagnostics):
            self.objective_term_names = objective.term_names
            self._objective_terms = objective.terms
        else:
            self.objective_term_names = ()
            self._objective_terms = None
        termination = getattr(env, "termination", None)
        if isinstance(termination, TerminationDiagnostics):
            self.termination_cause_names = termination.cause_names
            self.tracking_error_names = termination.error_names
            self._termination_cause_arrays = termination.cause_arrays
            self._tracking_error_arrays = termination.error_arrays
        else:
            self.termination_cause_names = ()
            self.tracking_error_names = ()
            self._termination_cause_arrays = ()
            self._tracking_error_arrays = ()
        if isinstance(termination, PackedTerminationDiagnostics):
            expected_names = self.termination_cause_names + self.tracking_error_names
            if termination.packed_diagnostic_names != expected_names:
                raise ValueError(
                    f"packed termination diagnostics are {termination.packed_diagnostic_names}; "
                    f"expected {expected_names}"
                )
            self._packed_termination_diagnostics = termination.packed_diagnostics
        else:
            self._packed_termination_diagnostics = None
        self._episode_reference_progress_array = getattr(env, "episode_reference_progress", None)
        self.critic_context_names = tuple(getattr(env, "critic_context_names", ()))
        self.critic_context_dim = len(self.critic_context_names)
        terminal_observation = getattr(env, "terminal_observation", None)
        critic_context = getattr(env, "critic_context", None)
        terminal_critic_context = getattr(env, "terminal_critic_context", None)
        terminal_outputs = (terminal_observation, critic_context, terminal_critic_context)
        if any(output is None for output in terminal_outputs):
            if not all(output is None for output in terminal_outputs):
                raise ValueError("terminal observation and both critic contexts must be configured together")
            if self.critic_context_names:
                raise ValueError("critic context names require configured terminal-state buffers")
            self._terminal_observation_array = None
            self._critic_context_array = None
            self._terminal_critic_context_array = None
        else:
            if self.critic_context_dim == 0:
                raise ValueError("configured terminal-state buffers require non-empty critic context names")
            self._terminal_observation_array = terminal_observation
            self._critic_context_array = critic_context
            self._terminal_critic_context_array = terminal_critic_context

    @property
    def initial_critic_context(self) -> torch.Tensor:
        """Return the zero-copy context initialized by the most recent reset."""
        if self._critic_context_array is None:
            raise RuntimeError("environment was not configured to capture terminal state")
        return to_torch(self._critic_context_array, (self.world_count, self.critic_context_dim))

    def reset(self) -> torch.Tensor:
        observation = self.env.reset()
        return to_torch(observation, (self.world_count, self.observation_dim))

    def step(self, action: torch.Tensor) -> TorchVectorStep:
        expected = (self.world_count, self.action_dim)
        if tuple(action.shape) != expected:
            raise ValueError(f"action has shape {tuple(action.shape)}; expected {expected}")
        action = action.to(device=self.device, dtype=torch.float32)
        warp_action = from_torch(action.reshape(-1), dtype=wp.float32)
        observation, _, terminated, truncated = self.env.step(warp_action)
        objective_terms = None
        if self._objective_terms is not None:
            objective_terms = to_torch(self._objective_terms, (self.world_count, len(self.objective_term_names)))
        termination_causes = None
        tracking_errors = None
        if self.publish_diagnostics:
            termination_causes, tracking_errors = self.transition_diagnostics()
        reward = None
        episode_return = None
        episode_length = None
        episode_reference_progress = None
        if self.publish_step_metrics:
            reward, episode_return, episode_length, episode_reference_progress = self.transition_metrics()
        terminal_observation = None
        critic_context = None
        terminal_critic_context = None
        if self._terminal_observation_array is not None:
            terminal_observation = to_torch(
                self._terminal_observation_array, (self.world_count, self.observation_dim)
            )
            critic_context = to_torch(self._critic_context_array, (self.world_count, self.critic_context_dim))
            terminal_critic_context = to_torch(
                self._terminal_critic_context_array, (self.world_count, self.critic_context_dim)
            )
        return TorchVectorStep(
            observation=to_torch(observation, (self.world_count, self.observation_dim)),
            reward=reward,
            terminated=to_torch(terminated),
            truncated=to_torch(truncated),
            episode_return=episode_return,
            episode_length=episode_length,
            episode_reference_progress=episode_reference_progress,
            objective_terms=objective_terms,
            termination_causes=termination_causes,
            tracking_errors=tracking_errors,
            terminal_observation=terminal_observation,
            critic_context=critic_context,
            terminal_critic_context=terminal_critic_context,
        )

    def transition_metrics(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create zero-copy views of latest reward and completed-episode summaries on demand."""
        return (
            to_torch(self.env.reward),
            to_torch(self.env.episode_return),
            to_torch(self.env.episode_length),
            to_torch(self.env.episode_reference_progress),
        )

    def transition_diagnostics(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Reduce optional termination diagnostics on demand before the next environment step."""
        termination_causes = None
        if self._termination_cause_arrays:
            termination_causes = torch.stack([to_torch(array) for array in self._termination_cause_arrays], dim=-1)
        tracking_errors = None
        if self._tracking_error_arrays:
            per_world_maxima = [
                to_torch(array, (self.world_count, array.size // self.world_count)).max(dim=-1).values
                for array in self._tracking_error_arrays
            ]
            tracking_errors = torch.stack(per_world_maxima, dim=-1)
        return termination_causes, tracking_errors

    def transition_logging_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stream-ordered zero-copy inputs for the logging-window reduction."""
        if self._episode_reference_progress_array is None:
            raise RuntimeError("environment does not expose completed-episode reference progress")
        if self._packed_termination_diagnostics is None:
            raise RuntimeError("environment termination does not expose packed diagnostics")
        diagnostic_width = len(self.termination_cause_names) + len(self.tracking_error_names)
        return (
            to_torch(self._episode_reference_progress_array, (self.world_count,)),
            to_torch(self._packed_termination_diagnostics, (self.world_count, diagnostic_width)),
        )

    def set_curriculum(self, stage: CurriculumStage) -> None:
        """Update captured VOC, objective, and optional reset buffers between learner iterations."""
        if not isinstance(self.env.objective, CurriculumObjective):
            raise TypeError("curriculum objective weights require a CurriculumObjective strategy")
        stage.weights_for(self.env.objective.term_names)
        reset_setter = getattr(self.env, "set_reset_to_first_frame_probability", None)
        if reset_setter is None:
            if stage.reset_to_first_frame_probability is not None:
                raise TypeError(
                    "reset_to_first_frame_probability requires an environment exposing the corresponding setter"
                )
        else:
            self.reset_to_first_frame_probability = reset_setter(stage.reset_to_first_frame_probability)
        immediate_setter = getattr(self.env, "set_immediate_first_frame_probability", None)
        if immediate_setter is None:
            if stage.immediate_first_frame_probability is not None:
                raise TypeError(
                    "immediate_first_frame_probability requires an environment exposing the corresponding setter"
                )
        else:
            self.immediate_first_frame_probability = immediate_setter(stage.immediate_first_frame_probability)
        self.env.set_voc_scale(stage.voc_scale)
        self.env.objective.set_weights(stage.objective_weights)
