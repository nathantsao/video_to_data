# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-only FlashSAC policy inference for the torch XPU learner.

Torch port of ``flash_chord.training.flash_sac.evaluation``. Differences from the JAX module:

- No ``jax.jit``/AOT compile. ``compile_policy_action`` returns a direct-call callable that checks
  the observation shape the JAX executable was specialized to.
- The actor state is a ``dict`` of parameters and buffers (``Actor.state_dict()`` layout). It is
  applied with ``torch.func.functional_call`` in place of ``actor.apply``.
- The PRNG key is a CPU ``torch.Generator`` state (``uint8`` tensor). The stochastic path advances
  it with a generator, and the deterministic path returns it unchanged.
- The checkpoint is the single ``torch.save`` file written by ``save_learner_checkpoint``. The
  actor payload is read directly because ``load_learner_checkpoint`` requires an exact replay spec.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.func import functional_call

from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac_xpu.checkpoint import CHECKPOINT_FORMAT, CHECKPOINT_VERSION
from flash_chord.training.flash_sac_xpu.learner import compute_dtype
from flash_chord.training.flash_sac_xpu.network import (
    Actor,
    deterministic_action,
    policy_sample_from_noise,
    project_unit_parameters,
)

ActorInferenceState = dict[str, torch.Tensor]


@dataclass(frozen=True)
class EvaluationConfig:
    """Checkpoint reconstruction and policy-sampling settings."""

    checkpoint: str
    deterministic: bool = True
    use_checkpoint_config: bool = True
    validate_policy_schema: bool = True
    world_count: int = 4096
    start_frame: int = 0
    reset_mode: str = "explicit"
    motion_start_frame: int | None = None
    motion_end_frame: int | None = None
    metrics_output: str | None = None
    object_trajectories_output: str | None = None
    source_root: str | None = None

    def __post_init__(self) -> None:
        if not self.checkpoint:
            raise ValueError("evaluation checkpoint must be specified")
        if self.world_count <= 0:
            raise ValueError(f"evaluation world_count must be positive, got {self.world_count}")
        if self.start_frame < 0:
            raise ValueError(f"evaluation start_frame must be non-negative, got {self.start_frame}")
        if self.reset_mode not in ("explicit", "sampled_settled"):
            raise ValueError(f"evaluation reset_mode must be 'explicit' or 'sampled_settled', got {self.reset_mode!r}")
        if self.motion_start_frame is not None and self.motion_start_frame < 0:
            raise ValueError(
                f"evaluation motion_start_frame must be non-negative or None, got {self.motion_start_frame}"
            )
        if self.motion_end_frame is not None and self.motion_end_frame < -1:
            raise ValueError(
                f"evaluation motion_end_frame must be -1, non-negative, or None, got {self.motion_end_frame}"
            )


def _generator_state(seed: int) -> torch.Tensor:
    """Return the CPU generator state equivalent to the JAX ``PRNGKey(seed)`` key."""
    return torch.Generator().manual_seed(seed).get_state()


def create_actor_template(
    training: TrainingConfig,
    observation_dim: int,
    action_dim: int,
    *,
    device: torch.device | None = None,
) -> tuple[Actor, ActorInferenceState]:
    """Create only the actor state needed to restore an inference checkpoint."""
    if observation_dim <= 0 or action_dim <= 0:
        raise ValueError(f"observation_dim and action_dim must be positive, got {observation_dim} and {action_dim}")
    dtype = compute_dtype(training)
    torch.manual_seed(training.seed)
    actor = Actor(observation_dim, action_dim, training.network, dtype)
    project_unit_parameters(actor, training.network.projection_epsilon)
    if device is not None:
        actor = actor.to(device)
    state: ActorInferenceState = {name: value.detach().clone() for name, value in actor.state_dict().items()}
    return actor, state


def load_actor_checkpoint(
    checkpoint: str,
    template: ActorInferenceState,
    device: torch.device | None = None,
) -> tuple[ActorInferenceState, dict[str, str]]:
    """Restore the actor payload of a learner checkpoint into the template layout.

    Torch equivalent of the JAX ``load_actor_checkpoint``. It validates the payload format and
    version, and the ``algorithm`` and ``checkpoint_kind`` metadata keys, as the JAX loader does.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"checkpoint format must be {CHECKPOINT_FORMAT!r}, got {payload.get('format')!r}")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint version must be {CHECKPOINT_VERSION}, got {payload.get('version')!r}")
    metadata = payload["metadata"]
    if metadata.get("algorithm") != "flash_sac":
        raise ValueError(f"checkpoint algorithm must be 'flash_sac', got {metadata.get('algorithm')!r}")
    if metadata.get("checkpoint_kind") != "policy":
        raise ValueError(f"checkpoint_kind must be 'policy', got {metadata.get('checkpoint_kind')!r}")

    saved = payload["actor"]
    if set(saved) != set(template):
        raise ValueError(f"actor checkpoint keys do not match the template: {sorted(set(saved) ^ set(template))}")
    for name, reference in template.items():
        if tuple(saved[name].shape) != tuple(reference.shape):
            raise ValueError(f"actor checkpoint {name} has shape {tuple(saved[name].shape)}, expected {tuple(reference.shape)}")
    state = {name: saved[name].to(device=device or reference.device, dtype=reference.dtype) for name, reference in template.items()}
    return state, metadata


def compile_policy_action(
    actor: Actor,
    state: ActorInferenceState,
    observation: torch.Tensor,
    key: torch.Tensor,
    *,
    deterministic: bool,
    action_transform: str = "tanh",
    action_scale: float = 1.0,
) -> Callable:
    """Return one actor-only inference callable fixed to the observation shape (no compilation)."""
    expected_shape = tuple(observation.shape)

    def policy_action(current: ActorInferenceState, current_observation: torch.Tensor, current_key: torch.Tensor):
        if tuple(current_observation.shape) != expected_shape:
            raise ValueError(
                f"policy observation must have shape {expected_shape}, got {tuple(current_observation.shape)}"
            )
        with torch.no_grad():
            distribution = functional_call(actor, current, (current_observation,), {"training": False})
            if deterministic:
                return (
                    deterministic_action(
                        distribution,
                        action_transform=action_transform,
                        action_scale=action_scale,
                    ),
                    current_key,
                )
            # The key is a CPU generator state, which an XPU generator cannot restore.
            # Draw the noise on the CPU and move it to the observation device.
            generator = torch.Generator()
            generator.set_state(current_key)
            noise = torch.randn(
                distribution.mean.shape,
                dtype=distribution.mean.dtype,
                generator=generator,
            ).to(distribution.mean.device)
            action = policy_sample_from_noise(
                distribution,
                noise,
                action_transform=action_transform,
                action_scale=action_scale,
            ).action
            return action, generator.get_state()

    return policy_action


def load_policy_for_inference(
    checkpoint: str,
    training: TrainingConfig,
    observation: torch.Tensor,
    action_dim: int,
    *,
    deterministic: bool,
    device: torch.device | None = None,
) -> tuple[ActorInferenceState, Callable, torch.Tensor, dict[str, str]]:
    """Restore a world-count-independent actor and bind it to the evaluation batch shape."""
    if observation.ndim != 2:
        raise ValueError(f"evaluation observation must be rank two, got {tuple(observation.shape)}")
    actor, template = create_actor_template(
        training,
        observation.shape[1],
        action_dim,
        device=device,
    )
    state, metadata = load_actor_checkpoint(checkpoint, template, device=device)
    key = _generator_state(training.seed)
    policy_action = compile_policy_action(
        actor,
        state,
        observation,
        key,
        deterministic=deterministic,
        action_transform=training.network.action_transform,
        action_scale=training.network.action_scale,
    )
    return state, policy_action, key, metadata
