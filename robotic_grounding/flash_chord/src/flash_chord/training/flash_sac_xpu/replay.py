# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-capacity n-step replay ring for FlashSAC on torch.

Port of ``flash_chord.training.flash_sac.replay``. Ring and pending-window counters are host-side
ints. Payload tensors live on the requested device. Mutating functions update the state in place
and return it, so callers can keep the JAX-style ``state = insert_replay(state, transition)`` shape.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

_STORAGE_DTYPES = {"float32": torch.float32, "float16": torch.float16}


@dataclass(frozen=True)
class ReplaySpec:
    """Static replay geometry and sampling policy."""

    capacity: int
    world_count: int
    observation_dim: int
    action_dim: int
    objective_term_count: int
    critic_context_dim: int
    n_step: int
    discount: float
    batch_size: int
    minimum_size: int
    observation_storage_dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity}")
        if not 0 < self.minimum_size <= self.capacity:
            raise ValueError(
                f"minimum_size must be in [1, capacity], got {self.minimum_size} for capacity {self.capacity}"
            )
        if not 0 < self.batch_size <= self.capacity:
            raise ValueError(f"batch_size must be in [1, capacity], got {self.batch_size} for capacity {self.capacity}")
        if self.n_step <= 0:
            raise ValueError(f"n_step must be positive, got {self.n_step}")
        if not math.isfinite(self.discount) or not 0.0 < self.discount <= 1.0:
            raise ValueError(f"discount must be finite and in (0, 1], got {self.discount}")
        dimensions = {
            "world_count": self.world_count,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "objective_term_count": self.objective_term_count,
            "critic_context_dim": self.critic_context_dim,
        }
        invalid_dimensions = {name: value for name, value in dimensions.items() if value <= 0}
        if invalid_dimensions:
            raise ValueError(f"replay dimensions must be positive, got {invalid_dimensions}")
        if self.capacity < self.world_count:
            raise ValueError(
                f"capacity {self.capacity} must hold at least one {self.world_count}-world transition batch"
            )
        if self.observation_storage_dtype not in _STORAGE_DTYPES:
            raise ValueError(
                f"observation_storage_dtype must be 'float32' or 'float16', got {self.observation_storage_dtype!r}"
            )

    @property
    def bootstrap_discount(self) -> float:
        """Discount applied to the bootstrap value after ``n_step`` transitions."""
        return self.discount**self.n_step


@dataclass(frozen=True)
class ReplayMemory:
    """Logical bytes for persistent and sampled replay arrays and counters."""

    bytes_per_transition: int
    ring_bytes: int
    pending_bytes: int
    counter_bytes: int
    sampled_batch_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.ring_bytes + self.pending_bytes + self.counter_bytes


def replay_memory(spec: ReplaySpec) -> ReplayMemory:
    """Return logical replay bytes without allocating storage."""
    observation_bytes = _STORAGE_DTYPES[spec.observation_storage_dtype].itemsize
    float32_count = spec.action_dim + spec.objective_term_count + 2 * spec.critic_context_dim
    bytes_per_transition = 2 * spec.observation_dim * observation_bytes + 4 * float32_count + 2
    sampled_float_count = 2 * spec.observation_dim + float32_count
    pending_entries = (spec.n_step - 1) * spec.world_count
    return ReplayMemory(
        bytes_per_transition=bytes_per_transition,
        ring_bytes=spec.capacity * bytes_per_transition,
        pending_bytes=pending_entries * bytes_per_transition,
        counter_bytes=4 * torch.int32.itemsize,
        sampled_batch_bytes=spec.batch_size * (4 * sampled_float_count + 2),
    )


@dataclass
class ReplayInsert:
    """One vector-env transition before n-step aggregation."""

    observation: torch.Tensor
    action: torch.Tensor
    objective_terms: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    next_observation: torch.Tensor
    critic_context: torch.Tensor
    next_critic_context: torch.Tensor


@dataclass
class ReplayBatch:
    """Sampled or explicitly gathered replay entries, observations in float32."""

    observation: torch.Tensor
    action: torch.Tensor
    discounted_objective_terms: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    next_observation: torch.Tensor
    critic_context: torch.Tensor
    next_critic_context: torch.Tensor


@dataclass
class ReplayState:
    """Committed FIFO ring plus the in-flight n-step pending window."""

    spec: ReplaySpec
    storage: dict[str, torch.Tensor]
    pending: dict[str, torch.Tensor]
    size: int = 0
    write_index: int = 0
    pending_size: int = 0
    pending_write_index: int = 0


def _allocate(spec: ReplaySpec, leading: tuple[int, ...], device: torch.device | None) -> dict[str, torch.Tensor]:
    """Allocate one payload per field. ``leading`` is the full leading shape of every field."""
    observation_dtype = _STORAGE_DTYPES[spec.observation_storage_dtype]
    return {
        "observation": torch.zeros((*leading, spec.observation_dim), dtype=observation_dtype, device=device),
        "action": torch.zeros((*leading, spec.action_dim), dtype=torch.float32, device=device),
        "objective_terms": torch.zeros((*leading, spec.objective_term_count), dtype=torch.float32, device=device),
        "terminated": torch.zeros(leading, dtype=torch.bool, device=device),
        "truncated": torch.zeros(leading, dtype=torch.bool, device=device),
        "next_observation": torch.zeros((*leading, spec.observation_dim), dtype=observation_dtype, device=device),
        "critic_context": torch.zeros((*leading, spec.critic_context_dim), dtype=torch.float32, device=device),
        "next_critic_context": torch.zeros((*leading, spec.critic_context_dim), dtype=torch.float32, device=device),
    }


def create_replay(spec: ReplaySpec, device: torch.device | None = None) -> ReplayState:
    """Allocate the flat ring of ``capacity`` transitions and the ``(n_step - 1, world)`` pending window."""
    storage = _allocate(spec, (spec.capacity,), device)
    pending = _allocate(spec, (spec.n_step - 1, spec.world_count), device)
    return ReplayState(spec=spec, storage=storage, pending=pending)


def _validate_insert(spec: ReplaySpec, transition: ReplayInsert) -> None:
    expected_shapes = {
        "observation": (spec.world_count, spec.observation_dim),
        "action": (spec.world_count, spec.action_dim),
        "objective_terms": (spec.world_count, spec.objective_term_count),
        "terminated": (spec.world_count,),
        "truncated": (spec.world_count,),
        "next_observation": (spec.world_count, spec.observation_dim),
        "critic_context": (spec.world_count, spec.critic_context_dim),
        "next_critic_context": (spec.world_count, spec.critic_context_dim),
    }
    for name, shape in expected_shapes.items():
        value = getattr(transition, name)
        if tuple(value.shape) != shape:
            raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {shape}")
    for name in ("observation", "action", "objective_terms", "next_observation", "critic_context", "next_critic_context"):
        if getattr(transition, name).dtype != torch.float32:
            raise TypeError(f"{name} must be float32, got {getattr(transition, name).dtype}")
    for name in ("terminated", "truncated"):
        if getattr(transition, name).dtype != torch.bool:
            raise TypeError(f"{name} must be bool, got {getattr(transition, name).dtype}")


def _write_pending(state: ReplayState, index: int, transition: ReplayInsert) -> None:
    for name in state.pending:
        state.pending[name][index] = getattr(transition, name)


def _aggregate_pending(state: ReplayState, transition: ReplayInsert) -> dict[str, torch.Tensor]:
    """Fold the oldest pending start into one n-step entry, masking across episode ends."""
    spec = state.spec
    pending_count = spec.n_step - 1
    pending = state.pending
    discounted_terms = transition.objective_terms
    terminated = transition.terminated
    truncated = transition.truncated
    next_observation = transition.next_observation
    next_critic_context = transition.next_critic_context
    for offset in reversed(range(pending_count)):
        index = (state.pending_write_index + offset) % pending_count
        prior_terminated = pending["terminated"][index]
        prior_truncated = pending["truncated"][index]
        done = prior_terminated | prior_truncated
        not_done = (~done).to(torch.float32)
        discounted_terms = pending["objective_terms"][index] + spec.discount * discounted_terms * not_done[:, None]
        terminated = torch.where(done, prior_terminated, terminated)
        truncated = torch.where(done, prior_truncated, truncated)
        next_observation = torch.where(done[:, None], pending["next_observation"][index].float(), next_observation)
        next_critic_context = torch.where(
            done[:, None], pending["next_critic_context"][index], next_critic_context
        )
    oldest = state.pending_write_index
    return {
        "observation": pending["observation"][oldest],
        "action": pending["action"][oldest],
        "objective_terms": discounted_terms,
        "terminated": terminated,
        "truncated": truncated,
        "next_observation": next_observation,
        "critic_context": pending["critic_context"][oldest],
        "next_critic_context": next_critic_context,
    }


def _append_batch(state: ReplayState, values: dict[str, torch.Tensor]) -> None:
    spec = state.spec
    device = state.storage["observation"].device
    indices = (state.write_index + torch.arange(spec.world_count, device=device)) % spec.capacity
    for name, tensor in state.storage.items():
        tensor[indices] = values[name].to(tensor.dtype)
    state.size = min(state.size + spec.world_count, spec.capacity)
    state.write_index = (state.write_index + spec.world_count) % spec.capacity


def insert_replay(state: ReplayState, transition: ReplayInsert) -> ReplayState:
    """Insert one vector transition and commit the oldest n-step start when the window is full."""
    spec = state.spec
    _validate_insert(spec, transition)
    pending_count = spec.n_step - 1
    if pending_count == 0:
        _append_batch(state, {name: getattr(transition, name) for name in state.storage})
        return state
    if state.pending_size < pending_count:
        _write_pending(state, state.pending_write_index, transition)
        state.pending_size += 1
        state.pending_write_index = (state.pending_write_index + 1) % pending_count
        return state
    _append_batch(state, _aggregate_pending(state, transition))
    _write_pending(state, state.pending_write_index, transition)
    state.pending_write_index = (state.pending_write_index + 1) % pending_count
    return state


def gather_replay(state: ReplayState, indices: torch.Tensor) -> ReplayBatch:
    """Gather explicit physical ring indices, converting observations to float32."""
    if indices.dim() != 1:
        raise ValueError(f"replay indices must be rank one, got {tuple(indices.shape)}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"replay indices must be int32 or int64, got {indices.dtype}")
    storage = state.storage
    return ReplayBatch(
        observation=storage["observation"][indices].float(),
        action=storage["action"][indices],
        discounted_objective_terms=storage["objective_terms"][indices],
        terminated=storage["terminated"][indices],
        truncated=storage["truncated"][indices],
        next_observation=storage["next_observation"][indices].float(),
        critic_context=storage["critic_context"][indices],
        next_critic_context=storage["next_critic_context"][indices],
    )


def sample_replay(state: ReplayState, generator: torch.Generator | None = None) -> ReplayBatch:
    """Sample uniformly with replacement from committed entries."""
    if state.size == 0:
        raise ValueError("cannot sample from an empty replay")
    device = state.storage["observation"].device
    indices = torch.randint(
        0,
        state.size,
        (state.spec.batch_size,),
        generator=generator,
        device=device,
        dtype=torch.int64,
    )
    return gather_replay(state, indices)


def can_sample(state: ReplayState) -> bool:
    """Return whether the committed ring has reached its configured warm-up."""
    return state.size >= state.spec.minimum_size


def relabel_rewards(batch: ReplayBatch, objective_weights: torch.Tensor, frame_dt: float) -> torch.Tensor:
    """Apply current curriculum weights to stored discounted raw objective terms."""
    expected = (batch.discounted_objective_terms.shape[-1],)
    if tuple(objective_weights.shape) != expected:
        raise ValueError(f"objective_weights has shape {tuple(objective_weights.shape)}; expected {expected}")
    return frame_dt * torch.einsum("bt,t->b", batch.discounted_objective_terms, objective_weights)


def flush_pending(state: ReplayState) -> ReplayState:
    """Drop in-flight starts without changing committed FIFO entries or payload arrays."""
    state.pending_size = 0
    state.pending_write_index = 0
    return state


def clear_replay(state: ReplayState) -> ReplayState:
    """Logically clear committed and pending entries without zeroing payload arrays."""
    flush_pending(state)
    state.size = 0
    state.write_index = 0
    return state
