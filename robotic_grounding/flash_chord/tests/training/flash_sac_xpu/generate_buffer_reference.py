# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate JAX reference values for torch FlashSAC replay, exploration, and reward normalization.

Run with the JAX reference environment:
    PYTHONPATH=src /tmp/jax-ref/bin/python tests/training/flash_sac_xpu/generate_buffer_reference.py
Writes /tmp/flash_sac_buffer_ref.npz (override with FLASH_SAC_BUFFER_REFERENCE).
"""

from __future__ import annotations

import os

import jax.numpy as jnp
import numpy as np

from flash_chord.training.flash_sac.exploration import (
    apply_repeated_noise,
    create_exploration,
    repeat_length_from_uniform,
    truncated_zeta_cdf,
)
from flash_chord.training.flash_sac.replay import (
    ReplayInsert,
    ReplaySpec,
    create_replay,
    gather_replay,
    insert_replay,
    relabel_rewards,
)
from flash_chord.training.flash_sac.reward_normalization import (
    create_reward_normalizer,
    normalize_rewards,
    reward_scale_denominator,
    update_reward_normalizer,
)

OUTPUT = os.environ.get("FLASH_SAC_BUFFER_REFERENCE", "/tmp/flash_sac_buffer_ref.npz")

WORLD = 2
OBSERVATION_DIM = 3
ACTION_DIM = 2
OBJECTIVE_TERMS = 3
CONTEXT_DIM = 2
CAPACITY = 16
STEPS = 20
EXPLORATION_WORLD = 4
EXPLORATION_STEPS = 12
REWARD_WORLD = 4
REWARD_STEPS = 30


def replay_case(arrays: dict[str, np.ndarray], prefix: str, n_step: int, rng: np.random.Generator) -> None:
    spec = ReplaySpec(
        capacity=CAPACITY,
        minimum_size=4,
        batch_size=4,
        n_step=n_step,
        discount=0.99,
        world_count=WORLD,
        observation_dim=OBSERVATION_DIM,
        action_dim=ACTION_DIM,
        objective_term_count=OBJECTIVE_TERMS,
        critic_context_dim=CONTEXT_DIM,
    )
    observation = rng.normal(size=(STEPS, WORLD, OBSERVATION_DIM)).astype(np.float32)
    action = rng.uniform(-1.0, 1.0, size=(STEPS, WORLD, ACTION_DIM)).astype(np.float32)
    objective = rng.normal(size=(STEPS, WORLD, OBJECTIVE_TERMS)).astype(np.float32)
    terminated = rng.random((STEPS, WORLD)) < 0.15
    truncated = (rng.random((STEPS, WORLD)) < 0.10) & ~terminated
    next_observation = rng.normal(size=(STEPS, WORLD, OBSERVATION_DIM)).astype(np.float32)
    critic_context = rng.normal(size=(STEPS, WORLD, CONTEXT_DIM)).astype(np.float32)
    next_critic_context = rng.normal(size=(STEPS, WORLD, CONTEXT_DIM)).astype(np.float32)

    for name, value in (
        ("observation", observation),
        ("action", action),
        ("objective", objective),
        ("terminated", terminated),
        ("truncated", truncated),
        ("next_observation", next_observation),
        ("critic_context", critic_context),
        ("next_critic_context", next_critic_context),
    ):
        arrays[f"{prefix}__input__{name}"] = value

    state = create_replay(spec, None)
    for step in range(STEPS):
        state = insert_replay(
            state,
            ReplayInsert(
                observation=jnp.asarray(observation[step]),
                action=jnp.asarray(action[step]),
                objective_terms=jnp.asarray(objective[step]),
                terminated=jnp.asarray(terminated[step]),
                truncated=jnp.asarray(truncated[step]),
                next_observation=jnp.asarray(next_observation[step]),
                critic_context=jnp.asarray(critic_context[step]),
                next_critic_context=jnp.asarray(next_critic_context[step]),
            ),
        )

    arrays[f"{prefix}__size"] = np.asarray(state.size)
    arrays[f"{prefix}__write_index"] = np.asarray(state.write_index)
    storage = state.storage
    for name in (
        "observation",
        "action",
        "discounted_objective_terms",
        "terminated",
        "truncated",
        "next_observation",
        "critic_context",
        "next_critic_context",
    ):
        arrays[f"{prefix}__storage__{name}"] = np.asarray(getattr(storage, name))

    indices = np.array([0, 5, 9, 15, 3, 12, 7, 1], dtype=np.int32)
    batch = gather_replay(state, jnp.asarray(indices))
    for name in (
        "observation",
        "action",
        "discounted_objective_terms",
        "terminated",
        "truncated",
        "next_observation",
        "critic_context",
        "next_critic_context",
    ):
        arrays[f"{prefix}__gather__{name}"] = np.asarray(getattr(batch, name))

    weights = np.array([1.0, -0.5, 0.25], dtype=np.float32)
    arrays[f"{prefix}__relabel__weights"] = weights
    arrays[f"{prefix}__relabel__out"] = np.asarray(
        relabel_rewards(batch, jnp.asarray(weights), jnp.float32(0.02))
    )


def exploration_case(arrays: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    cdf = truncated_zeta_cdf(1.5, 8)
    uniform = rng.random(EXPLORATION_STEPS).astype(np.float32)
    lengths = np.array([int(repeat_length_from_uniform(cdf, jnp.float32(u))) for u in uniform], dtype=np.int32)
    mean = rng.normal(size=(EXPLORATION_STEPS, EXPLORATION_WORLD, ACTION_DIM)).astype(np.float32)
    standard_deviation = rng.uniform(0.1, 1.0, size=mean.shape).astype(np.float32)
    candidate = rng.normal(size=mean.shape).astype(np.float32)

    arrays["explore__cdf"] = np.asarray(cdf)
    arrays["explore__uniform"] = uniform
    arrays["explore__lengths"] = lengths
    arrays["explore__mean"] = mean
    arrays["explore__standard_deviation"] = standard_deviation
    arrays["explore__candidate"] = candidate

    state = create_exploration(EXPLORATION_WORLD, ACTION_DIM, None)
    actions = []
    for step in range(EXPLORATION_STEPS):
        action, state = apply_repeated_noise(
            jnp.asarray(mean[step]),
            jnp.asarray(standard_deviation[step]),
            state,
            jnp.asarray(candidate[step]),
            jnp.asarray(lengths[step], dtype=jnp.int32),
            noise_scale=0.5,
            action_transform="tanh",
            action_scale=2.0,
        )
        actions.append(np.asarray(action))
    arrays["explore__actions"] = np.stack(actions)
    arrays["explore__final_noise"] = np.asarray(state.noise)
    arrays["explore__final_repeat_count"] = np.asarray(state.repeat_count)
    arrays["explore__final_repeat_length"] = np.asarray(state.repeat_length)


def reward_case(arrays: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    rewards = rng.normal(loc=0.2, scale=1.5, size=(REWARD_STEPS, REWARD_WORLD)).astype(np.float32)
    terminated = rng.random((REWARD_STEPS, REWARD_WORLD)) < 0.1
    truncated = (rng.random((REWARD_STEPS, REWARD_WORLD)) < 0.05) & ~terminated
    arrays["reward__input__rewards"] = rewards
    arrays["reward__input__terminated"] = terminated
    arrays["reward__input__truncated"] = truncated

    state = create_reward_normalizer(REWARD_WORLD, None)
    denominators = []
    for step in range(REWARD_STEPS):
        state = update_reward_normalizer(
            state,
            jnp.asarray(rewards[step]),
            jnp.asarray(terminated[step]),
            jnp.asarray(truncated[step]),
            discount=0.99,
        )
        denominators.append(np.asarray(reward_scale_denominator(state, bound=5.0)))
    arrays["reward__denominators"] = np.stack(denominators)
    arrays["reward__normalized_last"] = np.asarray(
        normalize_rewards(state, jnp.asarray(rewards[-1]), bound=5.0)
    )
    arrays["reward__final_discounted_return"] = np.asarray(state.discounted_return)
    arrays["reward__final_maximum_absolute_return"] = np.asarray(state.maximum_absolute_return)
    arrays["reward__final_mean"] = np.asarray(state.moments.mean)
    arrays["reward__final_variance"] = np.asarray(state.moments.variance)
    arrays["reward__final_count"] = np.asarray(state.moments.count)


def main() -> None:
    rng = np.random.default_rng(11)
    arrays: dict[str, np.ndarray] = {}
    replay_case(arrays, "replay3", n_step=3, rng=rng)
    replay_case(arrays, "replay1", n_step=1, rng=rng)
    exploration_case(arrays, rng)
    reward_case(arrays, rng)
    np.savez(OUTPUT, **arrays)
    print(f"wrote {len(arrays)} arrays to {OUTPUT}")


if __name__ == "__main__":
    main()
