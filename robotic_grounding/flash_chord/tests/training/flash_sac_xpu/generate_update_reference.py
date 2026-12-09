# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate JAX reference values for the torch FlashSAC update objectives.

Run with the JAX reference environment:
    PYTHONPATH=src /tmp/jax-ref/bin/python tests/training/flash_sac_xpu/generate_update_reference.py
Writes /tmp/flash_sac_update_ref.npz.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from flash_chord.training.flash_sac.config import ExplorationConfig, OptimizationConfig
from flash_chord.training.flash_sac.update import (
    actor_loss,
    categorical_cross_entropy,
    categorical_td_target,
    create_loss_scale,
    ema_parameters,
    learning_rate,
    select_min_q_log_probability,
    temperature_loss,
    update_loss_scale,
)

BATCH = 64
ATOMS = 101
ACTION_DIM = 8
VALUE_MIN = -5.0
VALUE_MAX = 5.0
TOTAL_UPDATES = 1000
OUTPUT = os.environ.get("FLASH_SAC_UPDATE_REFERENCE", "/tmp/flash_sac_update_ref.npz")


def main() -> None:
    keys = jax.random.split(jax.random.PRNGKey(7), 16)
    arrays: dict[str, np.ndarray] = {}

    # Critic selection: the lower expected-Q critic supplies the whole distribution.
    q = jax.random.normal(keys[0], (2, BATCH), dtype=jnp.float32)
    select_logp = jax.nn.log_softmax(jax.random.normal(keys[1], (2, BATCH, ATOMS), dtype=jnp.float32), axis=-1)
    arrays["select__q"] = np.asarray(q)
    arrays["select__log_probability"] = np.asarray(select_logp)
    arrays["select__out"] = np.asarray(select_min_q_log_probability(q, select_logp))

    # Categorical Bellman projection with terminal masking and temperature-adjusted support.
    target_logp = jax.nn.log_softmax(jax.random.normal(keys[2], (BATCH, ATOMS), dtype=jnp.float32), axis=-1)
    reward = 0.5 * jax.random.normal(keys[3], (BATCH,), dtype=jnp.float32)
    terminated = (jax.random.uniform(keys[4], (BATCH,)) < 0.2).astype(jnp.int32)
    temperature_logp = 0.3 * jax.random.normal(keys[5], (BATCH,), dtype=jnp.float32) - 4.0
    bootstrap_discount = 0.99**3
    td_target = categorical_td_target(
        target_logp,
        reward,
        terminated,
        temperature_logp,
        bootstrap_discount=bootstrap_discount,
        value_min=VALUE_MIN,
        value_max=VALUE_MAX,
    )
    arrays["td__target_log_probability"] = np.asarray(target_logp)
    arrays["td__reward"] = np.asarray(reward)
    arrays["td__terminated"] = np.asarray(terminated)
    arrays["td__temperature_log_probability"] = np.asarray(temperature_logp)
    arrays["td__bootstrap_discount"] = np.asarray(bootstrap_discount, dtype=np.float64)
    arrays["td__out"] = np.asarray(td_target)

    # Cross-entropy of both critics against the projected target distribution.
    predicted_logp = jax.nn.log_softmax(jax.random.normal(keys[6], (2, BATCH, ATOMS), dtype=jnp.float32), axis=-1)
    arrays["ce__predicted_log_probability"] = np.asarray(predicted_logp)
    arrays["ce__out"] = np.asarray(categorical_cross_entropy(td_target, predicted_logp))

    # Actor objective, with and without the behavior-cloning regularizer.
    actor_logp = 0.5 * jax.random.normal(keys[7], (BATCH,), dtype=jnp.float32) - 1.0
    minimum_q = 3.0 * jax.random.normal(keys[8], (BATCH,), dtype=jnp.float32)
    action = jnp.tanh(jax.random.normal(keys[9], (BATCH, ACTION_DIM), dtype=jnp.float32))
    replay_action = jnp.tanh(jax.random.normal(keys[10], (BATCH, ACTION_DIM), dtype=jnp.float32))
    temperature = jnp.asarray(0.01, dtype=jnp.float32)
    arrays["actor__log_probability"] = np.asarray(actor_logp)
    arrays["actor__minimum_q"] = np.asarray(minimum_q)
    arrays["actor__action"] = np.asarray(action)
    arrays["actor__replay_action"] = np.asarray(replay_action)
    arrays["actor__temperature"] = np.asarray(temperature)
    for coefficient, label in ((0.0, "bc0"), (0.5, "bc5")):
        loss = actor_loss(
            actor_logp,
            minimum_q,
            action,
            replay_action,
            temperature,
            behavior_cloning_coefficient=coefficient,
        )
        arrays[f"actor__{label}__loss"] = np.asarray(loss.loss)
        arrays[f"actor__{label}__entropy"] = np.asarray(loss.entropy)
        arrays[f"actor__{label}__mean_action"] = np.asarray(loss.mean_action)
        arrays[f"actor__{label}__behavior_cloning_loss"] = np.asarray(loss.behavior_cloning_loss)

    # Direct temperature objective.
    target_entropy = ExplorationConfig().target_entropy(ACTION_DIM)
    log_temperature = jnp.log(jnp.asarray([0.01], dtype=jnp.float32))
    entropy = jnp.asarray(2.5, dtype=jnp.float32)
    temp = temperature_loss(log_temperature, entropy, target_entropy)
    arrays["temp__log_temperature"] = np.asarray(log_temperature)
    arrays["temp__entropy"] = np.asarray(entropy)
    arrays["temp__target_entropy"] = np.asarray(target_entropy, dtype=np.float64)
    arrays["temp__loss"] = np.asarray(temp.loss)
    arrays["temp__value"] = np.asarray(temp.value)

    # Learning-rate schedules for default and warmup-bearing configurations.
    steps = np.array([0, 1, 50, 99, 100, 101, 500, 799, 800, 999, 1000], dtype=np.int32)
    arrays["lr__steps"] = steps
    default_config = OptimizationConfig()
    custom_config = OptimizationConfig(
        learning_rate_initial=1.0e-4,
        learning_rate_peak=3.0e-4,
        learning_rate_end=1.0e-4,
        warmup_fraction=0.1,
        decay_fraction=0.8,
    )
    for label, config in (("default", default_config), ("custom", custom_config)):
        warmup_steps, decay_steps = config.schedule_steps(TOTAL_UPDATES)
        arrays[f"lr__{label}__warmup_steps"] = np.asarray(warmup_steps, dtype=np.int64)
        arrays[f"lr__{label}__decay_steps"] = np.asarray(decay_steps, dtype=np.int64)
        arrays[f"lr__{label}__initial"] = np.asarray(config.learning_rate_initial, dtype=np.float64)
        arrays[f"lr__{label}__peak"] = np.asarray(config.learning_rate_peak, dtype=np.float64)
        arrays[f"lr__{label}__end"] = np.asarray(config.learning_rate_end, dtype=np.float64)
        arrays[f"lr__{label}__out"] = np.asarray(learning_rate(jnp.asarray(steps), config, TOTAL_UPDATES))

    # Target EMA over a small nested parameter tree.
    target = {
        "a": jax.random.normal(keys[11], (3, 4), dtype=jnp.float32),
        "b": jax.random.normal(keys[12], (5,), dtype=jnp.float32),
    }
    source = {
        "a": jax.random.normal(keys[13], (3, 4), dtype=jnp.float32),
        "b": jax.random.normal(keys[14], (5,), dtype=jnp.float32),
    }
    tau = 0.01
    ema = ema_parameters(target, source, tau)
    for name in ("a", "b"):
        arrays[f"ema__target__{name}"] = np.asarray(target[name])
        arrays[f"ema__source__{name}"] = np.asarray(source[name])
        arrays[f"ema__out__{name}"] = np.asarray(ema[name])
    arrays["ema__tau"] = np.asarray(tau, dtype=np.float64)

    # Dynamic loss-scale trajectory across growth and backoff events.
    scale_config = OptimizationConfig(loss_scale_initial=1024.0, loss_scale_growth_interval=3)
    finite_flags = [True, True, True, False, True, True, True, True, False, True]
    state = create_loss_scale(scale_config, enabled=True)
    scales, finite_steps = [], []
    for flag in finite_flags:
        state = update_loss_scale(state, jnp.asarray(flag), scale_config, enabled=True)
        scales.append(float(state.scale))
        finite_steps.append(int(state.finite_steps))
    arrays["scale__finite"] = np.asarray(finite_flags, dtype=np.bool_)
    arrays["scale__scale"] = np.asarray(scales, dtype=np.float32)
    arrays["scale__finite_steps"] = np.asarray(finite_steps, dtype=np.int32)

    np.savez(OUTPUT, **arrays)
    print(f"wrote {len(arrays)} arrays to {OUTPUT}")


if __name__ == "__main__":
    main()
