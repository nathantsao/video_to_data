# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write JAX FlashSAC network reference tensors consumed by the torch parity test.

Run inside a JAX (CPU) environment that can import ``flash_chord`` from ``src``::

    PYTHONPATH=src /tmp/jax-ref/bin/python tests/training/flash_sac_xpu/generate_network_reference.py OUT.npz

The output is an ``.npz`` archive. Keys are ``<case>__<category>__<name>``. Parameter and
statistics names use Flax paths joined with ``.`` so they equal the torch ``state_dict`` keys.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict

from flash_chord.training.flash_sac.config import NetworkConfig
from flash_chord.training.flash_sac.network import (
    Actor,
    ActorDistribution,
    Critic,
    policy_sample_from_noise,
    project_unit_parameters,
)

BATCH = 64
OBSERVATION_DIM = 24
ACTION_DIM = 8
VALUE_MIN = -5.0
VALUE_MAX = 5.0

CASES = [
    ("actor_upstream_f32", "actor", {"actor_head_mode": "upstream"}, "float32"),
    ("actor_residual_gain_f32", "actor", {"actor_head_mode": "residual", "residual_mean_head": "unit_gain"}, "float32"),
    ("actor_residual_zero_dense_f32", "actor", {"actor_head_mode": "residual", "residual_mean_head": "zero_dense"}, "float32"),
    ("actor_upstream_f16", "actor", {"actor_head_mode": "upstream"}, "float16"),
    ("critic_f32", "critic", {}, "float32"),
    ("critic_f16", "critic", {}, "float16"),
]


def _perturb(tree, key, scale):
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    keys = jax.random.split(key, len(leaves))
    leaves = [leaf + scale * jax.random.normal(k, leaf.shape, leaf.dtype) for leaf, k in zip(leaves, keys)]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def _random_statistics(statistics, key):
    flat = flatten_dict(statistics)
    result = {}
    for index, (path, value) in enumerate(sorted(flat.items())):
        leaf_key = jax.random.fold_in(key, index)
        if path[-1] == "running_variance":
            result[path] = jax.random.uniform(leaf_key, value.shape, minval=0.5, maxval=2.0)
        else:
            result[path] = 0.1 * jax.random.normal(leaf_key, value.shape)
    return unflatten_dict(result)


def _store_tree(arrays, prefix, tree):
    for path, value in flatten_dict(tree, sep=".").items():
        arrays[f"{prefix}__{path}"] = np.asarray(value)


def _run_case(arrays, name, kind, overrides, dtype_name, seed):
    config = NetworkConfig(**overrides)
    dtype = getattr(jnp, dtype_name)
    keys = jax.random.split(jax.random.PRNGKey(seed), 8)
    observation = jax.random.normal(keys[0], (BATCH, OBSERVATION_DIM))
    action = jnp.tanh(jax.random.normal(keys[1], (BATCH, ACTION_DIM)))
    noise = jax.random.normal(keys[2], (BATCH, ACTION_DIM))

    arrays[f"{name}__config"] = np.array(json.dumps(dataclasses.asdict(config)))
    arrays[f"{name}__dtype"] = np.array(dtype_name)
    arrays[f"{name}__in__observation"] = np.asarray(observation)
    arrays[f"{name}__in__action"] = np.asarray(action)
    arrays[f"{name}__in__noise"] = np.asarray(noise)

    if kind == "actor":
        model = Actor(ACTION_DIM, config, dtype)
        args = (observation,)
    else:
        model = Critic(VALUE_MIN, VALUE_MAX, config, dtype)
        args = (observation, action)

    variables = model.init(keys[3], *args, training=False)
    params = _perturb(variables["params"], keys[4], 0.05)
    statistics = _random_statistics(variables["batch_stats"], keys[5])
    variables = {"params": params, "batch_stats": statistics}
    _store_tree(arrays, f"{name}__param", params)
    _store_tree(arrays, f"{name}__stat", statistics)

    evaluation = model.apply(variables, *args, training=False)
    trained, updates = model.apply(variables, *args, training=True, mutable=["batch_stats"])
    _store_tree(arrays, f"{name}__stat_after_train", updates["batch_stats"])

    if kind == "actor":
        for tag, output in (("eval", evaluation), ("train", trained)):
            arrays[f"{name}__out_{tag}__mean"] = np.asarray(output.mean)
            arrays[f"{name}__out_{tag}__log_std"] = np.asarray(output.log_std)
            arrays[f"{name}__out_{tag}__std"] = np.asarray(output.std)
        distribution = ActorDistribution(
            mean=evaluation.mean, log_std=evaluation.log_std, std=evaluation.std
        )
        for transform, scale in (("tanh", 1.0), ("identity", 2.5)):
            sample = policy_sample_from_noise(
                distribution, noise, action_transform=transform, action_scale=scale
            )
            arrays[f"{name}__sample_{transform}__action"] = np.asarray(sample.action)
            arrays[f"{name}__sample_{transform}__raw_action"] = np.asarray(sample.raw_action)
            arrays[f"{name}__sample_{transform}__log_probability"] = np.asarray(sample.log_probability)
    else:
        for tag, output in (("eval", evaluation), ("train", trained)):
            arrays[f"{name}__out_{tag}__q"] = np.asarray(output.q)
            arrays[f"{name}__out_{tag}__logits"] = np.asarray(output.logits)
            arrays[f"{name}__out_{tag}__log_probability"] = np.asarray(output.log_probability)

    projected = project_unit_parameters(params)
    _store_tree(arrays, f"{name}__projected", projected)


def main(output_path: str) -> None:
    arrays: dict[str, np.ndarray] = {}
    for seed, (name, kind, overrides, dtype_name) in enumerate(CASES):
        _run_case(arrays, name, kind, overrides, dtype_name, seed)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"wrote {len(arrays)} arrays to {path}")


if __name__ == "__main__":
    main(sys.argv[1])
