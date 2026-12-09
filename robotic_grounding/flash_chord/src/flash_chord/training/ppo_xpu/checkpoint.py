# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Complete PPO learner-state checkpoints for the torch path on Intel CPU and XPU.

Port of ``flash_chord.training.checkpoint`` (JAX). Deviations:

- The JAX checkpoint is a safetensors file with a flattened pytree manifest. This is a
  ``torch.save`` file loaded with ``weights_only=True``, using the ``flash_sac_xpu`` envelope.
- Leaves are addressed by explicit paths on ``LearnerState`` instead of ``jax.tree`` key paths.
- The CPU ``torch.Generator`` is saved through ``get_state()`` and restored with ``set_state()``.
- Callables (``apply_fn``, ``tx``) are not serialized; they come from the template.
- Metadata values are stored as strings, matching the JAX checkpoint.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from flash_chord.training.ppo_xpu.algorithm import OptimizerState
from flash_chord.training.ppo_xpu.learner import LearnerState
from flash_chord.training.ppo_xpu.normalization import create_normalization_state

CHECKPOINT_FORMAT = "ppo_xpu_learner"
CHECKPOINT_VERSION = 1
_RETAINED_LEAF_PATHS = frozenset({".observation"})


def _cpu(tensor: Tensor) -> Tensor:
    return tensor.detach().cpu().clone()


def _named_leaves(learner: LearnerState) -> dict[str, Tensor]:
    """Return every dynamic learner tensor keyed by a stable path."""
    state = learner.train_state
    leaves: dict[str, Tensor] = {}
    leaves.update({f".train_state.params.{name}": value for name, value in state.params.items()})
    leaves[".train_state.opt_state.count"] = state.opt_state.count
    leaves.update({f".train_state.opt_state.mu.{name}": value for name, value in state.opt_state.mu.items()})
    leaves.update({f".train_state.opt_state.nu.{name}": value for name, value in state.opt_state.nu.items()})
    leaves[".train_state.step"] = state.step
    leaves[".normalization.running_mean"] = learner.normalization.running_mean
    leaves[".normalization.running_variance"] = learner.normalization.running_variance
    leaves[".normalization.count"] = learner.normalization.count
    leaves[".observation"] = learner.observation
    leaves[".key"] = learner.key.get_state()
    leaves[".learning_rate"] = learner.learning_rate
    leaves[".iteration"] = learner.iteration
    return leaves


def save_checkpoint(
    path: str | Path,
    learner: LearnerState,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Atomically save every dynamic learner-state tensor with ``torch.save``."""
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "metadata": {key: str(value) for key, value in (metadata or {}).items()},
        "leaves": {name: _cpu(value) for name, value in _named_leaves(learner).items()},
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_payload(path: str | Path) -> dict[str, Any]:
    """Load and validate the format envelope before any learner state is touched."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {payload.get('format')!r}; expected {CHECKPOINT_FORMAT!r}")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version {payload.get('version')!r}; expected {CHECKPOINT_VERSION}")
    return payload


def read_checkpoint_metadata(path: str | Path) -> dict[str, str]:
    """Read validated user metadata without constructing a learner template."""
    return dict(_read_payload(path)["metadata"])


def _restore_checkpoint(
    path: str | Path,
    template: LearnerState,
    template_leaf_paths: frozenset[str] = frozenset(),
) -> tuple[LearnerState, dict[str, str]]:
    """Restore a checkpoint, optionally retaining explicitly named leaves from the template."""
    payload = _read_payload(path)
    stored: dict[str, Tensor] = payload["leaves"]
    template_leaves = _named_leaves(template)
    if len(stored) != len(template_leaves):
        raise ValueError(f"checkpoint has {len(stored)} leaves; template has {len(template_leaves)}")

    restored: dict[str, Tensor] = {}
    for name, template_leaf in template_leaves.items():
        if name not in stored:
            raise ValueError(f"checkpoint leaf {name} is missing")
        value = stored[name]
        if name in template_leaf_paths:
            if value.dtype != template_leaf.dtype:
                raise ValueError(
                    f"checkpoint leaf {name} has dtype {value.dtype}; expected {template_leaf.dtype}"
                )
            restored[name] = template_leaf
            continue
        if value.shape != template_leaf.shape or value.dtype != template_leaf.dtype:
            raise ValueError(
                f"checkpoint leaf {name} has {tuple(value.shape)}/{value.dtype}; "
                f"expected {tuple(template_leaf.shape)}/{template_leaf.dtype}"
            )
        restored[name] = value.to(device=template_leaf.device)

    device = template.observation.device
    state = template.train_state
    params = {name: restored[f".train_state.params.{name}"] for name in state.params}
    opt_state = OptimizerState(
        count=restored[".train_state.opt_state.count"],
        mu={name: restored[f".train_state.opt_state.mu.{name}"] for name in state.opt_state.mu},
        nu={name: restored[f".train_state.opt_state.nu.{name}"] for name in state.opt_state.nu},
    )
    train_state = state.replace(params=params, opt_state=opt_state, step=restored[".train_state.step"])

    normalization = create_normalization_state(int(template.normalization.running_mean.shape[0])).to(device)
    normalization.load_state_dict(
        {
            "running_mean": restored[".normalization.running_mean"],
            "running_variance": restored[".normalization.running_variance"],
            "count": restored[".normalization.count"],
        }
    )

    key = torch.Generator()
    key.set_state(restored[".key"].cpu())

    learner = LearnerState(
        train_state=train_state,
        normalization=normalization,
        observation=restored[".observation"],
        key=key,
        learning_rate=restored[".learning_rate"],
        iteration=restored[".iteration"],
    )
    return learner, dict(payload["metadata"])


def load_checkpoint(path: str | Path, template: LearnerState) -> tuple[LearnerState, dict[str, str]]:
    """Restore every dynamic leaf into a compatible freshly initialized template."""
    return _restore_checkpoint(path, template)


def load_checkpoint_for_inference(path: str | Path, template: LearnerState) -> tuple[LearnerState, dict[str, str]]:
    """Restore learner state while retaining the evaluation environment's current observation.

    The observation leaf has shape ``(world_count, observation_dim)`` and is rollout state rather
    than policy state. Keeping the fresh template value permits evaluation with a different number
    of worlds while all policy, optimizer, normalization, RNG, and scalar leaves remain strict.
    """
    return _restore_checkpoint(path, template, template_leaf_paths=_RETAINED_LEAF_PATHS)
