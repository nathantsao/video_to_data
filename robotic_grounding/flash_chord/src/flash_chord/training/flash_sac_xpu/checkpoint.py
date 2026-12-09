# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch checkpoint for the FlashSAC learner.

Port of the JAX learner checkpoint. Tensors are stored on the CPU with ``torch.save`` and
restored with ``weights_only=True``, so the file holds only dicts, lists, numbers, strings,
and tensors. Logging sums, the current observation, and the critic context are not saved,
matching the JAX checkpoint. The replay buffer's pending n-step tail is flushed on restore.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flash_chord.training.flash_sac_xpu.exploration import ExplorationState
from flash_chord.training.flash_sac_xpu.learner import AdamState, FlashSACLearner
from flash_chord.training.flash_sac_xpu.replay import ReplayState, flush_pending
from flash_chord.training.flash_sac_xpu.reward_normalization import (
    RewardNormalizerState,
    RunningMomentsState,
)
from flash_chord.training.flash_sac_xpu.update import LossScaleState

CHECKPOINT_FORMAT = "flash_sac_xpu_learner"
CHECKPOINT_VERSION = 1


def _cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().clone()


def _adam_payload(state: AdamState) -> dict[str, Any]:
    return {
        "count": int(state.count),
        "first_moment": [_cpu(moment) for moment in state.first_moment],
        "second_moment": [_cpu(moment) for moment in state.second_moment],
    }


def _restore_adam(state: AdamState, payload: dict[str, Any], device: torch.device) -> None:
    if len(payload["first_moment"]) != len(state.first_moment) or len(payload["second_moment"]) != len(
        state.second_moment
    ):
        raise ValueError("checkpoint Adam moment count does not match the learner")
    state.count = int(payload["count"])
    for target, source in zip(state.first_moment, payload["first_moment"], strict=True):
        target.copy_(source.to(device=device, dtype=target.dtype))
    for target, source in zip(state.second_moment, payload["second_moment"], strict=True):
        target.copy_(source.to(device=device, dtype=target.dtype))


def save_learner_checkpoint(path: str | Path, learner: FlashSACLearner, *, metadata: dict[str, Any] | None = None) -> None:
    """Write the complete resumable learner state to ``path``."""
    replay = learner.replay
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "metadata": dict(metadata or {}),
        "replay_spec": asdict(learner.replay_spec),
        "actor": {name: _cpu(value) for name, value in learner.actor.state_dict().items()},
        "critic": {name: _cpu(value) for name, value in learner.critic.state_dict().items()},
        "target_critic": {name: _cpu(value) for name, value in learner.target_critic.state_dict().items()},
        "log_temperature": _cpu(learner.log_temperature),
        "adam": {
            "actor": _adam_payload(learner.actor_adam),
            "critic": _adam_payload(learner.critic_adam),
            "temperature": _adam_payload(learner.temperature_adam),
        },
        "schedule_steps": {
            "actor": learner.actor_schedule_step,
            "critic": learner.critic_schedule_step,
            "temperature": learner.temperature_schedule_step,
        },
        "loss_scale": {"scale": float(learner.loss_scale.scale), "finite_steps": int(learner.loss_scale.finite_steps)},
        "reward_normalizer": {
            "discounted_return": _cpu(learner.reward_normalizer.discounted_return),
            "maximum_absolute_return": _cpu(learner.reward_normalizer.maximum_absolute_return),
            "moments": {
                "mean": _cpu(learner.reward_normalizer.moments.mean),
                "variance": _cpu(learner.reward_normalizer.moments.variance),
                "count": _cpu(learner.reward_normalizer.moments.count),
            },
        },
        "exploration": {
            "noise": _cpu(learner.exploration.noise),
            "repeat_count": int(learner.exploration.repeat_count),
            "repeat_length": int(learner.exploration.repeat_length),
        },
        "replay": {
            "storage": {name: _cpu(value) for name, value in replay.storage.items()},
            "pending": {name: _cpu(value) for name, value in replay.pending.items()},
            "size": int(replay.size),
            "write_index": int(replay.write_index),
            "pending_size": int(replay.pending_size),
            "pending_write_index": int(replay.pending_write_index),
        },
        "counters": {
            "update_credit": float(learner.update_credit),
            "environment_steps": int(learner.environment_steps),
            "global_update_step": int(learner.global_update_step),
        },
        "generator_state": learner.generator.get_state().cpu(),
    }
    torch.save(payload, Path(path))


def read_learner_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Return the stored metadata after validating the format envelope, without restoring the learner."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"checkpoint format {payload.get('format')!r} is not {CHECKPOINT_FORMAT!r}")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint version {payload.get('version')!r} is not {CHECKPOINT_VERSION}")
    return dict(payload["metadata"])


def load_learner_checkpoint(path: str | Path, learner: FlashSACLearner) -> dict[str, Any]:
    """Restore ``learner`` in place from ``path`` and return the stored metadata."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"checkpoint format {payload.get('format')!r} is not {CHECKPOINT_FORMAT!r}")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint version {payload.get('version')!r} is not {CHECKPOINT_VERSION}")
    if payload["replay_spec"] != asdict(learner.replay_spec):
        raise ValueError(f"checkpoint replay spec {payload['replay_spec']} does not match the learner")

    device = learner.device
    learner.actor.load_state_dict({name: value.to(device) for name, value in payload["actor"].items()})
    learner.critic.load_state_dict({name: value.to(device) for name, value in payload["critic"].items()})
    learner.target_critic.load_state_dict(
        {name: value.to(device) for name, value in payload["target_critic"].items()}
    )
    with torch.no_grad():
        learner.log_temperature.copy_(payload["log_temperature"].to(device))
    _restore_adam(learner.actor_adam, payload["adam"]["actor"], device)
    _restore_adam(learner.critic_adam, payload["adam"]["critic"], device)
    _restore_adam(learner.temperature_adam, payload["adam"]["temperature"], device)

    learner.actor_schedule_step = int(payload["schedule_steps"]["actor"])
    learner.critic_schedule_step = int(payload["schedule_steps"]["critic"])
    learner.temperature_schedule_step = int(payload["schedule_steps"]["temperature"])
    learner.loss_scale = LossScaleState(
        scale=float(payload["loss_scale"]["scale"]),
        finite_steps=int(payload["loss_scale"]["finite_steps"]),
    )

    normalizer = payload["reward_normalizer"]
    learner.reward_normalizer = RewardNormalizerState(
        discounted_return=normalizer["discounted_return"].to(device),
        maximum_absolute_return=normalizer["maximum_absolute_return"].to(device),
        moments=RunningMomentsState(
            mean=normalizer["moments"]["mean"].to(device),
            variance=normalizer["moments"]["variance"].to(device),
            count=normalizer["moments"]["count"].to(device),
        ),
    )

    exploration = payload["exploration"]
    learner.exploration = ExplorationState(
        noise=exploration["noise"].to(device),
        repeat_count=int(exploration["repeat_count"]),
        repeat_length=int(exploration["repeat_length"]),
    )

    stored = payload["replay"]
    for name, value in learner.replay.storage.items():
        restored = stored["storage"][name]
        if restored.shape != value.shape or restored.dtype != value.dtype:
            raise ValueError(
                f"checkpoint replay storage {name!r} has {tuple(restored.shape)} {restored.dtype}; "
                f"expected {tuple(value.shape)} {value.dtype}"
            )
    learner.replay = flush_pending(
        ReplayState(
            spec=learner.replay_spec,
            storage={name: value.to(device) for name, value in stored["storage"].items()},
            pending={name: value.to(device) for name, value in stored["pending"].items()},
            size=int(stored["size"]),
            write_index=int(stored["write_index"]),
            pending_size=int(stored["pending_size"]),
            pending_write_index=int(stored["pending_write_index"]),
        )
    )

    counters = payload["counters"]
    learner.update_credit = np.float32(counters["update_credit"])
    learner.environment_steps = int(counters["environment_steps"])
    learner.global_update_step = int(counters["global_update_step"])
    learner.generator.set_state(payload["generator_state"])
    return payload["metadata"]
