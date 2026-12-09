# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PPO learner checkpoint round-trip, rejection, and inference tests on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_checkpoint.py`` for ``flash_chord.training.ppo_xpu.checkpoint``.
Deviations from the JAX tests:

- Each test runs on ``cpu`` and ``xpu``; ``xpu`` is skipped when torch XPU is unavailable.
- The checkpoint is a ``torch.save`` file named ``learner.pt``, not a safetensors file, so the
  JAX ``importorskip("safetensors")`` guards are removed.
- ``jax.tree.leaves`` is replaced by ``_state_leaves``, which lists the same learner tensors explicitly,
  including the CPU generator state.
- Tensors are converted with ``_numpy`` before comparison so XPU results can be checked.
"""

import stat
from dataclasses import fields, is_dataclass

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "xpu"])
def device(request):
    if request.param == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU device not available")
    torch.manual_seed(0)
    return torch.device(request.param)


def _numpy(value):
    return value.detach().cpu().numpy()


def _tensor_leaves(value):
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [value]
    if is_dataclass(value):
        return [leaf for field in fields(value) for leaf in _tensor_leaves(getattr(value, field.name))]
    return []


def _state_leaves(learner):
    state = learner.train_state
    normalization = learner.normalization
    return [
        *state.params.values(),
        state.opt_state.count,
        *state.opt_state.mu.values(),
        *state.opt_state.nu.values(),
        state.step,
        normalization.running_mean,
        normalization.running_variance,
        normalization.count,
        learner.observation,
        learner.key.get_state(),
        learner.learning_rate,
        learner.iteration,
    ]


class _VectorEnv:
    world_count = 2
    observation_dim = 3
    action_dim = 2

    def __init__(self, device):
        self.device = device
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return torch.zeros((self.world_count, self.observation_dim), device=self.device)

    def step(self, action):
        from flash_chord.training.torch_environment import TorchVectorStep

        self.step_count += 1
        observation = torch.full(
            (self.world_count, self.observation_dim),
            0.1 * self.step_count,
            device=self.device,
        )
        return TorchVectorStep(
            observation=observation,
            reward=1.0 - torch.square(action).mean(dim=-1),
            terminated=torch.zeros(self.world_count, dtype=torch.int32, device=self.device),
            truncated=torch.zeros(self.world_count, dtype=torch.int32, device=self.device),
            episode_return=torch.zeros(self.world_count, device=self.device),
            episode_length=torch.zeros(self.world_count, dtype=torch.int32, device=self.device),
            episode_reference_progress=torch.zeros(self.world_count, device=self.device),
        )


class _SingleWorldEnv(_VectorEnv):
    world_count = 1

    def reset(self):
        return torch.ones((self.world_count, self.observation_dim), device=self.device)


def _config(world_count=2, hidden_dim=8):
    from flash_chord.training.ppo_xpu.config import NetworkConfig, PPOConfig, TrainingConfig

    return TrainingConfig(
        world_count=world_count,
        rollout_steps=2,
        network=NetworkConfig(actor_hidden_dims=(hidden_dim,), critic_hidden_dims=(hidden_dim,)),
        ppo=PPOConfig(learning_epochs=1, mini_batches=2, schedule="fixed"),
    )


def test_checkpoint_round_trip_restores_all_leaves_and_can_resume(device, tmp_path):
    from flash_chord.training.ppo_xpu.checkpoint import load_checkpoint, read_checkpoint_metadata, save_checkpoint
    from flash_chord.training.ppo_xpu.learner import create_learner, train_iteration

    env = _VectorEnv(device)
    config = _config()
    learner = create_learner(env, config)
    learner, _ = train_iteration(env, learner, config)

    path = tmp_path / "learner.pt"
    metadata = {"voc_scale": 0.75, "source_run": "sizirwre"}
    save_checkpoint(path, learner, metadata=metadata)

    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert read_checkpoint_metadata(path) == {"voc_scale": "0.75", "source_run": "sizirwre"}

    template_env = _VectorEnv(device)
    template = create_learner(template_env, config)
    restored, restored_metadata = load_checkpoint(path, template)
    assert restored_metadata == {"voc_scale": "0.75", "source_run": "sizirwre"}
    for expected, actual in zip(_state_leaves(learner), _state_leaves(restored), strict=True):
        np.testing.assert_array_equal(_numpy(actual), _numpy(expected))

    restored, metrics = train_iteration(template_env, restored, config)
    assert int(restored.iteration) == 2
    assert all(np.isfinite(_numpy(value)).all() for value in _tensor_leaves(metrics))


def test_checkpoint_rejects_incompatible_template(device, tmp_path):
    from flash_chord.training.ppo_xpu.checkpoint import load_checkpoint, save_checkpoint
    from flash_chord.training.ppo_xpu.learner import create_learner

    path = tmp_path / "learner.pt"
    save_checkpoint(path, create_learner(_VectorEnv(device), _config(hidden_dim=8)))

    incompatible = create_learner(_VectorEnv(device), _config(hidden_dim=4))
    with pytest.raises(ValueError, match="checkpoint leaf"):
        load_checkpoint(path, incompatible)


def test_inference_restore_keeps_template_observation_and_policy(device, tmp_path):
    from flash_chord.training.ppo_xpu.checkpoint import load_checkpoint_for_inference, save_checkpoint
    from flash_chord.training.ppo_xpu.learner import create_learner

    source = create_learner(_VectorEnv(device), _config())
    path = tmp_path / "learner.pt"
    save_checkpoint(path, source)

    template = create_learner(_SingleWorldEnv(device), _config(world_count=1))
    restored, _ = load_checkpoint_for_inference(path, template)

    np.testing.assert_array_equal(_numpy(restored.observation), _numpy(template.observation))
    for expected, actual in zip(
        source.train_state.params.values(),
        restored.train_state.params.values(),
        strict=True,
    ):
        np.testing.assert_array_equal(_numpy(actual), _numpy(expected))
