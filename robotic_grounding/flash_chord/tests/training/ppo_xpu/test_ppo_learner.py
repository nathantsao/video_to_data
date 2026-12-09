# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for one torch learner iteration on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_learner.py`` for ``flash_chord.training.ppo_xpu.learner``.
Deviations from the JAX tests:

- Each test runs on ``cpu`` and ``xpu``; ``xpu`` is skipped when torch XPU is unavailable.
- ``jax.tree.leaves`` is replaced by a recursive flatten over dataclass fields and tensors.
- Tensors are converted with ``_numpy`` before comparison so XPU results can be checked.
- The JAX ``importorskip`` guards are removed because the torch path has no JAX dependency.
"""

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
    return value.detach().float().cpu().numpy()


def _tensor_leaves(value):
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [value]
    if is_dataclass(value):
        return [leaf for field in fields(value) for leaf in _tensor_leaves(getattr(value, field.name))]
    return []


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


def _config(world_count=2):
    from flash_chord.training.ppo_xpu.config import NetworkConfig, PPOConfig, TrainingConfig

    return TrainingConfig(
        world_count=world_count,
        rollout_steps=2,
        network=NetworkConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,)),
        ppo=PPOConfig(learning_epochs=1, mini_batches=2),
    )


def test_two_training_iterations_advance_complete_learner_state(device):
    from flash_chord.training.ppo_xpu.learner import create_learner, train_iteration

    env = _VectorEnv(device)
    config = _config()
    learner = create_learner(env, config)
    initial_parameters = learner.train_state.params
    learner, first_metrics = train_iteration(env, learner, config)
    learner, second_metrics = train_iteration(env, learner, config)

    assert int(learner.iteration) == 2
    assert int(learner.train_state.step) == 2 * config.ppo.learning_epochs * config.ppo.mini_batches
    assert int(learner.normalization.count) == 2 * config.rollout_steps * config.world_count
    assert config.ppo.minimum_learning_rate <= float(learner.learning_rate) <= config.ppo.maximum_learning_rate
    assert any(
        not np.array_equal(_numpy(before), _numpy(after))
        for before, after in zip(
            initial_parameters.values(),
            learner.train_state.params.values(),
            strict=True,
        )
    )
    assert all(np.isfinite(_numpy(value)).all() for value in _tensor_leaves(first_metrics))
    assert all(np.isfinite(_numpy(value)).all() for value in _tensor_leaves(second_metrics))


def test_create_learner_rejects_world_count_mismatch(device):
    from flash_chord.training.ppo_xpu.learner import create_learner

    with pytest.raises(ValueError, match="environment has 2 worlds"):
        create_learner(_VectorEnv(device), _config(world_count=4))
