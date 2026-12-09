# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for checkpoint-policy inference behavior on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_evaluation.py`` for ``flash_chord.training.ppo_xpu.evaluation``.
Deviations from the JAX test:

- Each test runs on ``cpu`` and ``xpu``; ``xpu`` is skipped when torch XPU is unavailable.
- The JAX ``jax.random.key`` becomes a CPU ``torch.Generator``, so sampled values differ from JAX.
- Tensors are converted with ``_numpy`` before comparison so XPU results can be checked.
- The JAX ``importorskip`` guards are removed because the torch path has no JAX dependency.
"""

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


class _VectorEnv:
    world_count = 2
    observation_dim = 3
    action_dim = 2

    def __init__(self, device):
        self.device = device

    def reset(self):
        return torch.zeros((self.world_count, self.observation_dim), device=self.device)


def test_policy_action_is_deterministic_by_default_and_stochastic_on_request(device):
    from flash_chord.training.ppo_xpu.config import NetworkConfig, PPOConfig, TrainingConfig
    from flash_chord.training.ppo_xpu.evaluation import EvaluationConfig, policy_action
    from flash_chord.training.ppo_xpu.learner import create_learner

    config = TrainingConfig(
        world_count=2,
        rollout_steps=2,
        network=NetworkConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,)),
        ppo=PPOConfig(learning_epochs=1, mini_batches=2),
    )
    learner = create_learner(_VectorEnv(device), config)
    deterministic = policy_action(
        learner,
        learner.observation,
        config,
        EvaluationConfig(checkpoint="model.pt"),
    )
    stochastic_config = EvaluationConfig(checkpoint="model.pt", deterministic=False)
    stochastic = policy_action(
        learner,
        learner.observation,
        config,
        stochastic_config,
        key=torch.Generator().manual_seed(1),
    )

    assert deterministic.shape == stochastic.shape == (2, 2)
    np.testing.assert_array_equal(_numpy(deterministic), 0.0)
    assert np.isfinite(_numpy(stochastic)).all()
    with pytest.raises(ValueError, match="PRNG key"):
        policy_action(learner, learner.observation, config, stochastic_config)


def test_evaluation_config_validates_checkpoint():
    from flash_chord.training.ppo_xpu.evaluation import EvaluationConfig

    with pytest.raises(ValueError, match="checkpoint"):
        EvaluationConfig(checkpoint="")

    config = EvaluationConfig(checkpoint="model.pt")
    assert config.use_checkpoint_config is True
    assert config.validate_policy_schema is True
