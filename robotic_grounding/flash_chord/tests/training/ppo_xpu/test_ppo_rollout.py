# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic tests for torch rollout collection on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_rollout.py`` for ``flash_chord.training.ppo_xpu.rollout``.
Deviations from the JAX tests:

- Each test runs on ``cpu`` and ``xpu``; ``xpu`` is skipped when torch XPU is unavailable.
- ``_DeterministicEnv`` builds ``TorchVectorStep`` (``flash_chord.training.torch_environment``)
  instead of ``VectorStep``. The JAX ``environment`` module is not imported.
- ``model.init`` is replaced by one forward pass that materializes the lazy torch layers.
- ``normalization.mean``/``variance`` are read as ``running_mean``/``running_variance``.
- ``jax.random.key`` is replaced by a CPU ``torch.Generator``.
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


class _DeterministicEnv:
    world_count = 2
    observation_dim = 3
    action_dim = 2
    objective_term_names = ("term_a", "term_b")
    termination_cause_names = ("wrist", "object")
    tracking_error_names = ("position_m", "orientation_rad")

    def __init__(self, device):
        self.device = device
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return torch.zeros((self.world_count, self.observation_dim), device=self.device)

    def step(self, action):
        from flash_chord.training.torch_environment import TorchVectorStep

        dev = self.device
        assert tuple(action.shape) == (self.world_count, self.action_dim)
        self.step_count += 1
        terminated = torch.tensor([self.step_count == 2, False], dtype=torch.int32, device=dev)
        truncated = torch.tensor([self.step_count == 2, self.step_count == 2], dtype=torch.int32, device=dev)
        if self.step_count == 2:
            episode_length = torch.tensor([2, 2], dtype=torch.int32, device=dev)
            episode_return = torch.tensor([3.0, 4.0], device=dev)
            episode_reference_progress = torch.tensor([0.25, 0.75], device=dev)
        else:
            episode_length = torch.zeros(2, device=dev)
            episode_return = torch.zeros(2, device=dev)
            episode_reference_progress = torch.zeros(2, device=dev)
        step = float(self.step_count)
        return TorchVectorStep(
            observation=torch.full((self.world_count, self.observation_dim), float(self.step_count), device=dev),
            reward=torch.tensor([float(self.step_count), float(self.step_count + 1)], device=dev),
            terminated=terminated,
            truncated=truncated,
            episode_return=episode_return,
            episode_length=episode_length,
            episode_reference_progress=episode_reference_progress,
            objective_terms=torch.tensor(
                [[step, 10.0 * step], [step + 1.0, 10.0 * step + 1.0]],
                device=dev,
            ),
            termination_causes=torch.tensor(
                [[self.step_count == 2, self.step_count == 2], [False, self.step_count == 3]],
                dtype=torch.int32,
                device=dev,
            ),
            tracking_errors=torch.tensor(
                [[step, 0.1 * step], [step + 0.5, 0.1 * step + 0.05]],
                device=dev,
            ),
            terminal_observation=torch.full((self.world_count, self.observation_dim), 999.0, device=dev),
            critic_context=torch.full((self.world_count, 3), 888.0, device=dev),
            terminal_critic_context=torch.full((self.world_count, 3), 777.0, device=dev),
        )


def _learner(device, rollout_steps, observation_normalization):
    from flash_chord.training.ppo_xpu.algorithm import create_train_state
    from flash_chord.training.ppo_xpu.config import NetworkConfig, PPOConfig, TrainingConfig
    from flash_chord.training.ppo_xpu.network import ActorCritic
    from flash_chord.training.ppo_xpu.normalization import create_normalization_state

    env = _DeterministicEnv(device)
    config = TrainingConfig(
        world_count=env.world_count,
        rollout_steps=rollout_steps,
        observation_normalization=observation_normalization,
        network=NetworkConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,)),
        ppo=PPOConfig(learning_epochs=1, mini_batches=2, schedule="fixed"),
    )
    torch.manual_seed(42)
    model = ActorCritic(action_dim=env.action_dim, config=config.network).to(device)
    model(torch.zeros((1, env.observation_dim), device=device))
    state = create_train_state(model, dict(model.named_parameters()), config.ppo)
    normalization = create_normalization_state(env.observation_dim).to(device)
    return env, config, state, normalization


def test_rollout_shapes_bootstraps_truncation_and_aggregates_metrics(device):
    from flash_chord.training.ppo_xpu.rollout import collect_rollout

    env, config, state, normalization = _learner(device, rollout_steps=3, observation_normalization=False)
    batch, observation, normalization, _, metrics = collect_rollout(
        env,
        state,
        normalization,
        env.reset(),
        torch.Generator().manual_seed(7),
        config,
    )

    assert tuple(batch.observation.shape) == (3, 2, 3)
    assert tuple(batch.action.shape) == (3, 2, 2)
    assert tuple(batch.reward.shape) == (3, 2)
    np.testing.assert_allclose(_numpy(batch.observation[:, 0, 0]), [0.0, 1.0, 2.0])
    np.testing.assert_allclose(_numpy(observation), 3.0)
    np.testing.assert_allclose(_numpy(batch.done[1]), [1.0, 1.0])
    np.testing.assert_allclose(_numpy(batch.reward[1, 0]), 2.0)
    np.testing.assert_allclose(
        _numpy(batch.reward[1, 1]),
        3.0 + config.ppo.discount * _numpy(batch.value[1, 1]),
    )
    assert int(normalization.count) == 0
    np.testing.assert_allclose(_numpy(metrics.mean_step_reward), 2.5)
    assert int(metrics.reference_end_count) == 1
    np.testing.assert_allclose(_numpy(metrics.episode_return_sum), 7.0)
    assert int(metrics.episode_length_sum) == 4
    np.testing.assert_allclose(_numpy(metrics.episode_reference_progress_sum), 1.0)
    assert int(metrics.episode_count) == 2
    np.testing.assert_allclose(_numpy(metrics.action_mean_abs_mean), 0.0, atol=1.0e-7)
    np.testing.assert_allclose(_numpy(metrics.action_std_mean), 0.1, atol=1.0e-7)
    np.testing.assert_allclose(_numpy(metrics.objective_term_mean), [2.5, 20.5])
    np.testing.assert_array_equal(_numpy(metrics.termination_cause_count), [1, 0])
    np.testing.assert_allclose(_numpy(metrics.tracking_error_mean), [2.25, 0.225])


def test_rollout_updates_normalization_from_each_next_observation(device):
    from flash_chord.training.ppo_xpu.rollout import collect_rollout

    env, config, state, normalization = _learner(device, rollout_steps=2, observation_normalization=True)
    batch, _, normalization, _, _ = collect_rollout(
        env,
        state,
        normalization,
        env.reset(),
        torch.Generator().manual_seed(7),
        config,
    )

    assert int(normalization.count) == 4
    np.testing.assert_allclose(_numpy(normalization.running_mean), 1.5)
    np.testing.assert_allclose(_numpy(normalization.running_variance), 0.25)
    np.testing.assert_allclose(_numpy(batch.observation), 0.0, atol=1.0e-7)
