# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical and integration tests for the torch PPO update on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_algorithm.py`` for ``flash_chord.training.ppo_xpu.algorithm``.
Deviations from the JAX tests:

- Each test runs on ``cpu`` and ``xpu``; ``xpu`` is skipped when torch XPU is unavailable.
- ``model.init`` and ``model.apply`` are replaced by one forward pass that materializes the lazy
  torch layers, followed by direct calls to the module.
- ``jax.grad`` is replaced by ``torch.autograd.grad``.
- ``policy.mean()``/``policy.stddev()`` are properties.
- ``jax.random.key`` is replaced by ``torch.manual_seed`` for initialization and a CPU
  ``torch.Generator`` for the update's mini-batch permutations.
- Tensors are converted with ``_numpy`` before comparison so XPU results can be checked.
"""

from dataclasses import fields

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


def _metric_leaves(metrics):
    return [getattr(metrics, field.name) for field in fields(metrics)]


def _state_leaves(state):
    return [
        state.step,
        *state.params.values(),
        state.opt_state.count,
        *state.opt_state.mu.values(),
        *state.opt_state.nu.values(),
    ]


def test_compute_gae_respects_episode_boundaries(device):
    from flash_chord.training.ppo_xpu.algorithm import compute_gae

    advantage, target = compute_gae(
        reward=torch.tensor([[1.0], [2.0], [4.0]], device=device),
        value=torch.zeros((3, 1), device=device),
        done=torch.tensor([[0.0], [1.0], [0.0]], device=device),
        last_value=torch.zeros((1,), device=device),
        discount=1.0,
        gae_lambda=1.0,
    )

    expected = np.asarray([[3.0], [2.0], [4.0]])
    np.testing.assert_allclose(_numpy(advantage), expected)
    np.testing.assert_allclose(_numpy(target), expected)


def test_gaussian_kl_matches_closed_form(device):
    from flash_chord.training.ppo_xpu.algorithm import gaussian_kl

    unit = torch.ones((3, 2), device=device)
    zero = torch.zeros((3, 2), device=device)
    np.testing.assert_allclose(_numpy(gaussian_kl(zero, unit, zero, unit)), 0.0, atol=1.0e-7)
    np.testing.assert_allclose(_numpy(gaussian_kl(zero, unit, unit, unit)), 1.0, atol=1.0e-7)


def test_explained_variance_has_standard_rollout_semantics(device):
    from flash_chord.training.ppo_xpu.algorithm import explained_variance

    target = torch.tensor([1.0, 2.0, 3.0], device=device)
    np.testing.assert_allclose(_numpy(explained_variance(target, target)), 1.0)
    np.testing.assert_allclose(_numpy(explained_variance(target, torch.zeros_like(target))), 0.0)
    np.testing.assert_allclose(_numpy(explained_variance(target, -target)), -3.0)
    ones = torch.ones(3, device=device)
    np.testing.assert_allclose(_numpy(explained_variance(ones, ones)), 0.0)


def test_adaptive_learning_rate_matches_rsl_rule_and_bounds(device):
    from flash_chord.training.ppo_xpu.algorithm import adapt_learning_rate
    from flash_chord.training.ppo_xpu.config import PPOConfig

    config = PPOConfig()
    rate = torch.tensor(config.learning_rate, device=device)
    decreased = adapt_learning_rate(rate, torch.tensor(0.02, device=device), config)
    increased = adapt_learning_rate(rate, torch.tensor(0.001, device=device), config)
    unchanged = adapt_learning_rate(rate, torch.tensor(0.005, device=device), config)

    np.testing.assert_allclose(_numpy(decreased), 1.0e-3 / 1.5)
    np.testing.assert_allclose(_numpy(increased), 1.5e-3)
    np.testing.assert_allclose(_numpy(unchanged), 1.0e-3)
    np.testing.assert_allclose(
        _numpy(adapt_learning_rate(torch.tensor(1.0e-5, device=device), torch.tensor(1.0, device=device), config)),
        config.minimum_learning_rate,
    )
    np.testing.assert_allclose(
        _numpy(adapt_learning_rate(torch.tensor(1.0e-2, device=device), torch.tensor(1.0e-4, device=device), config)),
        config.maximum_learning_rate,
    )

    fixed = PPOConfig(schedule="fixed")
    np.testing.assert_allclose(_numpy(adapt_learning_rate(rate, torch.tensor(1.0, device=device), fixed)), _numpy(rate))


def test_probability_ratio_is_finite_for_extreme_log_probability_changes(device):
    from flash_chord.training.ppo_xpu.algorithm import probability_ratio

    new_log_probability = torch.tensor([-1.0e3, 0.0, 1.0e3], device=device)
    old_log_probability = torch.zeros_like(new_log_probability)
    ratio = probability_ratio(new_log_probability, old_log_probability, log_ratio_clip=20.0)

    differentiable = new_log_probability.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(
        probability_ratio(differentiable, old_log_probability, log_ratio_clip=20.0).sum(),
        differentiable,
    )

    assert np.isfinite(_numpy(ratio)).all()
    assert np.isfinite(_numpy(gradient)).all()
    np.testing.assert_allclose(float(_numpy(ratio)[-1]), np.exp(20.0), rtol=1.0e-6)


def test_probability_ratio_is_unbounded_exponential_by_default(device):
    from flash_chord.training.ppo_xpu.algorithm import probability_ratio

    new_log_probability = torch.tensor([-2.0, 0.0, 2.0], device=device)
    old_log_probability = torch.tensor([0.5, 0.0, -0.5], device=device)
    np.testing.assert_allclose(
        _numpy(probability_ratio(new_log_probability, old_log_probability)),
        np.exp(_numpy(new_log_probability) - _numpy(old_log_probability)),
        rtol=1.0e-6,
    )


def test_update_changes_parameters_and_reports_finite_metrics(device):
    from flash_chord.training.ppo_xpu.algorithm import RolloutBatch, create_train_state, update
    from flash_chord.training.ppo_xpu.config import NetworkConfig, PPOConfig
    from flash_chord.training.ppo_xpu.network import ActorCritic

    network_config = NetworkConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,))
    ppo_config = PPOConfig(learning_epochs=2, mini_batches=2, schedule="fixed")
    model = ActorCritic(action_dim=2, config=network_config).to(device)
    observation = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3) / 24.0
    model(observation.reshape(8, 3))
    parameters = dict(model.named_parameters())
    state = create_train_state(model, parameters, ppo_config)

    with torch.no_grad():
        behavior_policy, behavior_value = model(observation.reshape(8, 3))
        action = behavior_policy.mean.reshape(4, 2, 2)
        batch = RolloutBatch(
            observation=observation,
            action=action,
            log_probability=behavior_policy.log_prob(action.reshape(8, 2)).reshape(4, 2),
            value=behavior_value.reshape(4, 2),
            reward=torch.tensor([[1.0, 0.5], [0.5, 1.0], [1.0, 1.0], [0.0, 0.5]], device=device),
            done=torch.zeros((4, 2), device=device),
            action_mean=behavior_policy.mean.reshape(4, 2, 2),
            action_std=behavior_policy.stddev.reshape(4, 2, 2),
        )
    state, learning_rate, metrics = update(
        state,
        batch,
        last_value=torch.zeros((2,), device=device),
        key=torch.Generator().manual_seed(7),
        learning_rate=torch.tensor(ppo_config.learning_rate, device=device),
        config=ppo_config,
    )

    assert int(state.step) == ppo_config.learning_epochs * ppo_config.mini_batches
    np.testing.assert_allclose(_numpy(learning_rate), ppo_config.learning_rate)
    assert 0.0 <= float(metrics.clip_fraction) <= 1.0
    assert float(metrics.skipped_update_fraction) == 0.0
    assert all(np.isfinite(_numpy(value)).all() for value in _metric_leaves(metrics))
    assert any(
        not np.array_equal(_numpy(before), _numpy(after))
        for before, after in zip(parameters.values(), state.params.values(), strict=True)
    )


def test_update_rejects_nonfinite_optimizer_updates_without_poisoning_state(device):
    from flash_chord.training.ppo_xpu.algorithm import RolloutBatch, create_train_state, update
    from flash_chord.training.ppo_xpu.config import NetworkConfig, PPOConfig
    from flash_chord.training.ppo_xpu.network import ActorCritic

    network_config = NetworkConfig(actor_hidden_dims=(8,), critic_hidden_dims=(8,))
    ppo_config = PPOConfig(learning_epochs=1, mini_batches=1, schedule="fixed")
    model = ActorCritic(action_dim=2, config=network_config).to(device)
    observation = torch.zeros((2, 1, 3), dtype=torch.float32, device=device)
    model(observation.reshape(2, 3))
    parameters = dict(model.named_parameters())
    state = create_train_state(model, parameters, ppo_config)

    with torch.no_grad():
        behavior_policy, behavior_value = model(observation.reshape(2, 3))
        action = behavior_policy.mean.reshape(2, 1, 2)
        batch = RolloutBatch(
            observation=observation,
            action=action,
            log_probability=behavior_policy.log_prob(action.reshape(2, 2)).reshape(2, 1),
            value=behavior_value.reshape(2, 1),
            reward=torch.full((2, 1), float("nan"), device=device),
            done=torch.zeros((2, 1), device=device),
            action_mean=behavior_policy.mean.reshape(2, 1, 2),
            action_std=behavior_policy.stddev.reshape(2, 1, 2),
        )

    updated, learning_rate, metrics = update(
        state,
        batch,
        last_value=torch.zeros((1,), device=device),
        key=torch.Generator().manual_seed(7),
        learning_rate=torch.tensor(ppo_config.learning_rate, device=device),
        config=ppo_config,
    )

    assert int(updated.step) == 0
    assert float(metrics.skipped_update_fraction) == 1.0
    np.testing.assert_allclose(_numpy(learning_rate), ppo_config.learning_rate)
    for before, after in zip(_state_leaves(state), _state_leaves(updated), strict=True):
        np.testing.assert_array_equal(_numpy(after), _numpy(before))
