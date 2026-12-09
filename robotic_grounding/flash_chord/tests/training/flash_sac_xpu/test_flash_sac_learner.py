# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the torch XPU FlashSAC learner state transition."""

import dataclasses

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "xpu"])
def device(request) -> torch.device:
    if request.param == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(request.param)


def _config(
    *,
    total_environment_steps=20,
    updates_per_collection=2.0,
    replay=None,
    mixed_precision=False,
    reward_normalization=True,
    optimization=None,
    network=None,
    exploration=None,
):
    from flash_chord.training.flash_sac.config import (
        ExplorationConfig,
        NetworkConfig,
        OptimizationConfig,
        ReplayConfig,
        RewardNormalizationConfig,
        TrainingConfig,
    )

    return TrainingConfig(
        world_count=2,
        total_environment_steps=total_environment_steps,
        updates_per_collection=updates_per_collection,
        mixed_precision=mixed_precision,
        compute_dtype="float16" if mixed_precision else "float32",
        replay=replay or ReplayConfig(capacity=8, minimum_size=2, batch_size=2, n_step=1),
        network=network
        or NetworkConfig(
            actor_blocks=1,
            actor_hidden_dim=8,
            critic_blocks=1,
            critic_hidden_dim=8,
            expansion=2,
            atom_count=11,
        ),
        optimization=optimization or OptimizationConfig(),
        exploration=exploration or ExplorationConfig(),
        reward_normalization=RewardNormalizationConfig(enabled=reward_normalization),
    )


def _residual_network(residual_mean_head="unit_gain"):
    from flash_chord.training.flash_sac.config import NetworkConfig

    return NetworkConfig(
        actor_blocks=1,
        actor_hidden_dim=8,
        actor_head_mode="residual",
        residual_mean_head=residual_mean_head,
        initial_normalized_std=0.1,
        critic_blocks=1,
        critic_hidden_dim=8,
        expansion=2,
        atom_count=11,
    )


def _initial(device):
    observation = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3) / 10.0
    context = torch.tensor([[1.0, 0.5, 0.0], [0.75, 0.25, 1.0]], dtype=torch.float32, device=device)
    return observation, context


def _create(config, device, *, termination_cause_count=1, tracking_error_count=1):
    from flash_chord.training.flash_sac_xpu.learner import FlashSACLearner

    observation, context = _initial(device)
    return FlashSACLearner(
        config,
        observation,
        context,
        action_dim=2,
        objective_term_count=2,
        termination_cause_count=termination_cause_count,
        tracking_error_count=tracking_error_count,
        device=device,
    )


def _transition(device, action, *, step=0, invalid_action=False):
    from flash_chord.training.flash_sac_xpu.learner import Transition

    observation, context = _initial(device)
    if invalid_action:
        action = action.clone()
        action[:, 0] = float("nan")
    terminated = torch.tensor([False, step % 3 == 2], dtype=torch.int32, device=device)
    truncated = torch.tensor([step % 2 == 1, False], dtype=torch.int32, device=device)
    completed = torch.logical_or(terminated, truncated)
    return Transition(
        action=action,
        objective_terms=torch.tensor(
            [[1.0 + step, -0.5], [0.25, 0.75 + step]],
            dtype=torch.float32,
            device=device,
        ),
        terminated=terminated,
        truncated=truncated,
        episode_reference_progress=completed.to(torch.float32) * 0.5,
        termination_diagnostics=torch.stack(
            (
                torch.tensor([0.0, 1.0 + step], dtype=torch.float32, device=device),
                torch.stack(
                    (
                        terminated[1].to(torch.float32),
                        torch.tensor(2.0 + step, dtype=torch.float32, device=device),
                    )
                ),
            )
        ),
        next_observation=observation + 1.0 + step,
        next_critic_context=context + 0.25 + step,
        post_reset_observation=observation + 2.0 + step,
        post_reset_critic_context=context + 0.5 + step,
    )


def _first_action(learner):
    return learner.initial_action(learner.observation)


def _consume(
    learner,
    transition,
    device,
    *,
    weights=(1.0, 0.5),
    target_voc_scale=0.25,
    stage_changed=False,
    reset_logging=False,
):
    return learner.consume_transition(
        transition,
        torch.tensor(weights, dtype=torch.float32, device=device),
        0.05,
        target_voc_scale,
        stage_changed,
        reset_logging,
    )


def _sync(device):
    if device.type == "xpu":
        torch.xpu.synchronize(device)


def _np(value):
    return value.detach().cpu().numpy()


def _snap(values):
    return [_np(value).copy() for value in values]


def _named(module):
    return dict(module.named_parameters())


def _adam_snap(adam):
    return {
        "count": adam.count,
        "first": _snap(adam.first_moment),
        "second": _snap(adam.second_moment),
    }


def _module_snap(module, adam):
    return {
        "params": _snap(module.parameters()),
        "buffers": _snap(module.buffers()),
        "adam": _adam_snap(adam),
    }


def _assert_arrays_equal(values, expected):
    values = list(values)
    assert len(values) == len(expected)
    for actual, expected_value in zip(values, expected, strict=True):
        np.testing.assert_array_equal(_np(actual), expected_value)


def _assert_arrays_close(values, expected, *, atol=1.0e-7):
    values = list(values)
    assert len(values) == len(expected)
    for actual, expected_value in zip(values, expected, strict=True):
        np.testing.assert_allclose(_np(actual), expected_value, rtol=1.0e-6, atol=atol)


def _assert_adam_equal(adam, expected):
    assert adam.count == expected["count"]
    _assert_arrays_equal(adam.first_moment, expected["first"])
    _assert_arrays_equal(adam.second_moment, expected["second"])


def _assert_module_equal(module, adam, expected):
    _assert_arrays_equal(module.parameters(), expected["params"])
    _assert_arrays_equal(module.buffers(), expected["buffers"])
    _assert_adam_equal(adam, expected["adam"])


def _generator_clone(learner):
    clone = torch.Generator(device=learner.device)
    clone.set_state(learner.generator.get_state())
    return clone


def _ramp_directions(learner):
    return [
        torch.arange(1, parameter.numel() + 1, dtype=torch.float32, device=learner.device).reshape(parameter.shape)
        for parameter in learner.actor.parameters()
    ]


def _parameter_module(parameter_names, device):
    module = torch.nn.Module()
    for name in parameter_names:
        *parents, leaf = name.split(".")
        owner = module
        for parent in parents:
            if not hasattr(owner, parent):
                owner.add_module(parent, torch.nn.Module())
            owner = getattr(owner, parent)
        owner.register_parameter(leaf, torch.nn.Parameter(torch.ones(2, device=device)))
    return module


def _assert_selective_scaling(learner, directions, scaled, scaled_names, multiplier):
    names = [name for name, _ in learner.actor.named_parameters()]
    assert set(scaled_names) <= set(names)
    assert len(scaled) == len(directions) == len(names)
    for name, before, after in zip(names, directions, scaled, strict=True):
        if name in scaled_names:
            np.testing.assert_allclose(_np(after), multiplier * _np(before))
        else:
            np.testing.assert_array_equal(_np(after), _np(before))


def test_create_learner_initializes_fixed_float32_state_and_independent_target(device):
    learner = _create(_config(), device)

    assert learner.observation.shape == (2, 3)
    assert learner.critic_context.shape == (2, 3)
    assert learner.replay.storage["observation"].shape == (8, 3)
    assert learner.replay.storage["action"].shape == (8, 2)
    assert learner.replay.storage["objective_terms"].shape == (8, 2)
    assert learner.loss_scale.scale == 1.0
    assert isinstance(learner.environment_steps, int)
    assert isinstance(learner.global_update_step, int)
    assert all(value.dtype == torch.float32 for value in learner.actor.parameters())
    assert all(value.dtype == torch.float32 for value in learner.critic.parameters())

    critic_leaf = next(learner.critic.parameters())
    target_leaf = next(learner.target_critic.parameters())
    np.testing.assert_array_equal(_np(target_leaf), _np(critic_leaf))
    assert critic_leaf.data_ptr() != target_leaf.data_ptr()


def test_create_learner_rejects_incomplete_critic_context(device):
    from flash_chord.training.flash_sac_xpu.learner import FlashSACLearner

    observation, _ = _initial(device)
    with pytest.raises(ValueError, match="applied_voc_scale"):
        FlashSACLearner(
            _config(),
            observation,
            torch.zeros((2, 2), dtype=torch.float32, device=device),
            action_dim=2,
            objective_term_count=2,
            device=device,
        )


def test_expanded_critic_context_preserves_markov_fields_across_stage_change(device):
    from flash_chord.lifecycle.reset import RESET_CONTEXT_NAMES
    from flash_chord.training.flash_sac_xpu.learner import FlashSACLearner

    observation, reset_context = _initial(device)
    extra_context = torch.tensor(
        [[0.1, 1.0, 2.0], [0.2, 3.0, 4.0]],
        dtype=torch.float32,
        device=device,
    )
    context = torch.cat((reset_context, extra_context), dim=-1)
    context_names = RESET_CONTEXT_NAMES + (
        "normalized_reference_phase",
        "object_body_0_linear_velocity_w_x",
        "object_body_0_linear_velocity_w_y",
    )
    learner = FlashSACLearner(
        _config(updates_per_collection=0.5),
        observation,
        context,
        action_dim=2,
        objective_term_count=2,
        termination_cause_count=1,
        tracking_error_count=1,
        critic_context_names=context_names,
        device=device,
    )
    action = torch.zeros((2, 2), dtype=torch.float32, device=device)
    transition = dataclasses.replace(
        _transition(device, action),
        next_critic_context=context + 0.25,
        post_reset_critic_context=context + 0.5,
    )

    _consume(learner, transition, device, target_voc_scale=0.1, stage_changed=True)

    np.testing.assert_allclose(_np(learner.replay.storage["critic_context"][:2, 3:]), _np(extra_context))
    np.testing.assert_allclose(_np(learner.critic_context[:, 3:]), _np(extra_context + 0.5))


@pytest.mark.parametrize("observation_storage_dtype", ["float32", "float16"])
def test_one_donated_call_crosses_warmup_runs_scan_and_returns_next_action(observation_storage_dtype, device):
    from flash_chord.training.flash_sac.config import ReplayConfig

    observation, context = _initial(device)
    replay = ReplayConfig(
        capacity=8,
        minimum_size=2,
        batch_size=2,
        n_step=1,
        observation_storage_dtype=observation_storage_dtype,
    )
    learner = _create(_config(replay=replay), device)
    action = _first_action(learner)
    assert action.shape == (2, 2)
    assert np.all(np.abs(_np(action)) <= 1.0)
    initial_generator_state = learner.generator.get_state()

    next_action, metrics = _consume(learner, _transition(device, action), device)
    _sync(device)

    assert next_action.shape == (2, 2)
    assert np.all(np.abs(_np(next_action)) <= 1.0)
    assert int(learner.replay.size) == 2
    assert learner.replay.storage["observation"].dtype == getattr(torch, observation_storage_dtype)
    assert learner.environment_steps == 2
    assert learner.global_update_step == 2
    assert learner.actor_schedule_step == 1
    assert learner.temperature_schedule_step == 1
    assert learner.critic_schedule_step == 2
    assert int(metrics.actor_update_count) == 1
    assert int(metrics.critic_update_count) == 2
    assert float(metrics.action_abs_mean_per_env_action) == pytest.approx(float(np.abs(_np(action)).mean()))
    assert float(learner.update_credit) == 0.0
    np.testing.assert_allclose(_np(learner.observation), _np(observation + 2.0))
    np.testing.assert_allclose(_np(learner.critic_context), _np(context + 0.5))
    assert not torch.equal(learner.generator.get_state(), initial_generator_state)
    for field in dataclasses.fields(metrics):
        value = getattr(metrics, field.name)
        assert np.isfinite(_np(value) if isinstance(value, torch.Tensor) else np.asarray(value)).all()


def test_explicit_learning_rate_horizon_makes_common_update_prefix_budget_independent(device):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    optimization = OptimizationConfig(learning_rate_schedule_updates=8)
    short = _create(_config(total_environment_steps=20, optimization=optimization), device)
    long = _create(_config(total_environment_steps=40, optimization=optimization), device)
    short_action = _first_action(short)
    long_action = _first_action(long)

    for step in range(3):
        np.testing.assert_array_equal(_np(short_action), _np(long_action))
        transition = _transition(device, short_action, step=step)
        short_action, _ = _consume(short, transition, device)
        long_action, _ = _consume(long, transition, device)

    _sync(device)
    _assert_module_equal(short.actor, short.actor_adam, _module_snap(long.actor, long.actor_adam))
    _assert_module_equal(short.critic, short.critic_adam, _module_snap(long.critic, long.critic_adam))
    _assert_arrays_equal([short.log_temperature], _snap([long.log_temperature]))
    _assert_adam_equal(short.temperature_adam, _adam_snap(long.temperature_adam))
    assert short.actor_schedule_step == long.actor_schedule_step == 3
    assert short.critic_schedule_step == long.critic_schedule_step == 6
    assert short.temperature_schedule_step == long.temperature_schedule_step == 3


def test_residual_mean_update_scaling_is_selective_and_default_is_exact_noop(device):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    default = _create(
        _config(
            network=_residual_network(),
            optimization=OptimizationConfig(residual_mean_learning_rate_multiplier=1.0),
        ),
        device,
    )
    assert default._residual_mean_transform() is None

    scaled = _create(
        _config(
            network=_residual_network(),
            optimization=OptimizationConfig(residual_mean_learning_rate_multiplier=0.1),
        ),
        device,
    )
    transform = scaled._residual_mean_transform()
    assert transform is not None
    directions = _ramp_directions(scaled)
    transformed = transform([direction.clone() for direction in directions])
    _assert_selective_scaling(scaled, directions, transformed, {"mean.gain", "mean_bias"}, 0.1)


def test_zero_dense_mean_update_scaling_is_selective(device):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    learner = _create(
        _config(
            network=_residual_network(residual_mean_head="zero_dense"),
            optimization=OptimizationConfig(residual_mean_learning_rate_multiplier=0.1),
        ),
        device,
    )
    transform = learner._residual_mean_transform()
    assert transform is not None
    directions = _ramp_directions(learner)
    transformed = transform([direction.clone() for direction in directions])
    _assert_selective_scaling(learner, directions, transformed, {"mean.kernel", "mean_bias"}, 0.1)


@pytest.mark.parametrize(
    "parameter_names",
    [
        ["mean.gain"],
        ["mean.unit_kernel", "mean_bias"],
        ["weight"],
    ],
)
def test_residual_mean_update_scaling_rejects_incompatible_parameter_paths(parameter_names, device):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    learner = _create(
        _config(
            network=_residual_network(),
            optimization=OptimizationConfig(residual_mean_learning_rate_multiplier=0.1),
        ),
        device,
    )
    learner.actor = _parameter_module(parameter_names, device)

    with pytest.raises((TypeError, ValueError), match="residual actor parameters"):
        learner._residual_mean_transform()


@pytest.mark.parametrize(
    ("residual_mean_head", "parameter_name"),
    [("unit_gain", "gain"), ("zero_dense", "kernel")],
)
def test_residual_mean_multiplier_scales_only_mean_head_and_bias_optimizer_steps(
    residual_mean_head,
    parameter_name,
    device,
):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    network = _residual_network(residual_mean_head=residual_mean_head)
    base = _create(
        _config(
            updates_per_collection=1.0,
            network=network,
            optimization=OptimizationConfig(residual_mean_learning_rate_multiplier=1.0),
        ),
        device,
    )
    scaled = _create(
        _config(
            updates_per_collection=1.0,
            network=network,
            optimization=OptimizationConfig(residual_mean_learning_rate_multiplier=0.25),
        ),
        device,
    )
    base_action = _first_action(base)
    scaled_action = _first_action(scaled)
    np.testing.assert_array_equal(_np(scaled_action), _np(base_action))

    mean_key = f"mean.{parameter_name}"
    initial_mean_parameter = _named(base.actor)[mean_key].detach().cpu().numpy().copy()
    initial_bias = _named(base.actor)["mean_bias"].detach().cpu().numpy().copy()
    transition = _transition(device, base_action)
    _, base_metrics = _consume(base, transition, device)
    _, scaled_metrics = _consume(scaled, transition, device)
    _sync(device)

    base_params = _named(base.actor)
    scaled_params = _named(scaled.actor)
    base_mean_delta = _np(base_params[mean_key]) - initial_mean_parameter
    scaled_mean_delta = _np(scaled_params[mean_key]) - initial_mean_parameter
    base_bias_delta = _np(base_params["mean_bias"]) - initial_bias
    scaled_bias_delta = _np(scaled_params["mean_bias"]) - initial_bias
    assert np.any(base_mean_delta != 0.0)
    assert np.any(base_bias_delta != 0.0)
    np.testing.assert_allclose(scaled_mean_delta, 0.25 * base_mean_delta, rtol=1.0e-5, atol=1.0e-8)
    np.testing.assert_allclose(scaled_bias_delta, 0.25 * base_bias_delta, rtol=1.0e-5, atol=1.0e-8)

    for name, parameter in base_params.items():
        if name in {"mean_bias", mean_key}:
            continue
        np.testing.assert_array_equal(_np(scaled_params[name]), _np(parameter))
    _assert_adam_equal(scaled.actor_adam, _adam_snap(base.actor_adam))
    _assert_arrays_equal(scaled.actor.buffers(), _snap(base.actor.buffers()))
    _assert_arrays_equal([scaled.log_temperature], _snap([base.log_temperature]))
    _assert_adam_equal(scaled.temperature_adam, _adam_snap(base.temperature_adam))
    assert scaled.actor_schedule_step == base.actor_schedule_step == 1
    assert float(scaled_metrics.actor_loss_mean_per_update) == float(base_metrics.actor_loss_mean_per_update)
    assert float(scaled_metrics.actor_entropy_mean_per_update) == float(base_metrics.actor_entropy_mean_per_update)


def test_actor_learning_rate_multiplier_scales_trunk_and_both_policy_heads(device):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    network = _residual_network()
    base = _create(
        _config(
            updates_per_collection=1.0,
            network=network,
            optimization=OptimizationConfig(actor_learning_rate_multiplier=1.0),
        ),
        device,
    )
    scaled = _create(
        _config(
            updates_per_collection=1.0,
            network=network,
            optimization=OptimizationConfig(actor_learning_rate_multiplier=0.25),
        ),
        device,
    )

    with torch.no_grad():
        for learner in (base, scaled):
            learner.actor.mean.gain.fill_(0.1)
            learner.actor.log_std.gain.fill_(0.1)

    base_action = _first_action(base)
    scaled_action = _first_action(scaled)
    np.testing.assert_array_equal(_np(scaled_action), _np(base_action))

    initial_params = {name: parameter.detach().cpu().numpy().copy() for name, parameter in base.actor.named_parameters()}
    transition = _transition(device, base_action)
    _, base_metrics = _consume(base, transition, device)
    _, scaled_metrics = _consume(scaled, transition, device)
    _sync(device)

    base_params = _named(base.actor)
    scaled_params = _named(scaled.actor)
    for parameter_name in ("mean_bias", "log_std_bias"):
        initial = initial_params[parameter_name]
        base_delta = _np(base_params[parameter_name]) - initial
        scaled_delta = _np(scaled_params[parameter_name]) - initial
        assert np.any(base_delta != 0.0)
        np.testing.assert_allclose(scaled_delta, 0.25 * base_delta, rtol=3.0e-4, atol=2.0e-8)

    for module_name in ("embed", "mean", "log_std"):
        key = f"{module_name}.unit_kernel"
        initial = initial_params[key]
        base_delta = _np(base_params[key]) - initial
        scaled_delta = _np(scaled_params[key]) - initial
        assert np.linalg.norm(base_delta) > 0.0
        assert np.linalg.norm(scaled_delta) < np.linalg.norm(base_delta)
        assert not np.array_equal(_np(scaled_params[key]), _np(base_params[key]))

    _assert_adam_equal(scaled.actor_adam, _adam_snap(base.actor_adam))
    _assert_arrays_equal(scaled.actor.buffers(), _snap(base.actor.buffers()))
    _assert_arrays_equal([scaled.log_temperature], _snap([base.log_temperature]))
    _assert_adam_equal(scaled.temperature_adam, _adam_snap(base.temperature_adam))
    assert scaled.actor_schedule_step == base.actor_schedule_step == 1
    assert float(scaled_metrics.actor_loss_mean_per_update) == float(base_metrics.actor_loss_mean_per_update)
    assert float(scaled_metrics.actor_entropy_mean_per_update) == float(base_metrics.actor_entropy_mean_per_update)


def test_default_uniform_warmup_matches_upstream_action_before_replay_minimum(device):
    learner = _create(_config(), device)
    expected_generator = _generator_clone(learner)
    expected_action = torch.empty((2, 2), dtype=torch.float32, device=device).uniform_(
        -1.0,
        1.0,
        generator=expected_generator,
    )

    action = _first_action(learner)

    np.testing.assert_array_equal(_np(action), _np(expected_action))
    assert torch.equal(learner.generator.get_state(), expected_generator.get_state())
    assert learner.exploration.repeat_count == 0
    assert learner.exploration.repeat_length == 0


def test_policy_warmup_uses_residual_actor_before_replay_minimum(device):
    from flash_chord.training.flash_sac.config import ExplorationConfig, ReplayConfig

    config = _config(
        replay=ReplayConfig(capacity=8, minimum_size=8, batch_size=2, n_step=1),
        network=_residual_network(),
        exploration=ExplorationConfig(warmup_action="policy"),
    )
    learner = _create(config, device)

    action = _first_action(learner)

    assert int(learner.replay.size) == 0
    assert learner.exploration.repeat_count == 1
    assert learner.exploration.repeat_length >= 1
    assert np.max(np.abs(_np(action))) < 1.0


def test_logging_window_accumulates_inside_donated_call_and_resets_after_emission(device):
    learner = _create(_config(), device)
    action = torch.zeros((2, 2), dtype=torch.float32, device=device)
    for step in range(3):
        _, metrics = _consume(
            learner,
            _transition(device, action, step=step),
            device,
            reset_logging=step == 2,
        )

    assert int(metrics.actor_update_count) == 3
    assert int(metrics.critic_update_count) == 6
    assert float(metrics.reward_mean_per_env_step) == pytest.approx(0.071875)
    np.testing.assert_allclose(
        _np(metrics.objective_contribution_mean_per_env_step),
        [0.05625, 0.015625],
        rtol=1.0e-6,
    )
    assert float(metrics.episode_return_mean_per_completed_episode) == pytest.approx(0.146875)
    assert float(metrics.episode_length_mean_per_completed_episode) == pytest.approx(2.5)
    assert float(metrics.episode_reference_progress_mean_per_completed_episode) == pytest.approx(0.5)
    assert int(metrics.episode_count) == 2
    assert int(metrics.reference_end_count) == 1
    np.testing.assert_array_equal(_np(metrics.termination_cause_count), [1])
    np.testing.assert_allclose(_np(metrics.tracking_error_mean_per_env_step), [2.5])

    assert int(learner.logging.environment_step_count) == 0
    assert int(learner.logging.episode_count) == 0
    np.testing.assert_allclose(_np(learner.logging.running_episode_return), [0.1375, 0.0])
    np.testing.assert_array_equal(_np(learner.logging.running_episode_length), [1, 0])


def test_logging_window_assigns_overlapping_termination_causes_exclusively_in_name_order(device):
    learner = _create(
        _config(),
        device,
        termination_cause_count=2,
        tracking_error_count=1,
    )
    action = torch.zeros((2, 2), dtype=torch.float32, device=device)
    transition = dataclasses.replace(
        _transition(device, action, step=2),
        termination_diagnostics=torch.tensor(
            [[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]],
            dtype=torch.float32,
            device=device,
        ),
    )
    _, metrics = _consume(learner, transition, device, reset_logging=True)

    assert int(metrics.episode_count) == 1
    np.testing.assert_array_equal(_np(metrics.termination_cause_count), [1, 0])


def test_reward_statistics_include_current_transition_before_same_call_updates(device):
    learner = _create(_config(updates_per_collection=0.5), device)
    action = _first_action(learner)
    transition = _transition(device, action)
    _, metrics = _consume(learner, transition, device, weights=(2.0, -1.0))

    expected_reward = 0.05 * torch.einsum(
        "wt,t->w",
        transition.objective_terms,
        torch.tensor([2.0, -1.0], dtype=torch.float32, device=device),
    )
    np.testing.assert_allclose(_np(learner.reward_normalizer.discounted_return), _np(expected_reward))
    assert int(metrics.critic_update_count) == 0
    assert float(learner.update_credit) == 0.5

    _, metrics = _consume(learner, _transition(device, action, step=1), device)
    assert int(metrics.critic_update_count) == 1
    assert learner.global_update_step == 1
    assert float(learner.update_credit) == 0.0


def test_stage_change_flushes_pending_without_dropping_committed_replay(device):
    from flash_chord.training.flash_sac.config import ReplayConfig

    config = _config(
        updates_per_collection=0.5,
        replay=ReplayConfig(capacity=8, minimum_size=8, batch_size=2, n_step=3),
    )
    learner = _create(config, device)
    action = torch.zeros((2, 2), dtype=torch.float32, device=device)
    _consume(learner, _transition(device, action), device)
    assert learner.replay.pending_size == 1
    assert int(learner.replay.size) == 0

    _consume(
        learner,
        _transition(device, action, step=1),
        device,
        target_voc_scale=0.1,
        stage_changed=True,
    )
    assert learner.replay.pending_size == 1
    assert int(learner.replay.size) == 0
    np.testing.assert_allclose(_np(learner.replay.pending["critic_context"][0, :, 1]), 0.1)
    np.testing.assert_allclose(_np(learner.replay.pending["critic_context"][0, 1, 0]), 0.1)
    np.testing.assert_allclose(_np(learner.replay.pending["critic_context"][0, 0, 0]), 1.5)


def test_configurable_stage_clear_retains_only_new_stage_entries(device):
    from flash_chord.training.flash_sac.config import ReplayConfig

    replay = ReplayConfig(
        capacity=8,
        minimum_size=8,
        batch_size=2,
        n_step=1,
        clear_on_stage_change=True,
    )
    learner = _create(_config(updates_per_collection=0.5, replay=replay), device)
    action = torch.zeros((2, 2), dtype=torch.float32, device=device)
    _consume(learner, _transition(device, action), device)
    assert int(learner.replay.size) == 2

    _consume(
        learner,
        _transition(device, action, step=1),
        device,
        target_voc_scale=0.1,
        stage_changed=True,
    )
    assert int(learner.replay.size) == 2


def test_policy_warmup_remains_policy_driven_after_stage_clear_below_minimum(device):
    from flash_chord.training.flash_sac.config import ExplorationConfig, ReplayConfig
    from flash_chord.training.flash_sac_xpu.exploration import collection_action

    replay = ReplayConfig(
        capacity=8,
        minimum_size=8,
        batch_size=2,
        n_step=1,
        clear_on_stage_change=True,
    )
    config = _config(
        updates_per_collection=0.5,
        replay=replay,
        network=_residual_network(),
        exploration=ExplorationConfig(warmup_action="policy"),
    )
    learner = _create(config, device)
    action = _first_action(learner)
    action, _ = _consume(learner, _transition(device, action), device)
    assert int(learner.replay.size) == 2

    transition = _transition(device, action, step=1)
    expected_generator = _generator_clone(learner)
    with torch.no_grad():
        expected_action, expected_exploration = collection_action(
            learner.actor,
            transition.post_reset_observation,
            learner.exploration,
            learner.cdf,
            stochastic=True,
            generator=expected_generator,
            action_transform=learner.config.network.action_transform,
            action_scale=learner.config.network.action_scale,
        )
    _sync(device)

    next_action, _ = _consume(
        learner,
        transition,
        device,
        target_voc_scale=0.1,
        stage_changed=True,
    )

    assert int(learner.replay.size) == 2
    np.testing.assert_array_equal(_np(next_action), _np(expected_action))
    assert learner.exploration.repeat_count == expected_exploration.repeat_count
    assert torch.equal(learner.generator.get_state(), expected_generator.get_state())


def test_nonfinite_critic_skips_only_adam_but_keeps_attempt_side_effects(device):
    from flash_chord.training.flash_sac.config import OptimizationConfig

    optimization = OptimizationConfig(
        loss_scale_initial=8.0,
        loss_scale_growth_factor=2.0,
        loss_scale_backoff_factor=0.5,
        loss_scale_growth_interval=2,
    )
    config = _config(
        updates_per_collection=1.0,
        mixed_precision=True,
        reward_normalization=False,
        optimization=optimization,
    )
    learner = _create(config, device)
    action = _first_action(learner)
    with torch.no_grad():
        for parameter in learner.target_critic.parameters():
            parameter.zero_()
    critic_params = _snap(learner.critic.parameters())
    critic_adam = _adam_snap(learner.critic_adam)
    actor_buffers = _snap(learner.actor.buffers())
    target_buffers = _snap(learner.target_critic.buffers())
    temperature = torch.exp(learner.log_temperature).item()

    _, metrics = _consume(
        learner,
        _transition(device, action, invalid_action=True),
        device,
    )

    assert float(metrics.actor_skipped_fraction) == 0.0
    assert float(metrics.critic_skipped_fraction) == 1.0
    _assert_arrays_close(learner.critic.parameters(), critic_params)
    _assert_adam_equal(learner.critic_adam, critic_adam)
    assert learner.actor_schedule_step == 1
    assert learner.temperature_schedule_step == 1
    assert learner.critic_schedule_step == 1
    assert float(learner.loss_scale.scale) == 4.0
    assert int(learner.loss_scale.finite_steps) == 0
    assert torch.exp(learner.log_temperature).item() != temperature
    assert any(
        not np.array_equal(_np(actual), before)
        for actual, before in zip(learner.actor.buffers(), actor_buffers, strict=True)
    )
    assert any(
        not np.array_equal(_np(actual), before)
        for actual, before in zip(learner.target_critic.buffers(), target_buffers, strict=True)
    )
    assert any(np.any(_np(value) != 0.0) for value in learner.target_critic.parameters())


def test_apply_adam_if_finite_preserves_parameters_and_moments_on_failure(device):
    from flash_chord.training.flash_sac_xpu.learner import create_adam_state

    learner = _create(_config(), device)
    params = [torch.tensor([1.0, -2.0], dtype=torch.float32, device=device)]
    adam = create_adam_state(params)
    gradients = [torch.tensor([float("inf"), 1.0], dtype=torch.float32, device=device)]
    params_before = _snap(params)
    adam_before = _adam_snap(adam)

    learner._apply_adam_if_finite(params, adam, gradients, 1.0e-3, False)

    _assert_arrays_equal(params, params_before)
    _assert_adam_equal(adam, adam_before)


def test_compiled_transition_validation_rejects_shape(device):
    learner = _create(_config(), device)
    transition = dataclasses.replace(
        _transition(device, torch.zeros((2, 2), dtype=torch.float32, device=device)),
        action=torch.zeros((2, 3), dtype=torch.float32, device=device),
    )

    with pytest.raises(ValueError, match="transition action"):
        _consume(learner, transition, device)
