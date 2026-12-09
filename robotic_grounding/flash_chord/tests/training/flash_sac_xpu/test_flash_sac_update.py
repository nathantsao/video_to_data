# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch-oracle and compile tests for the XPU FlashSAC update math.

Mirrors tests/training/flash_sac/test_flash_sac_update.py. Oracle values come from the shared
fixture tests/training/flash_sac/fixtures/update_oracle.json. The JAX reference parity tests
(previously in test_update_parity.py) are folded in at the end of this file.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from flash_chord.training.flash_sac_xpu.update import (
    actor_loss,
    categorical_cross_entropy,
    categorical_td_target,
    create_loss_scale,
    ema_update_,
    gradients_are_finite,
    learning_rate,
    schedule_steps,
    select_min_q_log_probability,
    temperature_loss,
    unscale_gradients,
    update_loss_scale,
)

_ORACLE_PATH = Path(__file__).resolve().parents[1] / "flash_sac" / "fixtures" / "update_oracle.json"

DEVICES = ["cpu", "xpu"]


@pytest.fixture(params=DEVICES, ids=DEVICES)
def device(request):
    if request.param == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(request.param)


def _oracle():
    oracle = json.loads(_ORACLE_PATH.read_text())
    assert oracle["upstream_commit"] == "87edc9061150ae9e962dd84e6544e27a1554b3ab"
    return oracle


def _t(values, device, dtype=torch.float32):
    return torch.tensor(values, dtype=dtype, device=device)


@pytest.mark.parametrize("compiled", [False, True])
def test_minimum_q_selects_complete_distribution_and_ties_choose_first(compiled, device):
    oracle = _oracle()["minimum_q"]
    select = torch.compile(select_min_q_log_probability) if compiled else select_min_q_log_probability
    selected = select(_t(oracle["q"], device), _t(oracle["log_probability"], device))

    np.testing.assert_allclose(selected.cpu().numpy(), oracle["selected"], rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_array_equal(selected[2].cpu().numpy(), np.asarray(oracle["log_probability"])[0, 2])


@pytest.mark.parametrize("compiled", [False, True])
def test_categorical_target_matches_torch_and_is_gradient_stopped(compiled, device):
    oracle = _oracle()["categorical_target"]
    reward = _t(oracle["reward"], device)
    terminated = _t(oracle["terminated"], device, torch.bool)
    temperature_log_probability = _t(oracle["temperature_log_probability"], device)

    def project(log_probability):
        return categorical_td_target(
            log_probability,
            reward,
            terminated,
            temperature_log_probability,
            bootstrap_discount=oracle["bootstrap_discount"],
            value_min=oracle["value_min"],
            value_max=oracle["value_max"],
        )

    log_probability = _t(oracle["target_log_probability"], device).requires_grad_(True)
    project = torch.compile(project) if compiled else project
    probability = project(log_probability)

    np.testing.assert_allclose(probability.detach().cpu().numpy(), oracle["probability"], rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(probability.detach().sum(dim=-1).cpu().numpy(), 1.0, atol=1.0e-7)
    # The target is detached: no gradient path reaches the input (torch analog of a zero JAX gradient).
    assert not probability.requires_grad


def test_categorical_cross_entropy_averages_critics_and_batch(device):
    target = _t([[0.25, 0.75], [1.0, 0.0]], device)
    predicted = torch.log(
        _t(
            [
                [[0.4, 0.6], [0.8, 0.2]],
                [[0.3, 0.7], [0.5, 0.5]],
            ],
            device,
        )
    )
    expected = -np.mean(
        [
            0.25 * np.log(0.4) + 0.75 * np.log(0.6),
            np.log(0.8),
            0.25 * np.log(0.3) + 0.75 * np.log(0.7),
            np.log(0.5),
        ]
    )
    assert float(categorical_cross_entropy(target, predicted)) == pytest.approx(expected)


@pytest.mark.parametrize("compiled", [False, True])
def test_actor_objective_matches_torch_oracle_and_gradient_boundaries(compiled, device):
    oracle = _oracle()["actor"]
    replay_action = _t(oracle["replay_action"], device)

    def objective(log_probability, minimum_q, action, temperature):
        return actor_loss(
            log_probability,
            minimum_q,
            action,
            replay_action,
            temperature,
            behavior_cloning_coefficient=oracle["behavior_cloning_coefficient"],
        )

    objective = torch.compile(objective) if compiled else objective
    log_probability = _t(oracle["log_probability"], device)
    minimum_q = _t(oracle["minimum_q"], device).requires_grad_(True)
    action = _t(oracle["action"], device)
    temperature = _t(oracle["temperature"], device).requires_grad_(True)
    result = objective(log_probability, minimum_q, action, temperature)

    assert result.loss.item() == pytest.approx(oracle["loss"], rel=1.0e-6)
    assert result.entropy.item() == pytest.approx(oracle["entropy"])
    assert result.mean_action.item() == pytest.approx(oracle["mean_action"])
    assert result.behavior_cloning_loss.item() == pytest.approx(oracle["behavior_cloning_loss"])

    q_gradient, temperature_gradient = torch.autograd.grad(
        result.loss, (minimum_q, temperature), allow_unused=True
    )
    np.testing.assert_allclose(q_gradient.cpu().numpy(), -1.0 / 3.0, atol=1.0e-7)
    # actor_loss detaches the temperature, so there is no gradient path (JAX reports 0.0).
    assert temperature_gradient is None


@pytest.mark.parametrize("compiled", [False, True])
def test_temperature_objective_matches_torch_value_loss_and_gradient(compiled, device):
    oracle = _oracle()["temperature"]
    entropy = _t(oracle["entropy"], device)

    def objective(log_temperature):
        return temperature_loss(log_temperature, entropy, oracle["target_entropy"])

    objective = torch.compile(objective) if compiled else objective
    log_temperature = _t([oracle["log_temperature"]], device).requires_grad_(True)
    result = objective(log_temperature)
    gradient = torch.autograd.grad(result.loss, log_temperature)[0]

    assert result.loss.shape == ()
    assert result.value.shape == ()
    assert result.value.item() == pytest.approx(oracle["value"], rel=1.0e-6)
    assert result.loss.item() == pytest.approx(oracle["loss"], rel=1.0e-6)
    np.testing.assert_allclose(gradient.cpu().numpy(), [oracle["log_temperature_gradient"]], rtol=1.0e-6)


def test_learning_rate_matches_upstream_schedule_at_boundaries(device):
    oracle = _oracle()["schedule"]
    warmup_steps, decay_steps = schedule_steps(
        oracle["decay_steps"], oracle["warmup_steps"] / oracle["decay_steps"], 1.0
    )
    steps = _t(oracle["steps"], device, torch.int32)
    values = learning_rate(
        steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        initial=oracle["initial"],
        peak=oracle["peak"],
        end=oracle["end"],
        device=device,
    )

    np.testing.assert_allclose(values.cpu().numpy(), oracle["values"], rtol=1.0e-6, atol=1.0e-10)


def test_actor_and_temperature_schedule_clocks_advance_only_when_updated(device):
    actor_update_period = 2
    warmup_steps, decay_steps = schedule_steps(100, 0.1, 1.0)
    global_updates = torch.arange(8, dtype=torch.int32, device=device)
    critic_clock = global_updates
    delayed_clock = global_updates // actor_update_period
    critic_rate = learning_rate(
        critic_clock,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        initial=1.0e-4,
        peak=4.0e-4,
        end=5.0e-5,
        device=device,
    )
    delayed_rate = learning_rate(
        delayed_clock,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        initial=1.0e-4,
        peak=4.0e-4,
        end=5.0e-5,
        device=device,
    )

    assert delayed_clock.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert float(delayed_rate[-1]) < float(critic_rate[-1])


def test_ema_matches_oracle_for_parameter_pytree(device):
    oracle = _oracle()["ema"]
    target = [_t(oracle["target"], device)]
    source = [_t(oracle["source"], device)]
    ema_update_(target, source, oracle["tau"])

    np.testing.assert_allclose(target[0].cpu().numpy(), oracle["result"], atol=1.0e-7)


def test_shared_loss_scale_matches_pytorch_growth_and_backoff_timing():
    def advance(state, finite_sequence):
        for finite in finite_sequence:
            state = update_loss_scale(
                state,
                finite,
                growth_interval=3,
                growth_factor=2.0,
                backoff_factor=0.5,
                enabled=True,
            )
        return state

    state = create_loss_scale(8.0, enabled=True)
    state = advance(state, [True, True])
    assert float(state.scale) == 8.0
    assert int(state.finite_steps) == 2
    state = advance(state, [True])
    assert float(state.scale) == 16.0
    assert int(state.finite_steps) == 0
    state = advance(state, [False])
    assert float(state.scale) == 8.0
    assert int(state.finite_steps) == 0

    inert = create_loss_scale(8.0, enabled=False)
    inert = update_loss_scale(
        inert,
        False,
        growth_interval=3,
        growth_factor=2.0,
        backoff_factor=0.5,
        enabled=False,
    )
    assert float(inert.scale) == 1.0
    assert int(inert.finite_steps) == 0


def test_gradient_unscale_promotes_float32_and_finite_check_covers_tree(device):
    state = create_loss_scale(8.0, enabled=True)
    gradients = unscale_gradients(
        state,
        [_t([8.0, -16.0], device, torch.float16), _t([24.0], device)],
    )

    assert all(value.dtype == torch.float32 for value in gradients)
    np.testing.assert_allclose(gradients[0].cpu().numpy(), [1.0, -2.0])
    np.testing.assert_allclose(gradients[1].cpu().numpy(), [3.0])
    assert gradients_are_finite(gradients)

    overflowed = unscale_gradients(state, [_t([float("inf")], device), _t([1.0], device)])
    assert not gradients_are_finite(overflowed)


def test_selection_projection_and_cross_entropy_compose_in_one_compile(device):
    oracle = _oracle()["minimum_q"]
    q = _t(oracle["q"], device)
    target_log_probability = _t(oracle["log_probability"], device)
    predicted_log_probability = target_log_probability
    reward = _t([0.1, -0.2, 0.3, 0.4], device)
    terminated = _t([False, False, True, False], device, torch.bool)
    temperature_log_probability = torch.zeros((4,), dtype=torch.float32, device=device)

    def loss(q_value, target_log, predicted_log):
        selected = select_min_q_log_probability(q_value, target_log)
        target = categorical_td_target(
            selected,
            reward,
            terminated,
            temperature_log_probability,
            bootstrap_discount=0.9**3,
            value_min=-5.0,
            value_max=5.0,
        )
        return categorical_cross_entropy(target, predicted_log)

    value = torch.compile(loss)(q, target_log_probability, predicted_log_probability)
    assert value.shape == ()
    assert bool(torch.isfinite(value))


def test_update_helpers_reject_invalid_shapes_and_values():
    with pytest.raises(ValueError, match="q must have shape"):
        select_min_q_log_probability(torch.zeros(3, 2), torch.zeros(3, 2, 5))
    with pytest.raises(ValueError, match="reward has shape"):
        categorical_td_target(
            torch.zeros(2, 3),
            torch.zeros(3),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2),
            bootstrap_discount=0.9,
            value_min=-1.0,
            value_max=1.0,
        )
    with pytest.raises(ValueError, match="target_probability"):
        categorical_cross_entropy(torch.zeros(3, 2), torch.zeros(2, 2, 2))
    with pytest.raises(ValueError, match="action/replay shapes"):
        actor_loss(
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2, 1),
            torch.zeros(2, 2),
            torch.tensor(0.1),
            behavior_cloning_coefficient=0.0,
        )
    with pytest.raises(ValueError, match="one scalar"):
        temperature_loss(torch.zeros(2), torch.zeros(2), 0.0)
    with pytest.raises(ValueError, match="tau"):
        ema_update_([torch.zeros(1)], [torch.ones(1)], 0.0)


# ---------------------------------------------------------------------------------------------
# Folded from test_update_parity.py: parity against the JAX-generated npz reference.
# ---------------------------------------------------------------------------------------------

REFERENCE_PATH = Path(os.environ.get("FLASH_SAC_UPDATE_REFERENCE", "/tmp/flash_sac_update_ref.npz"))
REFERENCE_VALUE_MIN = -5.0
REFERENCE_VALUE_MAX = 5.0
RTOL = 1e-4
ATOL = 1e-5
# (warmup_fraction, decay_fraction) matching the JAX OptimizationConfig defaults and the custom test configuration.
_FRACTIONS = {"default": (1.0e-6, 1.0), "custom": (0.1, 0.8)}


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    assert REFERENCE_PATH.exists(), (
        f"missing JAX reference {REFERENCE_PATH}; run tests/training/flash_sac_xpu/generate_update_reference.py"
    )
    with np.load(REFERENCE_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _reference_device(name: str) -> torch.device:
    if name == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(name)


def _reference_tensor(reference: dict[str, np.ndarray], key: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(reference[key])).to(device)


def _assert_reference_close(actual: torch.Tensor, expected: np.ndarray, name: str) -> None:
    actual_np = actual.detach().float().cpu().numpy()
    np.testing.assert_allclose(actual_np, expected, rtol=RTOL, atol=ATOL, err_msg=name)


@pytest.mark.parametrize("device_name", DEVICES)
def test_select_min_q_matches_jax(reference, device_name):
    device = _reference_device(device_name)
    out = select_min_q_log_probability(
        _reference_tensor(reference, "select__q", device),
        _reference_tensor(reference, "select__log_probability", device),
    )
    _assert_reference_close(out, reference["select__out"], "select_min_q")


@pytest.mark.parametrize("device_name", DEVICES)
def test_categorical_td_target_matches_jax(reference, device_name):
    device = _reference_device(device_name)
    out = categorical_td_target(
        _reference_tensor(reference, "td__target_log_probability", device),
        _reference_tensor(reference, "td__reward", device),
        _reference_tensor(reference, "td__terminated", device),
        _reference_tensor(reference, "td__temperature_log_probability", device),
        bootstrap_discount=float(reference["td__bootstrap_discount"]),
        value_min=REFERENCE_VALUE_MIN,
        value_max=REFERENCE_VALUE_MAX,
    )
    _assert_reference_close(out, reference["td__out"], "categorical_td_target")


@pytest.mark.parametrize("device_name", DEVICES)
def test_categorical_cross_entropy_matches_jax(reference, device_name):
    device = _reference_device(device_name)
    out = categorical_cross_entropy(
        _reference_tensor(reference, "td__out", device),
        _reference_tensor(reference, "ce__predicted_log_probability", device),
    )
    _assert_reference_close(out, reference["ce__out"], "categorical_cross_entropy")


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("label", ["bc0", "bc5"])
def test_actor_loss_matches_jax(reference, device_name, label):
    device = _reference_device(device_name)
    coefficient = 0.0 if label == "bc0" else 0.5
    out = actor_loss(
        _reference_tensor(reference, "actor__log_probability", device),
        _reference_tensor(reference, "actor__minimum_q", device),
        _reference_tensor(reference, "actor__action", device),
        _reference_tensor(reference, "actor__replay_action", device),
        _reference_tensor(reference, "actor__temperature", device),
        behavior_cloning_coefficient=coefficient,
    )
    _assert_reference_close(out.loss, reference[f"actor__{label}__loss"], f"actor_loss {label} loss")
    _assert_reference_close(out.entropy, reference[f"actor__{label}__entropy"], f"actor_loss {label} entropy")
    _assert_reference_close(
        out.mean_action, reference[f"actor__{label}__mean_action"], f"actor_loss {label} mean_action"
    )
    _assert_reference_close(
        out.behavior_cloning_loss,
        reference[f"actor__{label}__behavior_cloning_loss"],
        f"actor_loss {label} behavior_cloning_loss",
    )


@pytest.mark.parametrize("device_name", DEVICES)
def test_temperature_loss_matches_jax(reference, device_name):
    device = _reference_device(device_name)
    out = temperature_loss(
        _reference_tensor(reference, "temp__log_temperature", device),
        _reference_tensor(reference, "temp__entropy", device),
        float(reference["temp__target_entropy"]),
    )
    _assert_reference_close(out.loss, reference["temp__loss"], "temperature_loss")
    _assert_reference_close(out.value, reference["temp__value"], "temperature_value")


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("label", ["default", "custom"])
def test_learning_rate_matches_jax(reference, device_name, label):
    device = _reference_device(device_name)
    warmup_steps, decay_steps = schedule_steps(1000, *_FRACTIONS[label])
    assert warmup_steps == int(reference[f"lr__{label}__warmup_steps"])
    assert decay_steps == int(reference[f"lr__{label}__decay_steps"])
    out = learning_rate(
        torch.from_numpy(reference["lr__steps"]).to(device),
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        initial=float(reference[f"lr__{label}__initial"]),
        peak=float(reference[f"lr__{label}__peak"]),
        end=float(reference[f"lr__{label}__end"]),
    )
    _assert_reference_close(out, reference[f"lr__{label}__out"], f"learning_rate {label}")


@pytest.mark.parametrize("device_name", DEVICES)
def test_ema_update_matches_jax(reference, device_name):
    device = _reference_device(device_name)
    targets = [_reference_tensor(reference, f"ema__target__{name}", device) for name in ("a", "b")]
    sources = [_reference_tensor(reference, f"ema__source__{name}", device) for name in ("a", "b")]
    ema_update_(targets, sources, float(reference["ema__tau"]))
    for target, name in zip(targets, ("a", "b"), strict=True):
        _assert_reference_close(target, reference[f"ema__out__{name}"], f"ema {name}")


def test_loss_scale_trajectory_matches_jax(reference):
    # Growth interval and factors are the values used by generate_update_reference.py.
    state = create_loss_scale(1024.0, enabled=True)
    scales, finite_steps = [], []
    for flag in reference["scale__finite"]:
        state = update_loss_scale(
            state,
            bool(flag),
            growth_interval=3,
            growth_factor=2.0,
            backoff_factor=0.5,
            enabled=True,
        )
        scales.append(state.scale)
        finite_steps.append(state.finite_steps)
    np.testing.assert_array_equal(np.asarray(scales, dtype=np.float32), reference["scale__scale"])
    np.testing.assert_array_equal(np.asarray(finite_steps, dtype=np.int32), reference["scale__finite_steps"])


def test_actor_and_temperature_losses_stop_gradients_to_their_detached_inputs():
    temperature = torch.tensor(0.01, requires_grad=True)
    log_probability = torch.zeros(4, requires_grad=True)
    minimum_q = torch.ones(4, requires_grad=True)
    action = torch.zeros(4, 2, requires_grad=True)
    replay_action = torch.zeros(4, 2)
    loss = actor_loss(
        log_probability,
        minimum_q,
        action,
        replay_action,
        temperature,
        behavior_cloning_coefficient=0.5,
    ).loss
    loss.backward()
    assert temperature.grad is None, "actor loss must stop gradients through the temperature"

    log_temperature = torch.zeros(1, requires_grad=True)
    entropy = torch.ones(1, requires_grad=True)
    temperature_loss(log_temperature, entropy, target_entropy=-2.0).loss.backward()
    assert entropy.grad is None, "temperature loss must stop gradients through the entropy"
    assert log_temperature.grad is not None
