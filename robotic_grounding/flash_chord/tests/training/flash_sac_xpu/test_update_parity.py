# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity of the torch FlashSAC update objectives with the JAX reference.

Fixtures are produced by ``generate_update_reference.py`` under the JAX environment. The path can
be overridden with ``FLASH_SAC_UPDATE_REFERENCE``. A missing fixture fails the test.
"""

from __future__ import annotations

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
    learning_rate,
    schedule_steps,
    select_min_q_log_probability,
    temperature_loss,
    update_loss_scale,
)

REFERENCE_PATH = Path(os.environ.get("FLASH_SAC_UPDATE_REFERENCE", "/tmp/flash_sac_update_ref.npz"))
DEVICES = ["cpu", "xpu"]
VALUE_MIN = -5.0
VALUE_MAX = 5.0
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


def _device(name: str) -> torch.device:
    if name == "xpu":
        assert torch.xpu.is_available(), "XPU device required for this parity test"
    return torch.device(name)


def _tensor(reference: dict[str, np.ndarray], key: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(reference[key])).to(device)


def _assert_close(actual: torch.Tensor, expected: np.ndarray, name: str) -> None:
    actual_np = actual.detach().float().cpu().numpy()
    np.testing.assert_allclose(actual_np, expected, rtol=RTOL, atol=ATOL, err_msg=name)


@pytest.mark.parametrize("device_name", DEVICES)
def test_select_min_q_matches_jax(reference, device_name):
    device = _device(device_name)
    out = select_min_q_log_probability(
        _tensor(reference, "select__q", device), _tensor(reference, "select__log_probability", device)
    )
    _assert_close(out, reference["select__out"], "select_min_q")


@pytest.mark.parametrize("device_name", DEVICES)
def test_categorical_td_target_matches_jax(reference, device_name):
    device = _device(device_name)
    out = categorical_td_target(
        _tensor(reference, "td__target_log_probability", device),
        _tensor(reference, "td__reward", device),
        _tensor(reference, "td__terminated", device),
        _tensor(reference, "td__temperature_log_probability", device),
        bootstrap_discount=float(reference["td__bootstrap_discount"]),
        value_min=VALUE_MIN,
        value_max=VALUE_MAX,
    )
    _assert_close(out, reference["td__out"], "categorical_td_target")


@pytest.mark.parametrize("device_name", DEVICES)
def test_categorical_cross_entropy_matches_jax(reference, device_name):
    device = _device(device_name)
    out = categorical_cross_entropy(
        _tensor(reference, "td__out", device), _tensor(reference, "ce__predicted_log_probability", device)
    )
    _assert_close(out, reference["ce__out"], "categorical_cross_entropy")


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("label", ["bc0", "bc5"])
def test_actor_loss_matches_jax(reference, device_name, label):
    device = _device(device_name)
    coefficient = 0.0 if label == "bc0" else 0.5
    out = actor_loss(
        _tensor(reference, "actor__log_probability", device),
        _tensor(reference, "actor__minimum_q", device),
        _tensor(reference, "actor__action", device),
        _tensor(reference, "actor__replay_action", device),
        _tensor(reference, "actor__temperature", device),
        behavior_cloning_coefficient=coefficient,
    )
    _assert_close(out.loss, reference[f"actor__{label}__loss"], f"actor_loss {label} loss")
    _assert_close(out.entropy, reference[f"actor__{label}__entropy"], f"actor_loss {label} entropy")
    _assert_close(out.mean_action, reference[f"actor__{label}__mean_action"], f"actor_loss {label} mean_action")
    _assert_close(
        out.behavior_cloning_loss,
        reference[f"actor__{label}__behavior_cloning_loss"],
        f"actor_loss {label} behavior_cloning_loss",
    )


@pytest.mark.parametrize("device_name", DEVICES)
def test_temperature_loss_matches_jax(reference, device_name):
    device = _device(device_name)
    out = temperature_loss(
        _tensor(reference, "temp__log_temperature", device),
        _tensor(reference, "temp__entropy", device),
        float(reference["temp__target_entropy"]),
    )
    _assert_close(out.loss, reference["temp__loss"], "temperature_loss")
    _assert_close(out.value, reference["temp__value"], "temperature_value")


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("label", ["default", "custom"])
def test_learning_rate_matches_jax(reference, device_name, label):
    device = _device(device_name)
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
    _assert_close(out, reference[f"lr__{label}__out"], f"learning_rate {label}")


@pytest.mark.parametrize("device_name", DEVICES)
def test_ema_update_matches_jax(reference, device_name):
    device = _device(device_name)
    targets = [_tensor(reference, f"ema__target__{name}", device) for name in ("a", "b")]
    sources = [_tensor(reference, f"ema__source__{name}", device) for name in ("a", "b")]
    ema_update_(targets, sources, float(reference["ema__tau"]))
    for target, name in zip(targets, ("a", "b"), strict=True):
        _assert_close(target, reference[f"ema__out__{name}"], f"ema {name}")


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
