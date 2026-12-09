# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for torch FlashSAC adaptive reward scaling, mirroring the JAX reward-normalization tests."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

_ORACLE_PATH = Path(__file__).parent.parent / "flash_sac" / "fixtures" / "reward_normalization_oracle.json"


@pytest.fixture(params=["cpu", "xpu"])
def device(request) -> torch.device:
    if request.param == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(request.param)


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _state_leaves(state):
    return [
        state.discounted_return,
        state.maximum_absolute_return,
        state.moments.mean,
        state.moments.variance,
        state.moments.count,
    ]


@pytest.mark.parametrize("compiled", [False, True])
def test_reward_normalizer_matches_frozen_upstream_torch_oracle(compiled, device):
    from flash_chord.training.flash_sac_xpu.reward_normalization import (
        create_reward_normalizer,
        normalize_rewards,
        update_reward_normalizer,
    )

    oracle = json.loads(_ORACLE_PATH.read_text())
    assert oracle["upstream_commit"] == "87edc9061150ae9e962dd84e6544e27a1554b3ab"

    def update(state, reward, terminated, truncated):
        return update_reward_normalizer(
            state,
            reward,
            terminated,
            truncated,
            discount=oracle["discount"],
            moments_epsilon=1.0e-4,
        )

    def normalize(state, rewards):
        return normalize_rewards(state, rewards, bound=oracle["bound"], epsilon=1.0e-8)

    update = torch.compile(update) if compiled else update
    normalize = torch.compile(normalize) if compiled else normalize
    state = create_reward_normalizer(4, device)
    probe = torch.tensor(oracle["probe"], dtype=torch.float32, device=device)
    for transition, expected in zip(oracle["transitions"], oracle["states"], strict=True):
        state = update(
            state,
            torch.tensor(transition["reward"], dtype=torch.float32, device=device),
            torch.tensor(transition["terminated"], dtype=torch.bool, device=device),
            torch.tensor(transition["truncated"], dtype=torch.bool, device=device),
        )
        np.testing.assert_allclose(_np(state.discounted_return), expected["discounted_return"], rtol=1.0e-6)
        assert float(state.maximum_absolute_return) == pytest.approx(expected["maximum_absolute_return"][0])
        assert float(state.moments.mean) == pytest.approx(expected["mean"][0], rel=1.0e-6)
        assert float(state.moments.variance) == pytest.approx(expected["variance"][0], rel=1.0e-6)
        assert float(state.moments.count) == pytest.approx(expected["count"])
        np.testing.assert_allclose(_np(normalize(state, probe)), expected["normalized_probe"], rtol=1.0e-6)


def test_running_moment_merge_uses_biased_variance_and_repeated_epsilon(device):
    from flash_chord.training.flash_sac_xpu.reward_normalization import RunningMomentsState, update_running_moments

    state = RunningMomentsState(
        mean=torch.tensor(2.0, dtype=torch.float32, device=device),
        variance=torch.tensor(3.0, dtype=torch.float32, device=device),
        count=torch.tensor(5.0, dtype=torch.float32, device=device),
    )
    samples = torch.tensor([1.0, 4.0, 7.0], dtype=torch.float32, device=device)
    result = update_running_moments(state, samples, epsilon=1.0e-4)

    sample_mean = np.mean([1.0, 4.0, 7.0])
    sample_variance = np.var([1.0, 4.0, 7.0])
    total_count = 8.0
    ratio = 3.0 / total_count
    delta = sample_mean - 2.0
    expected_variance = (3.0 * (5.0 + 1.0e-4) + sample_variance * 3.0 + delta**2 * 5.0 * ratio) / total_count
    assert float(result.mean) == pytest.approx(2.0 + delta * ratio)
    assert float(result.variance) == pytest.approx(expected_variance)
    assert float(result.count) == 8.0


def test_denominator_uses_larger_variance_or_lifetime_bound_without_clipping(device):
    from flash_chord.training.flash_sac_xpu.reward_normalization import (
        RewardNormalizerState,
        RunningMomentsState,
        normalize_rewards,
        reward_scale_denominator,
    )

    def state(maximum):
        return RewardNormalizerState(
            discounted_return=torch.zeros((2,), dtype=torch.float32, device=device),
            maximum_absolute_return=torch.tensor(maximum, dtype=torch.float32, device=device),
            moments=RunningMomentsState(
                mean=torch.tensor(0.0, dtype=torch.float32, device=device),
                variance=torch.tensor(4.0, dtype=torch.float32, device=device),
                count=torch.tensor(2.0, dtype=torch.float32, device=device),
            ),
        )

    assert float(reward_scale_denominator(state(5.0), bound=5.0)) == pytest.approx(2.0)
    assert float(reward_scale_denominator(state(20.0), bound=5.0)) == pytest.approx(4.0)
    normalized = normalize_rewards(state(20.0), torch.tensor([100.0], dtype=torch.float32, device=device), bound=5.0)
    assert float(normalized[0]) == 25.0


def test_current_weight_relabel_and_normalization_compose_in_one_jit(device):
    from flash_chord.training.flash_sac_xpu.replay import ReplayBatch, relabel_rewards
    from flash_chord.training.flash_sac_xpu.reward_normalization import (
        RewardNormalizerState,
        RunningMomentsState,
        normalize_rewards,
    )

    batch = ReplayBatch(
        observation=torch.zeros((2, 1), dtype=torch.float32, device=device),
        action=torch.zeros((2, 1), dtype=torch.float32, device=device),
        discounted_objective_terms=torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device),
        terminated=torch.zeros((2,), dtype=torch.bool, device=device),
        truncated=torch.zeros((2,), dtype=torch.bool, device=device),
        next_observation=torch.zeros((2, 1), dtype=torch.float32, device=device),
        critic_context=torch.zeros((2, 3), dtype=torch.float32, device=device),
        next_critic_context=torch.zeros((2, 3), dtype=torch.float32, device=device),
    )
    normalizer = RewardNormalizerState(
        discounted_return=torch.zeros((2,), dtype=torch.float32, device=device),
        maximum_absolute_return=torch.tensor(0.0, dtype=torch.float32, device=device),
        moments=RunningMomentsState(
            mean=torch.tensor(0.0, dtype=torch.float32, device=device),
            variance=torch.tensor(4.0, dtype=torch.float32, device=device),
            count=torch.tensor(2.0, dtype=torch.float32, device=device),
        ),
    )

    @torch.compile
    def relabel_and_normalize(replay_batch, weights, state):
        rewards = relabel_rewards(replay_batch, weights, 0.05)
        return normalize_rewards(state, rewards, bound=5.0)

    first = relabel_and_normalize(batch, torch.tensor([2.0, -1.0], dtype=torch.float32, device=device), normalizer)
    second = relabel_and_normalize(batch, torch.tensor([1.0, 1.0], dtype=torch.float32, device=device), normalizer)
    np.testing.assert_allclose(_np(first), [0.0, 0.05])
    np.testing.assert_allclose(_np(second), [0.075, 0.175])


def test_reward_normalizer_state_is_checkpointable(tmp_path, device):
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file

    from flash_chord.training.flash_sac_xpu.reward_normalization import (
        create_reward_normalizer,
        update_reward_normalizer,
    )

    state = update_reward_normalizer(
        create_reward_normalizer(2, device),
        torch.tensor([1.0, -2.0], dtype=torch.float32, device=device),
        torch.tensor([False, True], dtype=torch.bool, device=device),
        torch.tensor([False, False], dtype=torch.bool, device=device),
        discount=0.99,
    )
    leaves = _state_leaves(state)
    path = tmp_path / "normalizer.safetensors"
    save_file({f"leaf_{index}": leaf.detach().cpu().contiguous() for index, leaf in enumerate(leaves)}, str(path))
    restored = load_file(str(path), device=str(device))

    for index, expected in enumerate(leaves):
        np.testing.assert_array_equal(_np(restored[f"leaf_{index}"]), _np(expected))


def test_reward_normalizer_validates_shapes_and_float32_state(device):
    from flash_chord.training.flash_sac_xpu.reward_normalization import (
        create_reward_normalizer,
        normalize_rewards,
        update_reward_normalizer,
    )

    state = create_reward_normalizer(2, device)
    assert all(leaf.dtype == torch.float32 for leaf in (state.discounted_return, state.maximum_absolute_return))
    with pytest.raises(ValueError, match="reward has shape"):
        update_reward_normalizer(
            state,
            torch.ones((3,), dtype=torch.float32, device=device),
            torch.zeros((2,), dtype=torch.bool, device=device),
            torch.zeros((2,), dtype=torch.bool, device=device),
            discount=0.99,
        )
    with pytest.raises(TypeError, match="rewards must be float32"):
        normalize_rewards(state, torch.ones((2,), dtype=torch.float16, device=device), bound=5.0)
