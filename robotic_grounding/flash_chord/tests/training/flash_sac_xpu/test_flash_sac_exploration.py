# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for FlashSAC global zeta-repeated exploration on torch."""

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "xpu"])
def device(request) -> torch.device:
    if request.param == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(request.param)


def _np(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _tensor(values, device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device)


def _rng_state(generator: torch.Generator) -> torch.Tensor:
    return generator.get_state().detach().cpu().clone()


def _actor(device: torch.device, world_count=2):
    from flash_chord.training.flash_sac.config import NetworkConfig
    from flash_chord.training.flash_sac_xpu.network import Actor

    torch.manual_seed(0)
    actor = Actor(
        observation_dim=5,
        action_dim=2,
        config=NetworkConfig(
            actor_blocks=1,
            actor_hidden_dim=4,
            critic_blocks=1,
            critic_hidden_dim=4,
            atom_count=5,
        ),
    ).to(device)
    observation = torch.zeros((world_count, 5), dtype=torch.float32, device=device)
    return actor, observation


def test_truncated_zeta_cdf_matches_upstream_distribution(device):
    from flash_chord.training.flash_sac_xpu.exploration import truncated_zeta_cdf

    cdf = truncated_zeta_cdf(2.0, 16, device=device)
    lengths = np.arange(1, 17, dtype=np.float32)
    probability = lengths**-2
    probability /= probability.sum()
    np.testing.assert_allclose(_np(cdf), np.cumsum(probability), rtol=1.0e-6)
    assert float(cdf[-1]) == pytest.approx(1.0)
    expected_mean = torch.tensor(probability, device=device) * torch.tensor(lengths, device=device)
    assert float(expected_mean.sum()) == pytest.approx(2.133831786, rel=1.0e-6)


def test_repeat_length_uses_strict_first_true_and_upstream_all_false_fallback(device):
    from flash_chord.training.flash_sac_xpu.exploration import repeat_length_from_uniform

    cdf = _tensor([0.2, 0.5, 1.0], device)
    assert repeat_length_from_uniform(cdf, _tensor(0.0, device)) == 1
    assert repeat_length_from_uniform(cdf, _tensor(0.2, device)) == 2
    assert repeat_length_from_uniform(cdf, _tensor(0.5, device)) == 3
    assert repeat_length_from_uniform(cdf, _tensor(0.999, device)) == 3
    assert repeat_length_from_uniform(_tensor([0.1, 0.2], device), _tensor(0.9, device)) == 1


def test_noise_renewal_is_global_and_ignored_candidates_do_not_change_actions(device):
    from flash_chord.training.flash_sac_xpu.exploration import (
        apply_repeated_noise,
        create_exploration,
    )

    mean = torch.zeros((2, 2), dtype=torch.float32, device=device)
    standard_deviation = torch.ones((2, 2), dtype=torch.float32, device=device)
    first_noise = _tensor([[1.0, 2.0], [3.0, 4.0]], device)
    ignored_noise = torch.full((2, 2), 9.0, dtype=torch.float32, device=device)
    renewed_noise = _tensor([[-1.0, -2.0], [-3.0, -4.0]], device)

    first_action, state = apply_repeated_noise(
        mean,
        standard_deviation,
        create_exploration(2, 2, device=device),
        first_noise,
        2,
        noise_scale=1.0,
    )
    np.testing.assert_allclose(_np(first_action), _np(torch.tanh(first_noise)))
    assert int(state.repeat_count) == 1
    assert int(state.repeat_length) == 2

    second_action, state = apply_repeated_noise(
        mean,
        standard_deviation,
        state,
        ignored_noise,
        4,
        noise_scale=1.0,
    )
    np.testing.assert_allclose(_np(second_action), _np(first_action))
    np.testing.assert_array_equal(_np(state.noise), _np(first_noise))
    assert int(state.repeat_count) == 2
    assert int(state.repeat_length) == 2

    third_action, state = apply_repeated_noise(
        mean,
        standard_deviation,
        state,
        renewed_noise,
        3,
        noise_scale=1.0,
    )
    np.testing.assert_allclose(_np(third_action), _np(torch.tanh(renewed_noise)))
    np.testing.assert_array_equal(_np(state.noise), _np(renewed_noise))
    assert int(state.repeat_count) == 1
    assert int(state.repeat_length) == 3


def test_identity_exploration_does_not_squash_raw_actions(device):
    from flash_chord.training.flash_sac_xpu.exploration import apply_repeated_noise, create_exploration

    mean = _tensor([[2.0, -3.0]], device)
    noise = _tensor([[1.0, -1.0]], device)
    action, _ = apply_repeated_noise(
        mean,
        torch.ones_like(mean),
        create_exploration(1, 2, device=device),
        noise,
        1,
        noise_scale=1.0,
        action_transform="identity",
        action_scale=1.0,
    )

    np.testing.assert_array_equal(_np(action), [[3.0, -4.0]])


def test_stochastic_collection_inference_advances_generator_and_keeps_repeat_state(device):
    from flash_chord.training.flash_sac_xpu.exploration import (
        ExplorationState,
        collection_action,
        truncated_zeta_cdf,
    )

    actor, observation = _actor(device)
    cdf = truncated_zeta_cdf(2.0, 16, device=device)
    state = ExplorationState(
        noise=torch.full((2, 2), 0.25, dtype=torch.float32, device=device),
        repeat_count=1,
        repeat_length=16,
    )
    generator = torch.Generator(device=device).manual_seed(7)

    initial_rng = _rng_state(generator)
    first_action, first_state = collection_action(
        actor, observation, state, cdf, stochastic=True, generator=generator
    )
    first_rng = _rng_state(generator)
    second_action, second_state = collection_action(
        actor, observation, first_state, cdf, stochastic=True, generator=generator
    )
    second_rng = _rng_state(generator)

    assert not torch.equal(first_rng, initial_rng)
    assert not torch.equal(second_rng, first_rng)
    np.testing.assert_array_equal(_np(first_state.noise), _np(state.noise))
    np.testing.assert_array_equal(_np(second_state.noise), _np(state.noise))
    assert int(first_state.repeat_count) == 2
    assert int(second_state.repeat_count) == 3
    np.testing.assert_allclose(_np(first_action), _np(second_action), rtol=1.0e-6)


def test_deterministic_collection_inference_preserves_generator_and_exploration_state(device):
    from flash_chord.training.flash_sac_xpu.exploration import (
        collection_action,
        create_exploration,
        truncated_zeta_cdf,
    )
    from flash_chord.training.flash_sac_xpu.network import deterministic_action

    actor, observation = _actor(device)
    state = create_exploration(2, 2, device=device)
    generator = torch.Generator(device=device).manual_seed(11)
    initial_rng = _rng_state(generator)
    cdf = truncated_zeta_cdf(2.0, 16, device=device)

    action, next_state = collection_action(
        actor, observation, state, cdf, stochastic=False, generator=generator
    )
    expected = deterministic_action(actor(observation, training=False))
    np.testing.assert_allclose(_np(action), _np(expected))
    np.testing.assert_array_equal(_np(next_state.noise), _np(state.noise))
    assert next_state.repeat_count == state.repeat_count
    assert next_state.repeat_length == state.repeat_length
    assert torch.equal(_rng_state(generator), initial_rng)


def test_exploration_configuration_and_shape_validation(device):
    from flash_chord.training.flash_sac_xpu.exploration import (
        apply_repeated_noise,
        create_exploration,
        truncated_zeta_cdf,
    )

    with pytest.raises(ValueError, match="must be positive"):
        create_exploration(0, 2, device=device)
    with pytest.raises(ValueError, match="exponent"):
        truncated_zeta_cdf(0.0, 16, device=device)
    with pytest.raises(ValueError, match="candidate_noise has shape"):
        apply_repeated_noise(
            torch.zeros((2, 2), dtype=torch.float32, device=device),
            torch.ones((2, 2), dtype=torch.float32, device=device),
            create_exploration(2, 2, device=device),
            torch.zeros((2, 3), dtype=torch.float32, device=device),
            1,
            noise_scale=1.0,
        )
