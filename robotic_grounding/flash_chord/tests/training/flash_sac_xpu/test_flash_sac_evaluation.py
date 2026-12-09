# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actor-only FlashSAC evaluation and checkpoint tests for the torch XPU learner on CPU and XPU.

Mirror of ``tests/training/flash_sac/test_flash_sac_evaluation.py``. Deviations from the JAX test:

- Devices are ``cpu`` and ``xpu``; ``xpu`` is skipped only when XPU is absent.
- The JAX ``state.replace(batch_stats=...)`` becomes a dict copy with the actor buffers shifted by
  0.25 (``running_mean`` and ``running_variance``).
- ``create_learner`` becomes ``FlashSACLearner`` directly, with an explicit device.
- ``save_learner_checkpoint`` writes one file, so the test passes that path directly instead of
  ``paths.policy``. The ``checkpoint_kind`` metadata is recorded at save time because the torch
  checkpoint has no separate policy file.
- No ``jax.jit``; the compiled path is a direct call. The PRNG key is a CPU generator state.
"""

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "xpu"])
def device(request) -> torch.device:
    if request.param == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(request.param)


def _config(world_count=1):
    from flash_chord.training.flash_sac.config import NetworkConfig, ReplayConfig, TrainingConfig

    return TrainingConfig(
        world_count=world_count,
        total_environment_steps=10 * world_count,
        updates_per_collection=1.0,
        mixed_precision=False,
        replay=ReplayConfig(capacity=8, minimum_size=2, batch_size=2, n_step=1),
        network=NetworkConfig(
            actor_blocks=1,
            actor_hidden_dim=8,
            critic_blocks=1,
            critic_hidden_dim=8,
            expansion=2,
            atom_count=11,
        ),
    )


def _cpu(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def test_evaluation_config_requires_a_checkpoint():
    from flash_chord.training.flash_sac_xpu.evaluation import EvaluationConfig

    assert EvaluationConfig("policy.pt").deterministic is True
    with pytest.raises(ValueError, match="must be specified"):
        EvaluationConfig("")


def test_evaluation_config_validates_reset_and_motion_overrides():
    from flash_chord.training.flash_sac_xpu.evaluation import EvaluationConfig

    assert EvaluationConfig("policy.pt", reset_mode="sampled_settled").reset_mode == "sampled_settled"
    with pytest.raises(ValueError, match="reset_mode"):
        EvaluationConfig("policy.pt", reset_mode="sampled")
    with pytest.raises(ValueError, match="motion_start_frame"):
        EvaluationConfig("policy.pt", motion_start_frame=-1)
    with pytest.raises(ValueError, match="motion_end_frame"):
        EvaluationConfig("policy.pt", motion_end_frame=-2)


@pytest.mark.parametrize("action_scale", [1.0, 10.0])
def test_compiled_deterministic_policy_matches_actor_mean_and_uses_batch_stats(device, action_scale):
    from flash_chord.training.flash_sac_xpu.evaluation import (
        _generator_state,
        compile_policy_action,
        create_actor_template,
    )
    from flash_chord.training.flash_sac_xpu.network import deterministic_action
    from torch.func import functional_call

    training = _config()
    actor, state = create_actor_template(training, observation_dim=3, action_dim=2, device=device)
    observation = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float32, device=device)
    key = _generator_state(4)
    compiled = compile_policy_action(actor, state, observation, key, deterministic=True, action_scale=action_scale)
    buffer_names = {name for name, _ in actor.named_buffers()}
    changed_state = {
        name: (value + 0.25 if name in buffer_names else value) for name, value in state.items()
    }
    actions = []
    for current_state in (state, changed_state):
        action, next_key = compiled(current_state, observation, key)
        expected = deterministic_action(
            functional_call(actor, current_state, (observation,), {"training": False}),
            action_scale=action_scale,
        )

        # XLA fusion can change float32 rounding relative to eager evaluation.
        # Apply the tolerance in normalized action units, independent of scaling.
        normalized = _cpu(action) / action_scale
        np.testing.assert_allclose(normalized, _cpu(expected) / action_scale, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_array_equal(_cpu(next_key), _cpu(key))
        assert tuple(action.shape) == (1, 2)
        assert np.isfinite(_cpu(action)).all()
        assert np.max(np.abs(_cpu(action))) <= action_scale
        actions.append(normalized)

    # The same compiled executable must consume the supplied running statistics.
    assert not np.allclose(actions[0], actions[1], rtol=1.0e-3, atol=1.0e-3)


def test_policy_checkpoint_loads_for_a_different_evaluation_world_count(device, tmp_path):
    from flash_chord.training.flash_sac_xpu.checkpoint import save_learner_checkpoint
    from flash_chord.training.flash_sac_xpu.evaluation import load_policy_for_inference
    from flash_chord.training.flash_sac_xpu.learner import FlashSACLearner

    training = _config(world_count=2)
    torch.manual_seed(0)
    learner = FlashSACLearner(
        training,
        torch.zeros((2, 3), dtype=torch.float32, device=device),
        torch.zeros((2, 3), dtype=torch.float32, device=device),
        action_dim=2,
        objective_term_count=2,
        device=device,
    )
    path = tmp_path / "policy.pt"
    save_learner_checkpoint(path, learner, metadata={"algorithm": "flash_sac", "checkpoint_kind": "policy"})
    observation = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device=device)
    state, policy_action, key, metadata = load_policy_for_inference(
        str(path),
        _config(world_count=1),
        observation,
        action_dim=2,
        deterministic=True,
        device=device,
    )
    action, _ = policy_action(state, observation, key)

    expected = learner.actor.state_dict()
    assert set(state) == set(expected)
    for name, expected_value in expected.items():
        np.testing.assert_array_equal(_cpu(state[name]), _cpu(expected_value))
    assert tuple(action.shape) == (1, 2)
    assert metadata["algorithm"] == "flash_sac"
    assert metadata["checkpoint_kind"] == "policy"


def test_compiled_stochastic_policy_advances_key_and_remains_bounded(device):
    from flash_chord.training.flash_sac_xpu.evaluation import (
        _generator_state,
        compile_policy_action,
        create_actor_template,
    )

    actor, state = create_actor_template(_config(), observation_dim=3, action_dim=2, device=device)
    observation = torch.zeros((1, 3), dtype=torch.float32, device=device)
    key = _generator_state(9)
    compiled = compile_policy_action(actor, state, observation, key, deterministic=False)
    first, next_key = compiled(state, observation, key)
    second, final_key = compiled(state, observation, next_key)

    assert not np.array_equal(_cpu(key), _cpu(next_key))
    assert not np.array_equal(_cpu(next_key), _cpu(final_key))
    assert not np.array_equal(_cpu(first), _cpu(second))
    assert np.max(np.abs(_cpu(first))) <= 1.0
    assert np.max(np.abs(_cpu(second))) <= 1.0
