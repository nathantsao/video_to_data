# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint save, restore, and rejection tests for the torch FlashSAC learner on CPU and XPU.

Mirror of ``tests/training/flash_sac/test_flash_sac_checkpoint.py``. The torch checkpoint is a
single ``torch.save`` file loaded with ``weights_only=True``; it has no safetensors split, no
actor-only file, no ``checkpoint_kind``, no ``checkpoint_set_id``, and no load flags. Tests whose
JAX assertions depend on those concepts are re-targeted to the torch behavior; see the report.
"""

import dataclasses

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "xpu"])
def device(request) -> torch.device:
    if request.param == "xpu" and not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    return torch.device(request.param)


def _learner(device: torch.device, world_count=2, observation_storage_dtype="float32", capacity=8):
    from flash_chord.training.flash_sac.config import NetworkConfig, ReplayConfig, TrainingConfig
    from flash_chord.training.flash_sac_xpu.learner import FlashSACLearner

    torch.manual_seed(0)
    config = TrainingConfig(
        world_count=world_count,
        total_environment_steps=10 * world_count,
        updates_per_collection=1.0,
        mixed_precision=False,
        replay=ReplayConfig(
            capacity=capacity,
            minimum_size=2,
            batch_size=2,
            n_step=3,
            observation_storage_dtype=observation_storage_dtype,
        ),
        network=NetworkConfig(
            actor_blocks=1,
            actor_hidden_dim=8,
            critic_blocks=1,
            critic_hidden_dim=8,
            expansion=2,
            atom_count=11,
        ),
    )
    observation = torch.arange(world_count * 3, dtype=torch.float32, device=device).reshape(world_count, 3)
    context = torch.zeros((world_count, 3), dtype=torch.float32, device=device)
    return FlashSACLearner(
        config,
        observation,
        context,
        action_dim=2,
        objective_term_count=2,
        device=device,
    )


def _cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu()


def _assert_tensor_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual_cpu = _cpu(actual)
    expected_cpu = _cpu(expected)
    assert actual_cpu.dtype == expected_cpu.dtype
    assert tuple(actual_cpu.shape) == tuple(expected_cpu.shape)
    assert torch.equal(actual_cpu, expected_cpu)


def _mutate_training_state(learner, device: torch.device) -> None:
    """Move every checkpointed field away from its fresh-learner value."""
    from flash_chord.training.flash_sac_xpu.exploration import ExplorationState
    from flash_chord.training.flash_sac_xpu.reward_normalization import RunningMomentsState
    from flash_chord.training.flash_sac_xpu.update import LossScaleState

    with torch.no_grad():
        for module, shift in ((learner.actor, 0.25), (learner.critic, 0.5), (learner.target_critic, 0.75)):
            for tensor in module.state_dict().values():
                if tensor.is_floating_point():
                    tensor.add_(shift)
        learner.log_temperature.add_(0.125)
        for adam in (learner.actor_adam, learner.critic_adam, learner.temperature_adam):
            adam.count += 3
            for moment in adam.first_moment:
                moment.add_(0.1)
            for moment in adam.second_moment:
                moment.add_(0.2)

    learner.actor_schedule_step = 5
    learner.critic_schedule_step = 6
    learner.temperature_schedule_step = 7
    learner.loss_scale = LossScaleState(scale=2048.0, finite_steps=7)

    normalizer = learner.reward_normalizer
    learner.reward_normalizer = dataclasses.replace(
        normalizer,
        discounted_return=torch.tensor([3.0, 4.0], dtype=torch.float32, device=device),
        maximum_absolute_return=torch.tensor([5.0, 6.0], dtype=torch.float32, device=device),
        moments=RunningMomentsState(
            mean=torch.tensor([0.5, -0.5], dtype=torch.float32, device=device),
            variance=torch.tensor([1.5, 2.5], dtype=torch.float32, device=device),
            count=torch.tensor(2.0, dtype=torch.float32, device=device),
        ),
    )

    learner.exploration = ExplorationState(
        noise=learner.exploration.noise + 0.5,
        repeat_count=3,
        repeat_length=5,
    )
    learner.update_credit = np.float32(0.75)
    learner.environment_steps = 12
    learner.global_update_step = 9
    learner.generator.manual_seed(1234)
    torch.rand((4,), generator=learner.generator, device=device)


def _assert_training_state_equal(actual, expected) -> None:
    for name in ("actor", "critic", "target_critic"):
        actual_state = getattr(actual, name).state_dict()
        expected_state = getattr(expected, name).state_dict()
        assert actual_state.keys() == expected_state.keys()
        for key in expected_state:
            _assert_tensor_equal(actual_state[key], expected_state[key])

    _assert_tensor_equal(actual.log_temperature, expected.log_temperature)
    for name in ("actor_adam", "critic_adam", "temperature_adam"):
        actual_adam = getattr(actual, name)
        expected_adam = getattr(expected, name)
        assert actual_adam.count == expected_adam.count
        for actual_moment, expected_moment in zip(actual_adam.first_moment, expected_adam.first_moment, strict=True):
            _assert_tensor_equal(actual_moment, expected_moment)
        for actual_moment, expected_moment in zip(actual_adam.second_moment, expected_adam.second_moment, strict=True):
            _assert_tensor_equal(actual_moment, expected_moment)

    assert actual.actor_schedule_step == expected.actor_schedule_step
    assert actual.critic_schedule_step == expected.critic_schedule_step
    assert actual.temperature_schedule_step == expected.temperature_schedule_step
    assert actual.loss_scale.scale == expected.loss_scale.scale
    assert actual.loss_scale.finite_steps == expected.loss_scale.finite_steps

    _assert_tensor_equal(actual.reward_normalizer.discounted_return, expected.reward_normalizer.discounted_return)
    _assert_tensor_equal(
        actual.reward_normalizer.maximum_absolute_return,
        expected.reward_normalizer.maximum_absolute_return,
    )
    _assert_tensor_equal(actual.reward_normalizer.moments.mean, expected.reward_normalizer.moments.mean)
    _assert_tensor_equal(actual.reward_normalizer.moments.variance, expected.reward_normalizer.moments.variance)
    _assert_tensor_equal(actual.reward_normalizer.moments.count, expected.reward_normalizer.moments.count)

    _assert_tensor_equal(actual.exploration.noise, expected.exploration.noise)
    assert actual.exploration.repeat_count == expected.exploration.repeat_count
    assert actual.exploration.repeat_length == expected.exploration.repeat_length

    assert actual.update_credit == expected.update_credit
    assert actual.environment_steps == expected.environment_steps
    assert actual.global_update_step == expected.global_update_step
    _assert_tensor_equal(actual.generator.get_state(), expected.generator.get_state())


def _assert_replay_equal(actual, expected) -> None:
    for name, value in expected.replay.storage.items():
        _assert_tensor_equal(actual.replay.storage[name], value)
    for name, value in expected.replay.pending.items():
        _assert_tensor_equal(actual.replay.pending[name], value)
    assert actual.replay.size == expected.replay.size
    assert actual.replay.write_index == expected.replay.write_index


def test_policy_and_training_state_are_separate_and_restore_without_replay(device, tmp_path):
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    source = _learner(device)
    _mutate_training_state(source, device)
    metadata = {"environment_steps": 12, "algorithm": "flash_sac_xpu"}

    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata=metadata)

    restored = _learner(device)
    returned_metadata = load_learner_checkpoint(path, restored)

    assert returned_metadata == metadata
    _assert_training_state_equal(restored, source)


@pytest.mark.parametrize("observation_storage_dtype", ["float32", "float16"])
def test_optional_replay_is_separate_and_pending_is_flushed_on_restore(device, tmp_path, observation_storage_dtype):
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    expected_dtype = torch.float32 if observation_storage_dtype == "float32" else torch.float16
    source = _learner(device, observation_storage_dtype=observation_storage_dtype)
    _mutate_training_state(source, device)

    # Two committed entries and one in-flight pending start.
    source.replay.storage["observation"][0:2].fill_(10.0)
    source.replay.storage["observation"][1].fill_(20.0)
    source.replay.pending["observation"][0].fill_(30.0)
    source.replay.size = 2
    source.replay.write_index = 2
    source.replay.pending_size = 1
    source.replay.pending_write_index = 1

    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata={})

    restored = _learner(device, observation_storage_dtype=observation_storage_dtype)
    load_learner_checkpoint(path, restored)

    assert restored.replay.size == 2
    assert restored.replay.write_index == 2
    assert restored.replay.pending_size == 0
    assert restored.replay.pending_write_index == 0
    assert restored.replay.storage["observation"].dtype == expected_dtype
    assert restored.replay.pending["observation"].dtype == expected_dtype
    _assert_replay_equal(restored, source)
    assert float(_cpu(restored.replay.storage["observation"][1]).float().mean()) == pytest.approx(20.0)


def test_replay_restore_rejects_storage_dtype_mismatch(device, tmp_path):
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    source = _learner(device, observation_storage_dtype="float16")
    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata={})

    target = _learner(device, observation_storage_dtype="float32")
    with pytest.raises(ValueError, match=r"'observation_storage_dtype': 'float16'.*does not match the learner"):
        load_learner_checkpoint(path, target)
    assert target.replay.storage["observation"].dtype == torch.float32
    assert target.replay.size == 0


def test_checkpoint_kind_is_validated_before_restore(device, tmp_path):
    """Torch substitute for the JAX checkpoint-kind check: the format tag is validated before restore."""
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    source = _learner(device)
    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata={})

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["format"] = "jax_flash_sac_actor"
    torch.save(payload, path)

    target = _learner(device)
    target.replay.size = 1
    actor_before = {key: _cpu(value).clone() for key, value in target.actor.state_dict().items()}
    with pytest.raises(ValueError, match="checkpoint format"):
        load_learner_checkpoint(path, target)
    assert target.replay.size == 1
    for key, value in target.actor.state_dict().items():
        assert torch.equal(_cpu(value), actor_before[key])


def test_resume_restores_optimizer_scaler_and_reward_normalizer(device, tmp_path):
    """Torch substitute for the JAX resume-flags test: the torch API has no load flags, so the full state is restored."""
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    source = _learner(device)
    _mutate_training_state(source, device)
    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata={})

    restored = _learner(device)
    load_learner_checkpoint(path, restored)

    assert restored.actor_adam.count == source.actor_adam.count == 3
    assert restored.loss_scale.scale == 2048.0
    assert restored.loss_scale.finite_steps == 7
    assert restored.actor_schedule_step == 5
    _assert_tensor_equal(restored.reward_normalizer.discounted_return, source.reward_normalizer.discounted_return)
    _assert_tensor_equal(restored.reward_normalizer.moments.mean, source.reward_normalizer.moments.mean)
    _assert_training_state_equal(restored, source)


def test_resume_rejects_replay_spec_from_another_learner(device, tmp_path):
    """Torch substitute for the JAX checkpoint-set test: replay is in the same file, so a
    replay from a different buffer layout is rejected by its spec instead of a set id."""
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    source = _learner(device, capacity=8)
    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata={})

    target = _learner(device, capacity=4)
    with pytest.raises(ValueError, match="does not match the learner"):
        load_learner_checkpoint(path, target)
    assert target.replay.size == 0


def test_wrong_version_is_rejected_before_restore(device, tmp_path):
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint, save_learner_checkpoint

    source = _learner(device)
    path = tmp_path / "learner.pt"
    save_learner_checkpoint(path, source, metadata={})

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["version"] = 2
    torch.save(payload, path)

    target = _learner(device)
    target.replay.size = 1
    with pytest.raises(ValueError, match="checkpoint version 2 is not 1"):
        load_learner_checkpoint(path, target)
    assert target.replay.size == 1


def test_corrupted_file_is_rejected(device, tmp_path):
    from flash_chord.training.flash_sac_xpu.checkpoint import load_learner_checkpoint

    path = tmp_path / "learner.pt"
    path.write_bytes(b"this is not a torch checkpoint")

    target = _learner(device)
    # torch.load raises IndexError for bytes that are not a zip-based torch archive.
    with pytest.raises(IndexError):
        load_learner_checkpoint(path, target)
    assert target.replay.size == 0
