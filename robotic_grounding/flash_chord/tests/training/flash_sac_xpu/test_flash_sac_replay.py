# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic tests for torch FlashSAC replay, mirroring the JAX replay tests.

Also folds in the JAX-reference parity checks for replay, exploration, and reward normalization.
"""

from __future__ import annotations

from dataclasses import fields, replace
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from flash_chord.training.flash_sac_xpu.exploration import (
    apply_repeated_noise,
    create_exploration,
    repeat_length_from_uniform,
    truncated_zeta_cdf,
)
from flash_chord.training.flash_sac_xpu.replay import (
    ReplayInsert,
    ReplaySpec,
    ReplayState,
    can_sample,
    clear_replay,
    create_replay,
    flush_pending,
    gather_replay,
    insert_replay,
    relabel_rewards,
    sample_replay,
)
from flash_chord.training.flash_sac_xpu.reward_normalization import (
    create_reward_normalizer,
    normalize_rewards,
    reward_scale_denominator,
    update_reward_normalizer,
)

_ORACLE_PATH = Path(__file__).parent.parent / "flash_sac" / "fixtures" / "replay_oracle.json"
REFERENCE_PATH = Path(os.environ.get("FLASH_SAC_BUFFER_REFERENCE", "/tmp/flash_sac_buffer_ref.npz"))
_XPU_AVAILABLE = torch.xpu.is_available()
DEVICES = [
    "cpu",
    pytest.param("xpu", marks=pytest.mark.skipif(not _XPU_AVAILABLE, reason="XPU device not available")),
]
RTOL = 1e-4
ATOL = 1e-5

WORLD = 2
OBSERVATION_DIM = 3
ACTION_DIM = 2
OBJECTIVE_TERMS = 3
CONTEXT_DIM = 2
CAPACITY = 16
STEPS = 20
EXPLORATION_WORLD = 4
EXPLORATION_STEPS = 12
REWARD_WORLD = 4
REWARD_STEPS = 30

_STORAGE_FIELDS = (
    "observation",
    "action",
    "discounted_objective_terms",
    "terminated",
    "truncated",
    "next_observation",
    "critic_context",
    "next_critic_context",
)


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    assert REFERENCE_PATH.exists(), (
        f"missing JAX reference {REFERENCE_PATH}; run tests/training/flash_sac_xpu/generate_buffer_reference.py"
    )
    with np.load(REFERENCE_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _device(name: str) -> torch.device:
    return torch.device(name)


def _np(value: torch.Tensor | np.ndarray | int) -> np.ndarray:
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _tensor(reference: dict[str, np.ndarray], key: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.array(reference[key])).to(device)


def _assert_close(actual: torch.Tensor | np.ndarray | int, expected: np.ndarray, name: str) -> None:
    np.testing.assert_allclose(_np(actual), expected, rtol=RTOL, atol=ATOL, err_msg=name)


def _assert_exact(actual: torch.Tensor | np.ndarray | int, expected: np.ndarray, name: str) -> None:
    np.testing.assert_array_equal(_np(actual), expected, err_msg=name)


def _spec(**overrides):
    values = {
        "capacity": 32,
        "minimum_size": 7,
        "batch_size": 7,
        "n_step": 3,
        "discount": 0.9,
        "world_count": 7,
        "observation_dim": 1,
        "action_dim": 1,
        "objective_term_count": 2,
        "critic_context_dim": 3,
    }
    values.update(overrides)
    return ReplaySpec(**values)


def _oracle_transition(step, device):
    rewards = (
        [1, 1, 1, 1, 1, 1, 1],
        [2, 101, 2, 2, 104, 2, 2],
        [3, 201, 202, 3, 204, 205, 3],
    )
    terminated = (
        [False, True, False, False, False, False, False],
        [False, False, True, False, False, False, False],
        [False, False, False, True, False, False, False],
    )
    truncated = (
        [False, False, False, False, True, False, False],
        [False, False, False, False, False, True, False],
        [False, False, False, False, False, False, True],
    )
    world = torch.arange(7, dtype=torch.float32, device=device)
    reward = torch.tensor(rewards[step], dtype=torch.float32, device=device)
    observation = (world + 100.0 * step)[:, None]
    next_observation = (world + 10.0 + 10.0 * step)[:, None]
    context_offsets = torch.tensor([0.0, 0.1, 0.2], dtype=torch.float32, device=device)
    return ReplayInsert(
        observation=observation,
        action=(world + 10.0 * step)[:, None],
        objective_terms=torch.stack((reward, -0.5 * reward), dim=-1),
        terminated=torch.tensor(terminated[step], dtype=torch.bool, device=device),
        truncated=torch.tensor(truncated[step], dtype=torch.bool, device=device),
        next_observation=next_observation,
        critic_context=observation + context_offsets,
        next_critic_context=next_observation + context_offsets,
    )


def _scalar_transition(device, observation, action, term, terminated=False, truncated=False, next_observation=None):
    if next_observation is None:
        next_observation = observation + 1
    observation_array = torch.tensor([[observation]], dtype=torch.float32, device=device)
    next_observation_array = torch.tensor([[next_observation]], dtype=torch.float32, device=device)
    context_offsets = torch.tensor([0.0, 0.1, 0.2], dtype=torch.float32, device=device)
    return ReplayInsert(
        observation=observation_array,
        action=torch.tensor([[action]], dtype=torch.float32, device=device),
        objective_terms=torch.tensor([[term]], dtype=torch.float32, device=device),
        terminated=torch.tensor([terminated], dtype=torch.bool, device=device),
        truncated=torch.tensor([truncated], dtype=torch.bool, device=device),
        next_observation=next_observation_array,
        critic_context=observation_array + context_offsets,
        next_critic_context=next_observation_array + context_offsets,
    )


def _concat_transitions(first: ReplayInsert, second: ReplayInsert) -> ReplayInsert:
    return ReplayInsert(
        **{
            field.name: torch.cat((getattr(first, field.name), getattr(second, field.name)), dim=0)
            for field in fields(ReplayInsert)
        }
    )


def _replay_spec(n_step: int) -> ReplaySpec:
    return ReplaySpec(
        capacity=CAPACITY,
        minimum_size=4,
        batch_size=4,
        n_step=n_step,
        discount=0.99,
        world_count=WORLD,
        observation_dim=OBSERVATION_DIM,
        action_dim=ACTION_DIM,
        objective_term_count=OBJECTIVE_TERMS,
        critic_context_dim=CONTEXT_DIM,
    )


def _run_replay(reference: dict[str, np.ndarray], prefix: str, n_step: int, device: torch.device):
    inputs = {
        name: torch.from_numpy(np.array(reference[f"{prefix}__input__{name}"])).to(device)
        for name in (
            "observation",
            "action",
            "objective",
            "terminated",
            "truncated",
            "next_observation",
            "critic_context",
            "next_critic_context",
        )
    }
    state = create_replay(_replay_spec(n_step), device)
    for step in range(STEPS):
        state = insert_replay(
            state,
            ReplayInsert(
                observation=inputs["observation"][step],
                action=inputs["action"][step],
                objective_terms=inputs["objective"][step],
                terminated=inputs["terminated"][step],
                truncated=inputs["truncated"][step],
                next_observation=inputs["next_observation"][step],
                critic_context=inputs["critic_context"][step],
                next_critic_context=inputs["next_critic_context"][step],
            ),
        )
    return state


@pytest.mark.parametrize("device_name", DEVICES)
def test_mixer_memory_accounting_and_allocation_shapes_are_exact(device_name):
    from flash_chord.training.flash_sac_xpu.replay import replay_memory

    mixer_1024 = _spec(
        capacity=1_000_000,
        minimum_size=100_000,
        batch_size=2_048,
        world_count=1_024,
        observation_dim=722,
        action_dim=56,
        objective_term_count=9,
    )
    memory = replay_memory(mixer_1024)
    assert memory.bytes_per_transition == 6_062
    assert memory.ring_bytes == 6_062_000_000
    assert memory.pending_bytes == 12_414_976
    assert memory.counter_bytes == 16
    assert memory.sampled_batch_bytes == 12_414_976
    assert memory.total_bytes == 6_074_414_992
    assert replay_memory(_spec(**{**mixer_1024.__dict__, "world_count": 4_096})).total_bytes == 6_111_659_920

    state = create_replay(_spec(capacity=8, minimum_size=2, batch_size=2, world_count=2), _device(device_name))
    assert state.storage["observation"].shape == (8, 1)
    assert state.storage["critic_context"].shape == (8, 3)
    assert state.storage["terminated"].dtype == torch.bool
    assert state.pending["observation"].shape == (2, 2, 1)
    assert int(state.size) == 0
    assert int(state.pending_size) == 0


@pytest.mark.parametrize("device_name", DEVICES)
def test_float16_observation_storage_fits_ten_million_dexmate_transitions_and_samples_float32(device_name):
    from flash_chord.training.flash_sac_xpu.replay import replay_memory

    device = _device(device_name)
    dexmate_2048 = _spec(
        capacity=10_000_000,
        minimum_size=409_600,
        batch_size=2_048,
        world_count=2_048,
        observation_dim=778,
        action_dim=58,
        objective_term_count=9,
        critic_context_dim=4,
        observation_storage_dtype="float16",
    )
    memory = replay_memory(dexmate_2048)
    assert memory.bytes_per_transition == 3_414
    assert memory.ring_bytes == 34_140_000_000
    assert memory.pending_bytes == 13_983_744
    assert memory.counter_bytes == 16
    assert memory.sampled_batch_bytes == 13_365_248
    assert memory.total_bytes == 34_153_983_760

    state = create_replay(
        _spec(
            capacity=8,
            minimum_size=1,
            batch_size=1,
            n_step=1,
            world_count=1,
            objective_term_count=1,
            observation_storage_dtype="float16",
        ),
        device,
    )
    assert state.storage["observation"].dtype == torch.float16
    assert state.storage["next_observation"].dtype == torch.float16
    assert state.storage["action"].dtype == torch.float32
    assert state.storage["objective_terms"].dtype == torch.float32
    assert state.storage["critic_context"].dtype == torch.float32
    assert state.pending["observation"].dtype == torch.float16

    state = insert_replay(state, _scalar_transition(device, 1.234567, 2.345678, 3.456789))
    batch = gather_replay(state, torch.tensor([0], dtype=torch.int32, device=device))
    assert batch.observation.dtype == torch.float32
    assert batch.next_observation.dtype == torch.float32
    assert float(batch.observation[0, 0]) == float(torch.tensor(1.234567, dtype=torch.float16))
    assert float(batch.action[0, 0]) == pytest.approx(2.345678)
    assert float(batch.discounted_objective_terms[0, 0]) == pytest.approx(3.456789)


@pytest.mark.parametrize("device_name", DEVICES)
def test_capacity_dominant_observation_leaves_allocate_before_smaller_payloads(monkeypatch, device_name):
    from flash_chord.training.flash_sac_xpu import replay

    allocation_shapes = []
    zeros = replay.torch.zeros

    def record_zeros(shape, *args, **kwargs):
        allocation_shapes.append(tuple(shape))
        return zeros(shape, *args, **kwargs)

    monkeypatch.setattr(replay.torch, "zeros", record_zeros)
    replay.create_replay(
        _spec(
            capacity=8,
            minimum_size=1,
            batch_size=1,
            world_count=1,
            observation_dim=3,
            action_dim=2,
            objective_term_count=1,
            observation_storage_dtype="float16",
        ),
        _device(device_name),
    )

    assert allocation_shapes[:2] == [(8, 3), (8, 3)]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"capacity": 0}, "capacity must be positive"),
        ({"capacity": 6, "minimum_size": 6, "batch_size": 6}, "at least one"),
        ({"discount": 0.0}, "discount"),
        ({"observation_dim": 0}, "dimensions"),
        ({"observation_storage_dtype": "bfloat16"}, "observation_storage_dtype"),
    ],
)
def test_replay_spec_rejects_invalid_layouts(overrides, match):
    with pytest.raises(ValueError, match=match):
        _spec(**overrides)


@pytest.mark.parametrize("observation_storage_dtype", ["float32", "float16"])
@pytest.mark.parametrize("device_name", DEVICES)
def test_vector_n_step_matches_frozen_upstream_torch_oracle(observation_storage_dtype, device_name):
    device = _device(device_name)
    oracle = json.loads(_ORACLE_PATH.read_text())
    assert oracle["upstream_commit"] == "87edc9061150ae9e962dd84e6544e27a1554b3ab"
    state = create_replay(_spec(observation_storage_dtype=observation_storage_dtype), device)
    warmup = []
    for step in range(3):
        state = insert_replay(state, _oracle_transition(step, device))
        warmup.append({"size": int(state.size), "can_sample": bool(can_sample(state))})
    assert warmup == oracle["warmup"]

    batch = gather_replay(state, torch.arange(7, dtype=torch.int32, device=device))
    np.testing.assert_array_equal(_np(batch.observation[:, 0]), oracle["observation"])
    np.testing.assert_array_equal(_np(batch.action[:, 0]), oracle["action"])
    np.testing.assert_allclose(_np(batch.discounted_objective_terms[:, 0]), oracle["discounted_reward"], rtol=1.0e-6)
    np.testing.assert_allclose(
        _np(batch.discounted_objective_terms[:, 1]),
        -0.5 * np.asarray(oracle["discounted_reward"]),
        rtol=1.0e-6,
    )
    np.testing.assert_array_equal(_np(batch.terminated), oracle["terminated"])
    np.testing.assert_array_equal(_np(batch.truncated), oracle["truncated"])
    np.testing.assert_array_equal(_np(batch.next_observation[:, 0]), oracle["next_observation"])
    expected_next_context = np.asarray(oracle["next_observation"])[:, None] + np.asarray([0.0, 0.1, 0.2])
    np.testing.assert_allclose(_np(batch.next_critic_context), expected_next_context, atol=1.0e-6)

    rewards = relabel_rewards(
        batch,
        torch.tensor([2.0, -4.0], dtype=torch.float32, device=device),
        0.05,
    )
    np.testing.assert_allclose(_np(rewards), 0.2 * np.asarray(oracle["discounted_reward"]), rtol=1.0e-6)


@pytest.mark.parametrize("device_name", DEVICES)
def test_autoreset_history_is_cut_at_boundary_without_flushing_pending(device_name):
    device = _device(device_name)
    state = create_replay(
        _spec(capacity=8, minimum_size=1, batch_size=1, world_count=1, objective_term_count=1), device
    )
    transitions = (
        _scalar_transition(device, 0, 0, 1),
        _scalar_transition(device, 1, 1, 2, truncated=True, next_observation=99),
        _scalar_transition(device, 10, 2, 100, next_observation=11),
        _scalar_transition(device, 11, 3, 200, next_observation=12),
        _scalar_transition(device, 12, 4, 300, next_observation=13),
    )
    sizes = []
    for transition in transitions:
        state = insert_replay(state, transition)
        sizes.append(int(state.size))
    assert sizes == [0, 0, 1, 2, 3]

    batch = gather_replay(state, torch.arange(3, dtype=torch.int32, device=device))
    np.testing.assert_array_equal(_np(batch.observation[:, 0]), [0, 1, 10])
    np.testing.assert_array_equal(_np(batch.action[:, 0]), [0, 1, 2])
    np.testing.assert_allclose(_np(batch.discounted_objective_terms[:, 0]), [2.8, 2.0, 523.0])
    np.testing.assert_array_equal(_np(batch.terminated), [False, False, False])
    np.testing.assert_array_equal(_np(batch.truncated), [True, True, False])
    np.testing.assert_array_equal(_np(batch.next_observation[:, 0]), [99, 99, 13])


@pytest.mark.parametrize("device_name", DEVICES)
def test_nondivisible_ring_wrap_matches_upstream_physical_layout(device_name):
    device = _device(device_name)
    spec = _spec(
        capacity=5,
        minimum_size=1,
        batch_size=2,
        n_step=1,
        world_count=3,
        objective_term_count=1,
    )
    state = create_replay(spec, device)
    for base in (0, 10, 20):
        observation = torch.arange(base, base + 3, dtype=torch.float32, device=device)[:, None]
        state = insert_replay(
            state,
            ReplayInsert(
                observation=observation,
                action=observation,
                objective_terms=observation,
                terminated=torch.zeros((3,), dtype=torch.bool, device=device),
                truncated=torch.zeros((3,), dtype=torch.bool, device=device),
                next_observation=observation + 1,
                critic_context=torch.broadcast_to(observation, (3, 3)),
                next_critic_context=torch.broadcast_to(observation + 1, (3, 3)),
            ),
        )
        if base == 10:
            np.testing.assert_array_equal(_np(state.storage["observation"][:, 0]), [12, 1, 2, 10, 11])
            assert int(state.write_index) == 1
            assert int(state.size) == 5

    np.testing.assert_array_equal(_np(state.storage["observation"][:, 0]), [12, 20, 21, 22, 11])
    assert int(state.write_index) == 4
    assert int(state.size) == 5


@pytest.mark.parametrize("device_name", DEVICES)
def test_uniform_sampling_uses_only_valid_entries_and_preserves_dtypes(device_name):
    device = _device(device_name)
    spec = _spec(capacity=8, minimum_size=1, batch_size=8, n_step=1, world_count=2, objective_term_count=1)
    state = create_replay(spec, device)
    for base in (0, 10):
        first = _scalar_transition(device, base, base, base + 1)
        second = _scalar_transition(device, base + 1, base + 1, base + 2)
        state = insert_replay(state, _concat_transitions(first, second))

    batch = sample_replay(state, torch.Generator(device=device).manual_seed(7))
    assert batch.observation.shape == (8, 1)
    assert batch.terminated.dtype == torch.bool
    assert set(_np(batch.observation[:, 0]).tolist()) <= {0.0, 1.0, 10.0, 11.0}


@pytest.mark.parametrize("device_name", DEVICES)
def test_flush_pending_retains_fifo_and_prevents_cross_stage_windows(device_name):
    device = _device(device_name)
    state = create_replay(
        _spec(capacity=8, minimum_size=1, batch_size=1, world_count=1, objective_term_count=1), device
    )
    for value in (0, 1, 2):
        state = insert_replay(state, _scalar_transition(device, value, value, 1))
    assert int(state.size) == 1
    assert int(state.pending_size) == 2

    state = flush_pending(state)
    assert int(state.size) == 1
    assert int(state.pending_size) == 0
    for value in (100, 101, 102):
        state = insert_replay(state, _scalar_transition(device, value, value, 10))

    batch = gather_replay(state, torch.arange(2, dtype=torch.int32, device=device))
    np.testing.assert_allclose(_np(batch.discounted_objective_terms[:, 0]), [2.71, 27.1])


@pytest.mark.parametrize("device_name", DEVICES)
def test_logical_clear_hides_old_entries_and_reuses_payload_values(device_name):
    device = _device(device_name)
    state = create_replay(
        _spec(capacity=8, minimum_size=1, batch_size=1, world_count=1, objective_term_count=1), device
    )
    for value in (0, 1, 2):
        state = insert_replay(state, _scalar_transition(device, value, value, 1))
    payload = _np(state.storage["observation"]).copy()

    state = clear_replay(state)
    assert int(state.size) == 0
    assert int(state.write_index) == 0
    assert int(state.pending_size) == 0
    assert not bool(can_sample(state))
    np.testing.assert_array_equal(_np(state.storage["observation"]), payload)

    for value in (100, 101, 102):
        state = insert_replay(state, _scalar_transition(device, value, value, 10))
    assert int(state.size) == 1
    assert float(state.storage["observation"][0, 0]) == 100.0


@pytest.mark.parametrize("device_name", DEVICES)
def test_insert_validates_static_shapes_and_dtypes(device_name):
    device = _device(device_name)
    state = create_replay(
        _spec(capacity=8, minimum_size=1, batch_size=1, world_count=1, objective_term_count=1), device
    )
    transition = _scalar_transition(device, 0, 0, 1)
    with pytest.raises(ValueError, match="action has shape"):
        insert_replay(state, replace(transition, action=torch.zeros((1, 2), dtype=torch.float32, device=device)))


def test_fixed_bootstrap_discount_matches_upstream_without_effective_horizon():
    spec = _spec()
    assert spec.bootstrap_discount == pytest.approx(0.9**3)
    assert "effective_horizon" not in ReplayState.__dataclass_fields__


@pytest.mark.parametrize("device_name", DEVICES)
@pytest.mark.parametrize("prefix,n_step", [("replay3", 3), ("replay1", 1)])
def test_replay_ring_matches_jax(reference, device_name, prefix, n_step):
    device = _device(device_name)
    state = _run_replay(reference, prefix, n_step, device)
    _assert_exact(state.size, reference[f"{prefix}__size"], f"{prefix} size")
    _assert_exact(state.write_index, reference[f"{prefix}__write_index"], f"{prefix} write_index")
    storage_key = {"discounted_objective_terms": "objective_terms"}
    for name in _STORAGE_FIELDS:
        actual = state.storage[storage_key.get(name, name)]
        expected = reference[f"{prefix}__storage__{name}"]
        if expected.dtype == np.bool_:
            _assert_exact(actual, expected, f"{prefix} storage {name}")
        else:
            _assert_close(actual, expected, f"{prefix} storage {name}")


@pytest.mark.parametrize("device_name", DEVICES)
def test_gather_and_relabel_match_jax(reference, device_name):
    device = _device(device_name)
    state = _run_replay(reference, "replay3", 3, device)
    indices = torch.tensor([0, 5, 9, 15, 3, 12, 7, 1], dtype=torch.int32, device=device)
    batch = gather_replay(state, indices)
    for name in _STORAGE_FIELDS:
        actual = getattr(batch, name)
        expected = reference[f"replay3__gather__{name}"]
        if expected.dtype == np.bool_:
            _assert_exact(actual, expected, f"gather {name}")
        else:
            _assert_close(actual, expected, f"gather {name}")
    weights = _tensor(reference, "replay3__relabel__weights", device)
    out = relabel_rewards(batch, weights, 0.02)
    _assert_close(out, reference["replay3__relabel__out"], "relabel_rewards")


@pytest.mark.parametrize("device_name", DEVICES)
def test_exploration_cdf_and_lengths_match_jax(reference, device_name):
    device = _device(device_name)
    cdf = truncated_zeta_cdf(1.5, 8, device)
    _assert_close(cdf, reference["explore__cdf"], "zeta cdf")
    uniform = reference["explore__uniform"]
    lengths = [repeat_length_from_uniform(cdf, torch.tensor(u, dtype=torch.float32, device=device)) for u in uniform]
    _assert_exact(np.array(lengths, dtype=np.int32), reference["explore__lengths"], "repeat lengths")


@pytest.mark.parametrize("device_name", DEVICES)
def test_repeated_noise_matches_jax(reference, device_name):
    device = _device(device_name)
    mean = _tensor(reference, "explore__mean", device)
    standard_deviation = _tensor(reference, "explore__standard_deviation", device)
    candidate = _tensor(reference, "explore__candidate", device)
    lengths = reference["explore__lengths"]
    state = create_exploration(EXPLORATION_WORLD, ACTION_DIM, device)
    actions = []
    for step in range(EXPLORATION_STEPS):
        action, state = apply_repeated_noise(
            mean[step],
            standard_deviation[step],
            state,
            candidate[step],
            int(lengths[step]),
            noise_scale=0.5,
            action_transform="tanh",
            action_scale=2.0,
        )
        actions.append(action)
    _assert_close(torch.stack(actions), reference["explore__actions"], "repeated actions")
    _assert_close(state.noise, reference["explore__final_noise"], "final noise")
    _assert_exact(state.repeat_count, reference["explore__final_repeat_count"], "final repeat_count")
    _assert_exact(state.repeat_length, reference["explore__final_repeat_length"], "final repeat_length")


@pytest.mark.parametrize("device_name", DEVICES)
def test_reward_normalization_matches_jax(reference, device_name):
    device = _device(device_name)
    rewards = reference["reward__input__rewards"]
    terminated = reference["reward__input__terminated"]
    truncated = reference["reward__input__truncated"]
    state = create_reward_normalizer(REWARD_WORLD, device)
    denominators = []
    for step in range(REWARD_STEPS):
        state = update_reward_normalizer(
            state,
            torch.from_numpy(rewards[step]).to(device),
            torch.from_numpy(terminated[step]).to(device),
            torch.from_numpy(truncated[step]).to(device),
            discount=0.99,
        )
        denominators.append(reward_scale_denominator(state, bound=5.0))
    _assert_close(torch.stack(denominators), reference["reward__denominators"], "denominators")
    normalized = normalize_rewards(state, torch.from_numpy(rewards[-1]).to(device), bound=5.0)
    _assert_close(normalized, reference["reward__normalized_last"], "normalized last rewards")
    _assert_close(state.discounted_return, reference["reward__final_discounted_return"], "discounted return")
    _assert_close(
        state.maximum_absolute_return,
        reference["reward__final_maximum_absolute_return"],
        "maximum absolute return",
    )
    _assert_close(state.moments.mean, reference["reward__final_mean"], "moment mean")
    _assert_close(state.moments.variance, reference["reward__final_variance"], "moment variance")
    _assert_close(state.moments.count, reference["reward__final_count"], "moment count")
