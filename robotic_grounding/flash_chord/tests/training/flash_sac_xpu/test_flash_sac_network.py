# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Structural and numerical tests for the torch FlashSAC networks on CPU and XPU.

Mirror of ``tests/training/flash_sac/test_flash_sac_network.py`` for
``flash_chord.training.flash_sac_xpu.network``. The JAX reference fixtures are reused from
``tests/training/flash_sac``; the JAX-to-torch deviations are listed in the module-level
comments of each affected test.
"""

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flash_chord.training.flash_sac.config import NetworkConfig
from flash_chord.training.flash_sac_xpu.network import (
    Actor,
    ActorDistribution,
    Critic,
    DenseNoBias,
    EnsembleUnitBatchNorm,
    EnsembleUnitLinear,
    GainedUnitLinear,
    UnitBatchNorm,
    UnitLinear,
    UnitRMSNorm,
    deterministic_action,
    policy_sample_from_noise,
    project_unit_parameters,
    safe_tanh_log_det_jacobian,
    sample_policy,
)

_ORACLE_PATH = Path(__file__).parents[1] / "flash_sac" / "fixtures" / "network_oracle.json"

REFERENCE_PATH = Path(os.environ.get("FLASH_SAC_NETWORK_REFERENCE", "/tmp/flash_sac_network_ref.npz"))
CASES = [
    "actor_upstream_f32",
    "actor_residual_gain_f32",
    "actor_residual_zero_dense_f32",
    "actor_upstream_f16",
    "critic_f32",
    "critic_f16",
]
VALUE_MIN = -5.0
VALUE_MAX = 5.0
PARITY_RTOL = 1e-4
PARITY_ATOL = 1e-5


@pytest.fixture(params=["cpu", "xpu"])
def device(request):
    if request.param == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU device not available")
    torch.manual_seed(0)
    return torch.device(request.param)


def _small_config():
    return NetworkConfig(
        actor_blocks=1,
        actor_hidden_dim=8,
        critic_blocks=1,
        critic_hidden_dim=8,
        expansion=2,
        atom_count=11,
    )


def _semantic_values(label, shape):
    offset = (sum((index + 1) * ord(character) for index, character in enumerate(label)) % 29 - 14) * 0.01
    value = np.linspace(offset - 0.3, offset + 0.3, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    if label.endswith("running_variance"):
        value = np.abs(value) + 0.5
    return value


def _inject_semantic_values(module):
    # Labels match the JAX variable paths: "params/<name>" and "batch_stats/<name>".
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            values = _semantic_values("params/" + name.replace(".", "/"), tuple(parameter.shape))
            parameter.copy_(torch.from_numpy(values))
        for name, buffer in module.named_buffers():
            values = _semantic_values("batch_stats/" + name.replace(".", "/"), tuple(buffer.shape))
            buffer.copy_(torch.from_numpy(values))
    return module


def _buffer(module, path):
    # Oracle paths are "batch_stats/block_0/contract_norm/running_mean"; buffers use dotted names.
    key = path.removeprefix("batch_stats/").replace("/", ".")
    return dict(module.named_buffers())[key].detach().cpu().numpy()


def _tensor(array, device):
    return torch.as_tensor(np.array(array, dtype=np.float32), device=device)


def _numpy(value):
    return value.detach().float().cpu().numpy()


def _all_float32(tensors):
    return all(tensor.dtype == torch.float32 for tensor in tensors)


class _MatmulInputDtypes(TorchDispatchMode):
    """Records the input dtypes of every ``mm``/``bmm`` dispatched under the context."""

    def __init__(self):
        super().__init__()
        self.dtypes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            self.dtypes.extend(arg.dtype for arg in args[:2])
        return func(*args, **(kwargs or {}))


def test_unit_batch_norm_matches_upstream_running_statistics(device):
    module = UnitBatchNorm(2, update_rate=0.25, epsilon=1.0e-5).to(device)
    value = _tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]], device)
    output = module(value, training=True)

    mean = np.asarray([3.0, 6.0])
    biased_variance = np.asarray([8.0 / 3.0, 32.0 / 3.0])
    expected = (np.asarray(value.cpu()) - mean) / np.sqrt(biased_variance + 1.0e-5)
    np.testing.assert_allclose(_numpy(output), expected, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(_buffer(module, "running_mean"), [0.75, 1.5])
    np.testing.assert_allclose(_buffer(module, "running_variance"), [1.75, 4.75])


def test_ensemble_batch_norm_keeps_critic_statistics_independent(device):
    module = EnsembleUnitBatchNorm(ensemble_size=2, features=1, update_rate=1.0, epsilon=1.0e-5).to(device)
    value = _tensor([[[1.0], [2.0], [3.0]], [[10.0], [20.0], [30.0]]], device)
    output = module(value, training=True)

    np.testing.assert_allclose(_numpy(output).mean(axis=1), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(_buffer(module, "running_mean"), [[2.0], [20.0]])
    np.testing.assert_allclose(_buffer(module, "running_variance"), [[1.0], [100.0]])


def test_training_batch_norm_rejects_single_sample(device):
    module = UnitBatchNorm(3).to(device)
    with pytest.raises(ValueError, match="at least two samples"):
        module(torch.zeros((1, 3), device=device), training=True)


def test_parameter_projection_enforces_every_constraint_without_touching_biases(device):
    # Deviation: torch projection is in place and returns None, so the JAX FrozenDict
    # identity check and the "original tree untouched" check do not apply.
    root = torch.nn.Module()
    root.linear = UnitLinear(2, 2)
    root.gained = GainedUnitLinear(2, 2)
    root.dense = DenseNoBias(2, 2)
    root.ensemble = EnsembleUnitLinear(2, 2, 1)
    root.norm = UnitBatchNorm(2)
    root.ensemble_norm = EnsembleUnitBatchNorm(2, 2)
    root.rms = UnitRMSNorm(2)
    root.explicit_bias = torch.nn.Parameter(torch.tensor([7.0]))

    def assign(parameter, values):
        with torch.no_grad():
            parameter.copy_(torch.tensor(values, dtype=torch.float32))

    assign(root.linear.unit_kernel, [[3.0, 0.0], [4.0, 2.0]])
    assign(root.gained.unit_kernel, [[3.0, 0.0], [4.0, 2.0]])
    assign(root.gained.gain, [0.25, -2.0])
    assign(root.dense.kernel, [[3.0, 0.0], [4.0, 2.0]])
    assign(root.ensemble.unit_kernel, [[[3.0], [4.0]], [[0.0], [2.0]]])
    assign(root.norm.unit_scale, [3.0, 0.0])
    assign(root.norm.unit_bias, [4.0, 0.0])
    assign(root.ensemble_norm.unit_scale, [[3.0, 0.0], [0.0, 2.0]])
    assign(root.ensemble_norm.unit_bias, [[4.0, 0.0], [0.0, 0.0]])
    assign(root.rms.rms_scale, [3.0, 4.0])
    root.to(device)

    project_unit_parameters(root)

    def numpy_of(parameter):
        return _numpy(parameter)

    np.testing.assert_allclose(np.linalg.norm(numpy_of(root.linear.unit_kernel), axis=-2), 1.0, rtol=1.0e-6)
    np.testing.assert_allclose(np.linalg.norm(numpy_of(root.gained.unit_kernel), axis=-2), 1.0, rtol=1.0e-6)
    np.testing.assert_array_equal(numpy_of(root.gained.gain), [0.25, -2.0])
    np.testing.assert_array_equal(numpy_of(root.dense.kernel), [[3.0, 0.0], [4.0, 2.0]])
    np.testing.assert_allclose(np.linalg.norm(numpy_of(root.ensemble.unit_kernel), axis=-2), 1.0, rtol=1.0e-6)
    for module in (root.norm, root.ensemble_norm):
        scale = numpy_of(module.unit_scale)
        bias = numpy_of(module.unit_bias)
        np.testing.assert_allclose(np.sum(scale**2 + bias**2, axis=-1), scale.shape[-1], rtol=1.0e-6)
    rms_scale = numpy_of(root.rms.rms_scale)
    np.testing.assert_allclose(np.sum(rms_scale**2, axis=-1), rms_scale.shape[-1], rtol=1.0e-6)
    np.testing.assert_array_equal(numpy_of(root.explicit_bias), [7.0])


def test_residual_actor_head_starts_observation_independent_with_requested_standard_deviation(device):
    initial_std = 0.12
    config = NetworkConfig(
        actor_blocks=1,
        actor_hidden_dim=8,
        actor_head_mode="residual",
        initial_normalized_std=initial_std,
        critic_blocks=1,
        critic_hidden_dim=8,
        expansion=2,
        atom_count=11,
    )
    observation = _tensor(
        [
            [-1_000.0, 0.0, 1_000.0, 0.25],
            [0.5, -0.75, 2.0, -4.0],
            [7.0, 11.0, -13.0, 17.0],
        ],
        device,
    )
    for compute_dtype in (torch.float32, torch.float16):
        actor = Actor(4, 3, config, compute_dtype).to(device)
        project_unit_parameters(actor)
        distribution = actor(observation, training=False)

        np.testing.assert_array_equal(_numpy(distribution.mean), np.zeros((3, 3), dtype=np.float32))
        np.testing.assert_array_equal(_numpy(distribution.std), np.full((3, 3), initial_std, dtype=np.float32))
    np.testing.assert_array_equal(_numpy(actor.mean.gain), np.zeros(3))
    np.testing.assert_array_equal(_numpy(actor.log_std.gain), np.zeros(3))
    np.testing.assert_array_equal(_numpy(actor.mean_bias), np.zeros(3))
    for head in (actor.mean, actor.log_std):
        np.testing.assert_allclose(np.linalg.norm(_numpy(head.unit_kernel), axis=0), 1.0, rtol=1.0e-6)


def test_zero_dense_residual_head_starts_at_zero_with_immediate_kernel_gradients(device):
    config = NetworkConfig(
        actor_blocks=1,
        actor_hidden_dim=8,
        actor_head_mode="residual",
        residual_mean_head="zero_dense",
        initial_normalized_std=0.12,
        critic_blocks=1,
        critic_hidden_dim=8,
        expansion=2,
        atom_count=11,
    )
    observation = _tensor(
        [
            [-1.0, 0.25, 0.5, 2.0],
            [0.5, -0.75, 2.0, -4.0],
            [7.0, 11.0, -13.0, 17.0],
        ],
        device,
    )
    action_cotangent = _tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]], device)

    for compute_dtype in (torch.float32, torch.float16):
        actor = Actor(4, 3, config, compute_dtype).to(device)
        project_unit_parameters(actor)
        distribution = actor(observation, training=False)

        np.testing.assert_array_equal(_numpy(distribution.mean), np.zeros((3, 3), dtype=np.float32))
        np.testing.assert_array_equal(_numpy(actor.mean.kernel), np.zeros((8, 3), dtype=np.float32))
        assert not hasattr(actor.mean, "gain")
        assert distribution.mean.dtype == torch.float32

        objective = torch.sum(distribution.mean * action_cotangent)
        gradient = torch.autograd.grad(objective, actor.mean.kernel)[0]
        assert np.all(np.any(_numpy(gradient) != 0.0, axis=0))


def test_actor_shapes_log_std_bounds_sampling_and_jit(device):
    # Deviation: the JAX jax.jit wrapper is not mirrored; torch runs eagerly.
    config = _small_config()
    actor = Actor(3, 2, config).to(device)
    observation = _tensor(np.arange(12, dtype=np.float32).reshape(4, 3) / 10.0, device)
    project_unit_parameters(actor)
    distribution = actor(observation, training=False)
    sample = sample_policy(distribution, action_transform="tanh", action_scale=1.0)

    assert distribution.mean.shape == (4, 2)
    assert distribution.std.shape == (4, 2)
    assert np.all(_numpy(distribution.log_std) >= config.log_std_min)
    assert np.all(_numpy(distribution.log_std) <= config.log_std_max)
    assert sample.action.shape == (4, 2)
    assert sample.log_probability.shape == (4,)
    assert np.all(np.abs(_numpy(sample.action)) <= 1.0)
    np.testing.assert_array_equal(
        _numpy(deterministic_action(distribution)),
        _numpy(torch.tanh(distribution.mean)),
    )
    assert np.isfinite(_numpy(sample.log_probability)).all()


def test_mixed_precision_limits_float16_to_matrix_multiplication(device):
    # Deviation: the JAX jaxpr inspection is replaced by a dispatch-level recorder of mm/bmm inputs.
    linear = UnitLinear(3, 4, dtype=torch.float16).to(device)
    linear_input = torch.ones((2, 3), dtype=torch.float32, device=device)
    recorder = _MatmulInputDtypes()
    with recorder:
        linear_output = linear(linear_input)
    assert linear_output.dtype == torch.float32
    assert torch.float16 in recorder.dtypes

    config = _small_config()
    actor = Actor(3, 2, config, dtype=torch.float16).to(device)
    observation = torch.ones((4, 3), dtype=torch.float32, device=device)
    distribution = actor(observation, training=False)
    sample = sample_policy(distribution, action_transform="tanh", action_scale=1.0)
    assert _all_float32(distribution)
    assert _all_float32(sample)
    assert _all_float32(list(actor.parameters()) + list(actor.buffers()))

    critic = Critic(3, 2, VALUE_MIN, VALUE_MAX, config, dtype=torch.float16).to(device)
    action = torch.zeros((4, 2), dtype=torch.float32, device=device)
    critic_output = critic(observation, action, training=False)
    assert _all_float32(critic_output)
    assert _all_float32(list(critic.parameters()) + list(critic.buffers()))


def test_mixed_precision_critic_adds_categorical_bias_in_float32(device):
    config = _small_config()
    critic = Critic(3, 2, VALUE_MIN, VALUE_MAX, config, dtype=torch.float16).to(device)
    observation = torch.zeros((4, 3), dtype=torch.float32, device=device)
    action = torch.zeros((4, 2), dtype=torch.float32, device=device)
    with torch.no_grad():
        critic.categorical.unit_kernel.zero_()
        bias = torch.as_tensor(
            np.stack(
                [
                    np.linspace(-1.0003, 0.9997, config.atom_count, dtype=np.float32),
                    np.linspace(0.9997, -1.0003, config.atom_count, dtype=np.float32),
                ]
            ),
            device=device,
        )
        critic.categorical_bias.copy_(bias)
    output = critic(observation, action, training=False)

    assert output.logits.dtype == torch.float32
    np.testing.assert_array_equal(
        _numpy(output.logits),
        np.broadcast_to(_numpy(bias)[:, None, :], (2, 4, 11)),
    )


def test_explicit_noise_sample_has_exact_tanh_corrected_log_probability(device):
    distribution = ActorDistribution(
        mean=_tensor([[0.2, -0.4]], device),
        log_std=torch.log(_tensor([[0.5, 1.5]], device)),
        std=_tensor([[0.5, 1.5]], device),
    )
    noise = _tensor([[0.3, -0.2]], device)
    sample = policy_sample_from_noise(distribution, noise, action_transform="tanh", action_scale=1.0)

    raw_action = _numpy(distribution.mean) + _numpy(distribution.std) * _numpy(noise)
    normal_log_probability = -0.5 * (
        np.square(_numpy(noise)) + 2.0 * _numpy(distribution.log_std) + math.log(2.0 * math.pi)
    )
    jacobian = np.log(1.0 - np.square(np.tanh(raw_action)))
    expected = np.sum(normal_log_probability - jacobian, axis=-1)
    np.testing.assert_allclose(_numpy(sample.raw_action), raw_action)
    np.testing.assert_allclose(_numpy(sample.action), np.tanh(raw_action))
    np.testing.assert_allclose(_numpy(sample.log_probability), expected, rtol=1.0e-6)


def test_identity_gaussian_preserves_unbounded_raw_actions_and_exact_density(device):
    distribution = ActorDistribution(
        mean=_tensor([[2.0, -3.0]], device),
        log_std=torch.log(_tensor([[0.5, 1.5]], device)),
        std=_tensor([[0.5, 1.5]], device),
    )
    noise = _tensor([[0.3, -0.2]], device)
    sample = policy_sample_from_noise(distribution, noise, action_transform="identity", action_scale=2.0)

    raw_action = _numpy(distribution.mean) + _numpy(distribution.std) * _numpy(noise)
    normal_log_probability = -0.5 * (
        np.square(_numpy(noise)) + 2.0 * _numpy(distribution.log_std) + math.log(2.0 * math.pi)
    )
    expected = np.sum(normal_log_probability - math.log(2.0), axis=-1)
    np.testing.assert_allclose(_numpy(sample.raw_action), raw_action)
    np.testing.assert_allclose(_numpy(sample.action), raw_action * 2.0)
    assert np.max(np.abs(_numpy(sample.action))) > 1.0
    np.testing.assert_allclose(_numpy(sample.log_probability), expected, rtol=1.0e-6)


def test_stable_tanh_jacobian_is_finite_for_extreme_inputs(device):
    result = safe_tanh_log_det_jacobian(_tensor([-1_000.0, 0.0, 1_000.0], device))

    assert np.isfinite(_numpy(result)).all()
    assert float(result[1]) == pytest.approx(0.0)


def test_critic_shapes_categorical_probabilities_and_support_expectation(device):
    # Deviation: the JAX jax.jit wrapper is not mirrored; torch runs eagerly.
    config = _small_config()
    critic = Critic(5, 2, VALUE_MIN, VALUE_MAX, config).to(device)
    observation = _tensor(np.arange(20, dtype=np.float32).reshape(4, 5) / 10.0, device)
    action = _tensor(np.arange(8, dtype=np.float32).reshape(4, 2) / 10.0, device)
    project_unit_parameters(critic)
    output = critic(observation, action, training=False)

    assert output.q.shape == (2, 4)
    assert output.logits.shape == (2, 4, 11)
    assert output.log_probability.shape == (2, 4, 11)
    probabilities = np.exp(_numpy(output.log_probability))
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, rtol=1.0e-6)
    support = np.linspace(VALUE_MIN, VALUE_MAX, 11)
    np.testing.assert_allclose(_numpy(output.q), np.sum(probabilities * support, axis=-1), rtol=1.0e-6)
    assert np.all(_numpy(output.q) >= VALUE_MIN)
    assert np.all(_numpy(output.q) <= VALUE_MAX)


def test_ensemble_initialization_uses_independent_members(device):
    module = EnsembleUnitLinear(2, 5, 3).to(device)
    kernel = _numpy(module.unit_kernel)

    assert kernel.shape == (2, 5, 3)
    assert not np.array_equal(kernel[0], kernel[1])


def test_mixer_network_parameter_counts_and_critic_context_shape(device):
    config = NetworkConfig()
    actor = Actor(722, 56, config)
    critic = Critic(725, 56, VALUE_MIN, VALUE_MAX, config)

    assert sum(parameter.numel() for parameter in actor.parameters()) == 373_140
    assert sum(parameter.numel() for parameter in critic.parameters()) == 2_562_814


def _oracle():
    oracle = json.loads(_ORACLE_PATH.read_text())
    assert oracle["upstream_commit"] == "87edc9061150ae9e962dd84e6544e27a1554b3ab"
    return oracle


def test_actor_matches_frozen_upstream_torch_oracle_in_eval_and_training(device):
    oracle = _oracle()
    config = NetworkConfig(
        actor_blocks=1,
        actor_hidden_dim=4,
        actor_head_mode="upstream",
        critic_blocks=1,
        critic_hidden_dim=4,
        atom_count=5,
    )
    observation = _tensor(oracle["actor_observation"], device)
    actor = _inject_semantic_values(Actor(observation.shape[1], 2, config)).to(device)

    evaluation = actor(observation, training=False)
    training = actor(observation, training=True)

    np.testing.assert_allclose(_numpy(evaluation.mean), oracle["actor_eval_mean"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(_numpy(evaluation.std), oracle["actor_eval_std"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(_numpy(training.mean), oracle["actor_train_mean"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(_numpy(training.std), oracle["actor_train_std"], rtol=2e-5, atol=2e-6)
    for path, expected in oracle["actor_train_batch_stats"].items():
        np.testing.assert_allclose(_buffer(actor, path), expected, rtol=2e-5, atol=2e-6)


def test_critic_matches_frozen_upstream_torch_oracle_in_eval_and_training(device):
    oracle = _oracle()
    config = NetworkConfig(actor_blocks=1, actor_hidden_dim=4, critic_blocks=1, critic_hidden_dim=4, atom_count=5)
    observation = _tensor(oracle["critic_observation"], device)
    action = _tensor(oracle["action"], device)
    critic = _inject_semantic_values(
        Critic(observation.shape[1], action.shape[1], VALUE_MIN, VALUE_MAX, config)
    ).to(device)

    evaluation = critic(observation, action, training=False)
    training = critic(observation, action, training=True)

    np.testing.assert_allclose(_numpy(evaluation.q), oracle["critic_eval_q"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        _numpy(evaluation.log_probability), oracle["critic_eval_log_probability"], rtol=2e-5, atol=2e-6
    )
    np.testing.assert_allclose(_numpy(training.q), oracle["critic_train_q"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        _numpy(training.log_probability), oracle["critic_train_log_probability"], rtol=2e-5, atol=2e-6
    )
    for path, expected in oracle["critic_train_batch_stats"].items():
        np.testing.assert_allclose(_buffer(critic, path), expected, rtol=2e-5, atol=2e-6)


# Parity with the JAX reference. Fixtures come from generate_network_reference.py.


@pytest.fixture(scope="module")
def reference():
    assert REFERENCE_PATH.exists(), (
        f"missing JAX reference {REFERENCE_PATH}; run tests/training/flash_sac_xpu/generate_network_reference.py"
    )
    with np.load(REFERENCE_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _section(reference, case, category):
    prefix = f"{case}__{category}__"
    return {key[len(prefix):]: value for key, value in reference.items() if key.startswith(prefix)}


def _build(reference, case, device):
    config = SimpleNamespace(**json.loads(str(reference[f"{case}__config"])))
    dtype = torch.float16 if str(reference[f"{case}__dtype"]) == "float16" else torch.float32
    observation_dim = reference[f"{case}__in__observation"].shape[1]
    action_dim = reference[f"{case}__in__action"].shape[1]
    if case.startswith("actor"):
        model = Actor(observation_dim, action_dim, config, dtype)
    else:
        model = Critic(observation_dim, action_dim, VALUE_MIN, VALUE_MAX, config, dtype)
    state = {
        key: torch.from_numpy(np.array(value))
        for key, value in {**_section(reference, case, "param"), **_section(reference, case, "stat")}.items()
    }
    model.load_state_dict(state, strict=True)
    return model.to(device)


def _assert_parity(actual, expected, name):
    np.testing.assert_allclose(
        _numpy(actual),
        expected.astype(np.float32),
        rtol=PARITY_RTOL,
        atol=PARITY_ATOL,
        err_msg=name,
    )


@pytest.mark.parametrize("case", CASES)
def test_eval_forward_matches_jax(reference, case, device):
    model = _build(reference, case, device).eval()
    observation = _tensor(reference[f"{case}__in__observation"], device)
    with torch.no_grad():
        if case.startswith("actor"):
            output = model(observation, training=False)
            for field in ("mean", "log_std", "std"):
                _assert_parity(getattr(output, field), reference[f"{case}__out_eval__{field}"], f"{case} {field}")
        else:
            action = _tensor(reference[f"{case}__in__action"], device)
            output = model(observation, action, training=False)
            for field in ("q", "logits", "log_probability"):
                _assert_parity(getattr(output, field), reference[f"{case}__out_eval__{field}"], f"{case} {field}")


@pytest.mark.parametrize("case", CASES)
def test_training_forward_matches_jax_and_updates_statistics(reference, case, device):
    model = _build(reference, case, device).train()
    observation = _tensor(reference[f"{case}__in__observation"], device)
    with torch.no_grad():
        if case.startswith("actor"):
            output = model(observation, training=True)
            for field in ("mean", "log_std", "std"):
                _assert_parity(
                    getattr(output, field), reference[f"{case}__out_train__{field}"], f"{case} train {field}"
                )
        else:
            action = _tensor(reference[f"{case}__in__action"], device)
            output = model(observation, action, training=True)
            for field in ("q", "logits", "log_probability"):
                _assert_parity(
                    getattr(output, field), reference[f"{case}__out_train__{field}"], f"{case} train {field}"
                )

    state = model.state_dict()
    for key, expected in _section(reference, case, "stat_after_train").items():
        _assert_parity(state[key], expected, f"{case} updated statistic {key}")


@pytest.mark.parametrize("case", CASES)
def test_projection_matches_jax(reference, case, device):
    model = _build(reference, case, device)
    project_unit_parameters(model)
    state = model.state_dict()
    projected = _section(reference, case, "projected")
    assert projected, f"no projected reference for {case}"
    for key, expected in projected.items():
        _assert_parity(state[key], expected, f"{case} projected {key}")


@pytest.mark.parametrize("case", ["actor_upstream_f32", "actor_residual_gain_f32", "actor_residual_zero_dense_f32"])
@pytest.mark.parametrize("transform, scale", [("tanh", 1.0), ("identity", 2.5)])
def test_sampling_matches_jax(reference, case, device, transform, scale):
    distribution = ActorDistribution(
        mean=_tensor(reference[f"{case}__out_eval__mean"], device),
        log_std=_tensor(reference[f"{case}__out_eval__log_std"], device),
        std=_tensor(reference[f"{case}__out_eval__std"], device),
    )
    noise = _tensor(reference[f"{case}__in__noise"], device)
    sample = policy_sample_from_noise(distribution, noise, action_transform=transform, action_scale=scale)
    prefix = f"{case}__sample_{transform}__"
    _assert_parity(sample.action, reference[prefix + "action"], f"{case} {transform} action")
    _assert_parity(sample.raw_action, reference[prefix + "raw_action"], f"{case} {transform} raw_action")
    _assert_parity(sample.log_probability, reference[prefix + "log_probability"], f"{case} {transform} log_probability")
