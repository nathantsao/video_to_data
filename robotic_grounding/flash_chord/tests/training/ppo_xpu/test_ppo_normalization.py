# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for device-resident empirical observation normalization on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_normalization.py`` for
``flash_chord.training.ppo_xpu.normalization``. Deviations from the JAX test:

- The state exposes ``running_mean`` and ``running_variance`` (torch buffers)
  instead of ``mean`` and ``variance``. Assertions compare the same values.
- Tensors are moved to the parametrized device; results are copied to host for NumPy checks.
- The JAX ``importorskip`` guards are dropped because the torch port needs only torch.
"""

import numpy as np
import pytest
import torch

from flash_chord.training.ppo_xpu.normalization import (
    create_normalization_state,
    normalize_observation,
    update_normalization,
)


@pytest.fixture(params=["cpu", "xpu"])
def device(request):
    if request.param == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU is not available")
    return torch.device(request.param)


def test_normalization_matches_full_population_statistics_across_batches(device):
    first = np.asarray([[1.0, 4.0], [3.0, 8.0]], dtype=np.float32)
    second = np.asarray([[5.0, 2.0], [7.0, 6.0], [9.0, 10.0]], dtype=np.float32)
    state = create_normalization_state(2).to(device)
    state = update_normalization(state, torch.as_tensor(first, device=device))
    state = update_normalization(state, torch.as_tensor(second, device=device))

    full = np.concatenate((first, second), axis=0)
    assert int(state.count) == full.shape[0]
    np.testing.assert_allclose(state.running_mean.cpu().numpy(), full.mean(axis=0), rtol=1.0e-6)
    np.testing.assert_allclose(state.running_variance.cpu().numpy(), full.var(axis=0), rtol=1.0e-6)


def test_normalization_uses_rsl_standard_deviation_epsilon(device):
    observation = torch.as_tensor([[1.0, 2.0], [3.0, 6.0]], device=device)
    state = update_normalization(create_normalization_state(2).to(device), observation)
    normalized = normalize_observation(state, observation, epsilon=1.0e-2)
    expected = (observation.cpu().numpy() - state.running_mean.cpu().numpy()) / (
        np.sqrt(state.running_variance.cpu().numpy()) + 1.0e-2
    )
    np.testing.assert_allclose(normalized.cpu().numpy(), expected, rtol=1.0e-6)


def test_normalization_rejects_empty_feature_shape():
    with pytest.raises(ValueError, match="observation_dim"):
        create_normalization_state(0)
