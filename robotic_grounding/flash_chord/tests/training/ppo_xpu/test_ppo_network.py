# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the torch actor-critic model on CPU and XPU.

Mirror of ``tests/training/ppo/test_ppo_network.py`` for
``flash_chord.training.ppo_xpu.network``. Deviations from the JAX test:

- ``policy.mean`` and ``policy.stddev`` are torch properties, not methods.
- The JAX ``jax.jit`` sampling step runs eagerly; torch has no jit wrapper here.
  The test name is kept for mirror parity.
- Sampling uses ``policy.sample()`` after ``torch.manual_seed`` instead of a PRNG key.
- The JAX ``importorskip`` guards are dropped because the torch port needs only torch.
"""

import numpy as np
import pytest
import torch

from flash_chord.training.ppo.config import NetworkConfig
from flash_chord.training.ppo_xpu.network import ActorCritic


@pytest.fixture(params=["cpu", "xpu"])
def device(request):
    if request.param == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU is not available")
    return torch.device(request.param)


def test_actor_critic_shapes_initial_std_and_jit_sampling(device):
    torch.manual_seed(42)

    config = NetworkConfig(actor_hidden_dims=(8, 4), critic_hidden_dims=(6, 3))
    model = ActorCritic(action_dim=2, config=config).to(device)
    observation = torch.arange(15, dtype=torch.float32, device=device).reshape(5, 3)

    with torch.no_grad():
        policy, value = model(observation)

    assert policy.mean.shape == (5, 2)
    assert policy.stddev.shape == (5, 2)
    assert value.shape == (5,)
    np.testing.assert_array_equal(policy.mean.cpu().numpy(), 0.0)
    np.testing.assert_allclose(policy.stddev.cpu().numpy(), 0.1, atol=1e-7)

    nonzero_head = ActorCritic(
        action_dim=2,
        config=NetworkConfig(
            actor_hidden_dims=(8, 4),
            critic_hidden_dims=(6, 3),
            actor_output_gain=0.01,
        ),
    ).to(device)
    with torch.no_grad():
        nonzero_policy, _ = nonzero_head(observation)
    assert np.any(nonzero_policy.mean.cpu().numpy() != 0.0)

    with torch.no_grad():
        distribution, critic_value = model(observation)
        action = distribution.sample()
        log_probability = distribution.log_prob(action)
    assert action.shape == (5, 2)
    assert log_probability.shape == (5,)
    assert critic_value.shape == (5,)
    assert np.isfinite(action.cpu().numpy()).all()
    assert np.isfinite(log_probability.cpu().numpy()).all()
