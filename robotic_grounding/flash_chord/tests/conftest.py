# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures and optional-dependency gating.

Tests are tiered: pure-function and CPU-device Warp-kernel tests run anywhere;
tests marked ``@pytest.mark.gpu`` take an ``accel_device`` fixture parametrized over
every CUDA and SYCL device Warp reports, and are skipped when there are none.
Tests marked ``@pytest.mark.sequence_data`` need the optional reference corpora.
Warp is imported lazily so the suite collects even where Warp is not installed.
"""

import pytest

from flash_chord.assets import ASSETS_DIR


def _accelerator_devices() -> list[str]:
    try:
        import warp as wp

        wp.init()
        return [str(device) for device in wp.get_devices() if device.is_cuda or device.is_sycl]
    except Exception:  # noqa: BLE001  # an unavailable/misconfigured Warp install means no accelerator tests
        return []


ACCELERATOR_DEVICES = _accelerator_devices()
SEQUENCE_DATA_AVAILABLE = (ASSETS_DIR / "human_motion_data").is_dir()


def pytest_generate_tests(metafunc):
    if "accel_device" in metafunc.fixturenames:
        metafunc.parametrize("accel_device", ACCELERATOR_DEVICES)


def pytest_collection_modifyitems(config, items):
    """Skip tests whose explicitly marked runtime prerequisites are absent."""
    skip_gpu = pytest.mark.skip(reason="no CUDA or SYCL device available")
    skip_sequences = pytest.mark.skip(reason="optional local reference sequences are not installed")
    for item in items:
        if not ACCELERATOR_DEVICES and "gpu" in item.keywords:
            item.add_marker(skip_gpu)
        if not SEQUENCE_DATA_AVAILABLE and "sequence_data" in item.keywords:
            item.add_marker(skip_sequences)
