# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest

torch = pytest.importorskip("torch")


def available_devices():
    devices = ["cpu"]
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devices.append("xpu")
    if torch.cuda.is_available():
        devices.append(torch.device("cuda").type)
    return devices


@pytest.fixture(params=available_devices())
def device(request):
    return torch.device(request.param)
