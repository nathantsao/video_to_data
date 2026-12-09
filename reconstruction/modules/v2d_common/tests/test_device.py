# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

import pytest

from v2d.common import device


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("V2D_"):
            monkeypatch.delenv(key)


def test_requested_backend_precedence(monkeypatch):
    assert device.requested_backend() == "auto"
    monkeypatch.setenv("V2D_DEVICE", "XPU")
    assert device.requested_backend() == "xpu"
    monkeypatch.setenv("V2D_DEVICE_SAM3D", "cpu")
    assert device.requested_backend("sam3d") == "cpu"
    assert device.requested_backend("moge") == "xpu"


def test_requested_backend_rejects_unknown(monkeypatch):
    monkeypatch.setenv("V2D_DEVICE", "tpu")
    with pytest.raises(ValueError):
        device.requested_backend()


def test_module_import_does_not_pull_in_torch():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-I", "-c", "import sys, v2d.common.device; print('torch' in sys.modules)"],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "False"


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_cpu_device_and_autocast(monkeypatch, torch):
    monkeypatch.setenv("V2D_DEVICE", "cpu")
    assert device.get_device().type == "cpu"
    with device.autocast(torch.bfloat16):
        out = torch.ones(4, 4) @ torch.ones(4, 4)
    assert out.dtype == torch.bfloat16  # autocast actually follows the selected backend
    assert device.supports_fp64() and not device.is_accelerator()
    device.empty_cache()
    device.synchronize()


def test_explicit_unavailable_backend_raises(monkeypatch, torch):
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        monkeypatch.setenv("V2D_DEVICE", "xpu")
        with pytest.raises(RuntimeError):
            device.get_device()


def test_compile_gate(monkeypatch, torch):
    monkeypatch.setenv("V2D_DEVICE", "cpu")
    assert device.compile_enabled() is False
    monkeypatch.setenv("V2D_COMPILE", "1")
    assert device.compile_enabled() is True


def test_cpu_generator_is_reproducible(torch):
    a = torch.randn(3, generator=device.cpu_generator(0))
    b = torch.randn(3, generator=device.cpu_generator(0))
    assert torch.equal(a, b)


def test_patch_group_norm_matches_reference_and_is_idempotent():
    torch = pytest.importorskip("torch")
    gn = torch.nn.GroupNorm(4, 16)
    with torch.no_grad():
        gn.weight.uniform_(0.5, 1.5)
        gn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(2, 16, 5, 7)
    expected = gn(x)
    device.patch_group_norm()
    device.patch_group_norm()
    assert torch.nn.GroupNorm.forward is device._group_norm_forward
    torch.testing.assert_close(gn(x), expected)  # cpu path is unchanged
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        # fp32 affine GroupNorm segfaults on torch 2.15+xpu without the workaround
        got = gn.to("xpu")(x.to("xpu")).cpu()
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
