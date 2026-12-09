# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pure-torch SubMConv3d must equal a dense conv3d evaluated at the active sites.

spconv itself is CUDA-only and unavailable here, so the ground truth is ``F.conv3d`` with the
spconv 2.x weight layout ``[C_out, k, k, k, C_in]`` permuted to ``[C_out, C_in, k, k, k]``.
"""
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from v2d.sam3d.lib import _xpu_spconv as sp


def _random_sparse(device, batch=2, shape=(10, 9, 11), density=0.15, channels=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(batch, *shape, generator=g) < density
    mask[:, 0, 0, 0] = True  # make sure the border is exercised
    mask[:, -1, -1, -1] = True
    idx = mask.nonzero().int()  # (b, x, y, z), lexicographic == batch contiguous
    feats = torch.randn(idx.shape[0], channels, generator=g)
    return sp.SparseConvTensor(feats.to(device), idx.to(device), list(shape), batch)


def _dense_reference(x, conv):
    dense = x.dense()  # [B, C, X, Y, Z], zeros at inactive sites
    k, d = conv.kernel_size, conv.dilation
    w = conv.weight.permute(0, 4, 1, 2, 3).contiguous()
    out = F.conv3d(dense, w, conv.bias, padding=d * (k // 2), dilation=d)
    i = x.indices.long()
    return out[i[:, 0], :, i[:, 1], i[:, 2], i[:, 3]]


@pytest.mark.parametrize("kernel,dilation", [(1, 1), (3, 1), (3, 2), (5, 1)])
@pytest.mark.parametrize("bias", [True, False])
def test_subm_conv_matches_dense_conv3d(device, kernel, dilation, bias):
    torch.manual_seed(1)
    x = _random_sparse(device)
    conv = sp.SubMConv3d(5, 7, kernel, dilation=dilation, bias=bias).to(device)
    if bias:
        torch.nn.init.normal_(conv.bias)
    with torch.no_grad():
        out = conv(x)
        ref = _dense_reference(x, conv)
    assert out.features.shape == (x.features.shape[0], 7)
    assert torch.equal(out.indices, x.indices)
    torch.testing.assert_close(out.features, ref, rtol=1e-4, atol=1e-5)


def test_subm_conv_row_chunking_is_exact(device, monkeypatch):
    torch.manual_seed(2)
    x = _random_sparse(device)
    conv = sp.SubMConv3d(5, 6, 3).to(device)
    with torch.no_grad():
        full = conv(x).features
        monkeypatch.setattr(sp, "_GATHER_BUDGET", 27 * 5 * 7)  # 7 rows per chunk
        chunked = conv(_random_sparse(device)).features
    torch.testing.assert_close(chunked, full, rtol=1e-5, atol=1e-6)


def test_indice_key_cache_is_reused_and_validated(device):
    x = _random_sparse(device)
    a = sp.SubMConv3d(5, 5, 3, indice_key="res_64").to(device)
    b = sp.SubMConv3d(5, 5, 3, indice_key="res_64").to(device)
    with torch.no_grad():
        y = a(x)
        assert ("res_64", 3, 1) in x.indice_dict
        z = b(y)  # same indices -> cache hit
        ref = _dense_reference(y, b)
        torch.testing.assert_close(z.features, ref, rtol=1e-4, atol=1e-5)
        # different coordinates under the same key must not reuse a stale table
        other = _random_sparse(device, seed=5)
        other.indice_dict = x.indice_dict
        out = a(other)
        torch.testing.assert_close(out.features, _dense_reference(other, a), rtol=1e-4, atol=1e-5)


def test_batch_samples_do_not_leak(device):
    # Two identical samples in the batch must give identical outputs: no cross-batch neighbours.
    torch.manual_seed(3)
    one = _random_sparse(device, batch=1, seed=7)
    idx = torch.cat([one.indices, one.indices + torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)])
    feats = torch.cat([one.features, one.features])
    x = sp.SparseConvTensor(feats, idx, one.spatial_shape, 2)
    conv = sp.SubMConv3d(5, 4, 3).to(device)
    with torch.no_grad():
        out = conv(x).features
    n = one.features.shape[0]
    torch.testing.assert_close(out[:n], out[n:], rtol=1e-5, atol=1e-6)


def test_bf16_autocast_close_to_fp32(device):
    if device.type == "cpu":
        pytest.skip("CPU bf16 autocast linear is exercised on accelerators")
    torch.manual_seed(4)
    x = _random_sparse(device)
    conv = sp.SubMConv3d(5, 7, 3).to(device)
    with torch.no_grad():
        ref = conv(x).features
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = conv(x).features
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)


def test_strided_conv_is_explicitly_unsupported():
    with pytest.raises(NotImplementedError):
        sp.SparseConv3d(4, 4, 3, stride=2)
    with pytest.raises(NotImplementedError):
        sp.SparseInverseConv3d(4, 4, 3)


def test_install_registers_spconv_pytorch_namespace():
    import importlib
    import sys

    saved = {k: sys.modules.get(k) for k in ("spconv", "spconv.pytorch")}
    try:
        sp.install()
        mod = importlib.import_module("spconv.pytorch")
        assert mod.SubMConv3d is sp.SubMConv3d and mod.SparseConvTensor is sp.SparseConvTensor
        assert mod.ConvAlgo.Native.name == "Native"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
