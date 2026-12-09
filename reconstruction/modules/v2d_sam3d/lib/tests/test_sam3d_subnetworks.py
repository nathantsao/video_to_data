# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random-weight forward passes of the real sam-3d-objects sparse networks, device vs CPU.

Needs the sam3d image (``sam3d_objects`` + torch). No checkpoints are involved: weights are random
(zero-initialised output layers are re-randomised), so this checks that the spconv shim, the varlen
SDPA, FlexiCubes and the swin/full sparse attention run and agree across backends.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sam3d_objects")

from v2d.sam3d.lib import _xpu_compat

_BACKEND = _xpu_compat.prepare_backend()
from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp  # noqa: E402

_xpu_compat.finalize_backend(_BACKEND)

from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_flow import SLatFlowModel  # noqa: E402
from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_vae.base import SparseTransformerBase  # noqa: E402
from sam3d_objects.model.backbone.tdfy_dit.models.structured_latent_vae.decoder_mesh import SLatMeshDecoder  # noqa: E402


def _devices():
    out = [torch.device("cpu")]
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        out.append(torch.device("xpu"))
    return out


def _sparse_input(device, channels, resolution=8, density=0.12, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(resolution, resolution, resolution, generator=g) < density
    xyz = mask.nonzero()
    coords = torch.cat([torch.zeros(xyz.shape[0], 1, dtype=torch.long), xyz], dim=1).int()
    feats = torch.randn(coords.shape[0], channels, generator=g)
    return coords.to(device), feats.to(device)


def _randomise_zero_params(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if bool((p == 0).all()):
                p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p.device))


def _build_decoder(attn_mode, window_size):
    torch.manual_seed(0)
    model = SLatMeshDecoder(
        resolution=8,
        model_channels=64,
        latent_channels=8,
        num_blocks=2,
        num_head_channels=32,
        attn_mode=attn_mode,
        window_size=window_size,
        representation_config={"use_color": True},
        device="cpu",
    ).eval()
    _randomise_zero_params(model)
    return model


def _decoder_features(model, device):
    coords, feats = _sparse_input(device, 8)
    x = sp.SparseTensor(feats=feats, coords=coords)
    with torch.no_grad():
        h = SparseTransformerBase.forward(model, x)  # transformer torso
        for block in model.upsample:
            h = block(h)
        h = model.out_layer(h.type(x.dtype))
    return h.feats.float().cpu(), h.coords.cpu()


@pytest.mark.parametrize("attn_mode,window", [("swin", 4), ("full", None)])
def test_mesh_decoder_features_match_cpu(attn_mode, window):
    ref_model = _build_decoder(attn_mode, window)
    ref_feats, ref_coords = _decoder_features(ref_model, torch.device("cpu"))
    assert ref_feats.shape[1] == ref_model.out_channels and torch.isfinite(ref_feats).all()
    for device in _devices()[1:]:
        model = _build_decoder(attn_mode, window).to(device)
        feats, coords = _decoder_features(model, device)
        assert torch.equal(coords, ref_coords)
        torch.testing.assert_close(feats, ref_feats, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", _devices(), ids=str)
def test_mesh_decoder_extracts_a_mesh(device):
    model = _build_decoder("swin", 4).to(device)
    coords, feats = _sparse_input(device, 8)
    x = sp.SparseTensor(feats=feats, coords=coords)
    with torch.no_grad():
        meshes = model(x)
    assert len(meshes) == 1
    mesh = meshes[0]
    assert mesh.vertices.device.type == device.type
    assert mesh.vertices.shape[1] == 3 and mesh.faces.shape[1] == 3
    assert mesh.faces.shape[0] > 0, "random decoder should still produce some surface"
    assert torch.isfinite(mesh.vertices.float()).all()


def _build_flow(seed=0):
    torch.manual_seed(seed)
    model = SLatFlowModel(
        resolution=8,
        in_channels=8,
        model_channels=64,
        cond_channels=32,
        out_channels=8,
        num_blocks=2,
        num_head_channels=32,
        num_io_res_blocks=1,
        io_block_channels=[16],
        patch_size=2,
        qk_rms_norm=True,
        qk_rms_norm_cross=True,
    ).eval()
    _randomise_zero_params(model)
    return model


def _flow_out(model, device, cond_len=11):
    coords, feats = _sparse_input(device, 8, seed=3)
    x = sp.SparseTensor(feats=feats, coords=coords)
    t = torch.tensor([0.37], device=device)
    cond = torch.randn(1, cond_len, 32, generator=torch.Generator().manual_seed(5)).to(device)
    with torch.no_grad():
        return model(x, t, cond).feats.float().cpu()


def test_slat_flow_full_attention_matches_cpu():
    ref = _flow_out(_build_flow(), torch.device("cpu"))
    assert torch.isfinite(ref).all() and ref.abs().max() > 0
    for device in _devices()[1:]:
        out = _flow_out(_build_flow().to(device), device)
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", _devices()[1:], ids=str)
def test_slat_flow_bf16_autocast_close_to_fp32(device):
    from v2d.common.device import autocast

    model = _build_flow().to(device)
    ref = _flow_out(model, device)
    with autocast(torch.bfloat16):
        out = _flow_out(model, device)
    assert torch.isfinite(out).all()
    rel = (out - ref).abs().max() / ref.abs().max().clamp(min=1e-6)
    assert rel < 0.1, rel
