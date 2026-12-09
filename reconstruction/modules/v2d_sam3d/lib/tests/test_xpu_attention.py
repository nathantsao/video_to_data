# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``varlen_sdpa`` must equal per-sequence attention (the definition of block-diagonal attention)."""
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from v2d.sam3d.lib import _xpu_attention as xa


def _reference(q, k, v, q_seqlen, kv_seqlen):
    outs, qs, ks = [], 0, 0
    for lq, lk in zip(q_seqlen, kv_seqlen):
        o = F.scaled_dot_product_attention(
            q[0, qs : qs + lq].permute(1, 0, 2)[None],
            k[0, ks : ks + lk].permute(1, 0, 2)[None],
            v[0, ks : ks + lk].permute(1, 0, 2)[None],
        )
        outs.append(o[0].permute(1, 0, 2))
        qs += lq
        ks += lk
    return torch.cat(outs, dim=0)


def _inputs(device, q_seqlen, kv_seqlen, heads=4, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, sum(q_seqlen), heads, dim, generator=g).to(device)
    k = torch.randn(1, sum(kv_seqlen), heads, dim, generator=g).to(device)
    v = torch.randn(1, sum(kv_seqlen), heads, dim, generator=g).to(device)
    return q, k, v


CASES = {
    "uniform": ([8] * 6, [8] * 6),
    "ragged_self": ([5, 8, 3, 8, 1, 7, 8, 2], [5, 8, 3, 8, 1, 7, 8, 2]),
    "single": ([37], [37]),
    "cross": ([6, 9, 4], [11, 11, 11]),
    "cross_ragged": ([6, 9, 4, 7], [3, 11, 8, 2]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_per_sequence_reference(device, name):
    q_len, kv_len = CASES[name]
    q, k, v = _inputs(device, q_len, kv_len)
    with torch.no_grad():
        out = xa.varlen_sdpa(q, k, v, q_len, kv_len)
        ref = _reference(q, k, v, q_len, kv_len)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("budget", [1, 4 * 8 * 8, 4 * 8 * 8 * 3])
def test_score_budget_splits_groups_without_changing_result(device, budget):
    q_len = [5, 8, 3, 8, 1, 7, 8, 2]
    q, k, v = _inputs(device, q_len, q_len, seed=3)
    with torch.no_grad():
        out = xa.varlen_sdpa(q, k, v, q_len, q_len, max_score_elems=budget)
        ref = _reference(q, k, v, q_len, q_len)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_group_plan_respects_budget_and_padding_waste():
    lens = [3, 3, 4, 40, 41, 100]
    groups = xa._plan_groups(lens, lens, heads=2, max_score_elems=10**9)
    assert sorted(i for g in groups for i in g) == list(range(len(lens)))
    for g in groups:
        longest = max(lens[i] for i in g)
        used = sum(lens[i] ** 2 for i in g)
        assert 1 - used / (len(g) * longest**2) <= xa.MAX_PAD_WASTE + 1e-9
    tiny = xa._plan_groups(lens, lens, heads=2, max_score_elems=1)
    assert all(len(g) == 1 for g in tiny)


def test_matches_upstream_masked_sdpa_formula(device):
    # Same math as upstream masked_sdpa (dense additive block-diagonal mask), on a tiny case.
    q_len = [4, 6, 3]
    q, k, v = _inputs(device, q_len, q_len, seed=9)
    total = sum(q_len)
    mask = torch.full((total, total), float("-inf"), device=device)
    s = 0
    for n in q_len:
        mask[s : s + n, s : s + n] = 0
        s += n
    ref = F.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), attn_mask=mask[None, None]
    ).permute(0, 2, 1, 3)[0]
    with torch.no_grad():
        out = xa.varlen_sdpa(q, k, v, q_len, q_len)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
