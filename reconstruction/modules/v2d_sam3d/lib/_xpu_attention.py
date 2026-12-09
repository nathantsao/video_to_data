# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Variable-length attention for backends without flash-attn / xformers (Intel XPU, cpu).

sam-3d-objects' sparse attention packs several sequences (windows of voxels, or batch items)
into one ``[1, T, H, C]`` tensor and, for ``ATTN_BACKEND=sdpa``, calls ``masked_sdpa`` which builds
a dense ``[sum_q, sum_kv]`` additive block-diagonal mask. For a few tens of thousands of voxels
that mask alone is gigabytes and the math kernel then materialises ``H x T x T`` scores, so it
does not fit on a 32 GB card.

``varlen_sdpa`` is a drop-in replacement with the same signature and result, built from padding:

1. Sequences are sorted by length and greedily grouped so padding waste stays small and the
   per-group score tensor ``g * H * Lq * Lk`` stays under ``max_score_elems``.
2. Each group is gathered into a padded ``[g, H, L, C]`` batch with one vectorised index op
   (no per-sequence Python loops on the device).
3. Groups whose sequences all have the same length (the common case for full windows), and
   groups of a single sequence, run **unmasked**, so the fused SDPA kernel is eligible
   (flash/oneDNN on XPU, flash/mem-efficient on CUDA). Only ragged groups pass a boolean key
   padding mask; a mask forces the math kernel on XPU, which is why the score budget exists.
4. Valid rows are scattered back into the packed ``[T, H, C]`` output.

``install()`` rebinds ``masked_sdpa`` in the three upstream modules that imported it.
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

# Max elements of the per-group attention score tensor (g * H * Lq * Lk). 2**27 bf16 = 256 MiB;
# the math kernel may hold ~2-3 copies (scores, softmax, mask expand).
DEFAULT_MAX_SCORE_ELEMS = 1 << 27
# Maximum relative padding waste inside one group.
MAX_PAD_WASTE = 0.25


def _plan_groups(q_seqlen, kv_seqlen, heads: int, max_score_elems: int):
    """Partition sequence indices into groups to be padded together."""
    order = sorted(range(len(q_seqlen)), key=lambda i: (kv_seqlen[i], q_seqlen[i]))
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_q = cur_kv = 0
    for i in order:
        lq, lk = q_seqlen[i], kv_seqlen[i]
        if cur:
            new_q, new_kv = max(cur_q, lq), max(cur_kv, lk)
            members = len(cur) + 1
            used = sum(q_seqlen[j] * kv_seqlen[j] for j in cur) + lq * lk
            waste = 1.0 - used / (members * new_q * new_kv)
            if members * heads * new_q * new_kv <= max_score_elems and waste <= MAX_PAD_WASTE:
                cur.append(i)
                cur_q, cur_kv = new_q, new_kv
                continue
            groups.append(cur)
        cur, cur_q, cur_kv = [i], lq, lk
    if cur:
        groups.append(cur)
    return groups


def varlen_sdpa(q, k, v, q_seqlen, kv_seqlen, max_score_elems: int = DEFAULT_MAX_SCORE_ELEMS):
    """Block-diagonal attention over packed sequences.

    Args:
        q: ``[1, T_q, H, C]``; k: ``[1, T_kv, H, C]``; v: ``[1, T_kv, H, C_v]`` (packed).
        q_seqlen / kv_seqlen: per-sequence lengths (python ints) summing to ``T_q`` / ``T_kv``.

    Returns:
        ``[T_q, H, C_v]``, same as upstream ``masked_sdpa`` (batch dim removed).
    """
    q, k, v = q[0], k[0], v[0]
    t_q, heads, _ = q.shape
    out = q.new_empty(t_q, heads, v.shape[-1])
    q_seqlen = [int(x) for x in q_seqlen]
    kv_seqlen = [int(x) for x in kv_seqlen]
    q_start = _offsets(q_seqlen)
    kv_start = _offsets(kv_seqlen)

    if len(q_seqlen) == 1:
        out.copy_(_sdpa_hlc(q, k, v))
        return out

    for group in _plan_groups(q_seqlen, kv_seqlen, heads, max_score_elems):
        if len(group) == 1:
            i = group[0]
            qs, ks = slice(q_start[i], q_start[i] + q_seqlen[i]), slice(kv_start[i], kv_start[i] + kv_seqlen[i])
            out[qs] = _sdpa_hlc(q[qs], k[ks], v[ks])
            continue
        lq = [q_seqlen[i] for i in group]
        lk = [kv_seqlen[i] for i in group]
        max_q, max_kv = max(lq), max(lk)
        dev = q.device
        lq_t = torch.tensor(lq, device=dev)
        lk_t = torch.tensor(lk, device=dev)
        qpos = torch.arange(max_q, device=dev)[None, :]
        kpos = torch.arange(max_kv, device=dev)[None, :]
        qvalid = qpos < lq_t[:, None]  # [g, max_q]
        kvalid = kpos < lk_t[:, None]  # [g, max_kv]
        qidx = (torch.tensor([q_start[i] for i in group], device=dev)[:, None] + qpos).clamp_(max=t_q - 1)
        kidx = (torch.tensor([kv_start[i] for i in group], device=dev)[:, None] + kpos).clamp_(max=k.shape[0] - 1)
        qb = q[qidx].permute(0, 2, 1, 3)  # [g, H, max_q, C]
        kb = k[kidx].permute(0, 2, 1, 3)
        vb = v[kidx].permute(0, 2, 1, 3)
        ragged = any(x != max_kv for x in lk)
        mask = kvalid[:, None, None, :] if ragged else None  # True = attend
        ob = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask)  # [g, H, max_q, C_v]
        ob = ob.permute(0, 2, 1, 3)
        out[qidx[qvalid]] = ob[qvalid]
    return out


def _offsets(lens):
    off, acc = [], 0
    for n in lens:
        off.append(acc)
        acc += n
    return off


def _sdpa_hlc(q, k, v):
    """Unmasked SDPA on ``[L, H, C]`` tensors, returning ``[L, H, C_v]``."""
    o = F.scaled_dot_product_attention(
        q.permute(1, 0, 2)[None], k.permute(1, 0, 2)[None], v.permute(1, 0, 2)[None]
    )
    return o[0].permute(1, 0, 2)


_ATTN_MODULES = (
    "sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.masked_sdpa",
    "sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.full_attn",
    "sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.serialized_attn",
    "sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.windowed_attn",
)


def install() -> list[str]:
    """Rebind ``masked_sdpa`` to :func:`varlen_sdpa` in the upstream modules (after they import).

    Returns the names of the modules that were patched.
    """
    import importlib

    patched = []
    for name in _ATTN_MODULES:
        mod = sys.modules.get(name) or importlib.import_module(name)
        if hasattr(mod, "masked_sdpa"):
            mod.masked_sdpa = varlen_sdpa
            patched.append(name)
    return patched
