# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workarounds for torch XPU bugs that GroundingDINO runs into."""
import torch
import torch.nn.functional as F

_patched = False


def _group_norm_forward(self, input):
    # torch 2.15.0+xpu segfaults in F.group_norm when both weight and bias are passed
    # (fp32 and bf16; fp16 is fine). Normalise without the affine part, then apply it.
    if input.device.type != "xpu" or self.weight is None or self.bias is None:
        return F.group_norm(input, self.num_groups, self.weight, self.bias, self.eps)
    out = F.group_norm(input, self.num_groups, None, None, self.eps)
    shape = (1, -1) + (1,) * (input.dim() - 2)
    return out * self.weight.view(shape) + self.bias.view(shape)


def patch_group_norm() -> None:
    """Idempotently route ``nn.GroupNorm`` through the workaround on XPU tensors."""
    global _patched
    if not _patched:
        torch.nn.GroupNorm.forward = _group_norm_forward
        _patched = True
