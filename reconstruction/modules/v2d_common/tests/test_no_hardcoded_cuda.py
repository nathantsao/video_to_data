# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ratchet: ported modules must route device selection through ``v2d.common.device``.

A literal ``"cuda"`` / ``.cuda()`` / ``torch.cuda.*`` in lib code silently breaks XPU (and a
missed ``autocast(device_type="cuda")`` silently runs XPU tensors in fp32). Add a module to
``PORTED_MODULES`` once its lib code is ported; vendored third-party trees are excluded.
"""
import re
from pathlib import Path

import pytest

MODULES_DIR = Path(__file__).resolve().parents[2]

PORTED_MODULES = [
    "v2d_moge",
    "v2d_anycalib",
    "v2d_geocalib",
    "v2d_droid_slam",
    "v2d_mv_postprocess",
    "v2d_sam3d_body",
]

# Third-party trees vendored into a module are reviewed separately (patches under docker/patches/xpu).
VENDORED_DIRS = {"FoundationPose", "thirdparty", "vendor"}

FORBIDDEN = re.compile(
    r"""\.cuda\(|torch\.cuda\.|["']cuda(:\d+)?["']|device_type\s*=\s*["']cuda["']|\.is_cuda\b|cudnn\."""
)


def _lib_sources(module: str):
    for path in sorted((MODULES_DIR / module / "lib").rglob("*.py")):
        if VENDORED_DIRS.intersection(path.parts) or "tests" in path.parts:
            continue
        yield path


@pytest.mark.parametrize("module", PORTED_MODULES)
def test_ported_module_has_no_hardcoded_cuda(module):
    offenders = []
    for path in _lib_sources(module):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(MODULES_DIR)}:{lineno}: {line.strip()}")
    assert not offenders, "Hard-coded CUDA; use v2d.common.device:\n" + "\n".join(offenders)


@pytest.mark.parametrize("module", PORTED_MODULES)
def test_ported_module_docker_wrappers_have_no_nvidia_flags(module):
    offenders = []
    for path in sorted((MODULES_DIR / module / "docker").glob("*.py")):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if "--gpus" in line or "--runtime=nvidia" in line:
                offenders.append(f"{path.relative_to(MODULES_DIR)}:{lineno}: {line.strip()}")
    assert not offenders, "Use v2d.docker.backend instead of NVIDIA-only docker flags:\n" + "\n".join(offenders)
