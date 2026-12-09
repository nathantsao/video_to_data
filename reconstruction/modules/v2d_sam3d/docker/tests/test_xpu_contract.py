# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side checks for the XPU packaging of v2d_sam3d (no docker, no torch)."""
import subprocess
from pathlib import Path

import pytest

_DOCKER_DIR = Path(__file__).parents[1]
_XPU = (_DOCKER_DIR / "Dockerfile.xpu").read_text()
_PATCHES = sorted((_DOCKER_DIR / "patches" / "xpu").glob("*.patch"))


def test_xpu_dockerfile_builds_no_cuda_extensions():
    # The CUDA Dockerfile keeps these; the XPU one must not (no nvcc / CUDA runtime exists).
    for forbidden in ("kaolin", "nvdiffrast", "cumm", "spconv-cu", "flash-attn==", "TORCH_CUDA_ARCH_LIST", "CUDA_HOME"):
        lines = [l for l in _XPU.splitlines() if forbidden in l and not l.lstrip().startswith("#")]
        assert not lines, f"{forbidden} must not be installed in Dockerfile.xpu: {lines}"


def test_xpu_dockerfile_uses_base_image_and_guards_torch():
    assert "ARG BASE_IMAGE=v2d_base:xpu" in _XPU
    assert "FROM ${BASE_IMAGE}" in _XPU
    assert "endswith('+xpu')" in _XPU
    # pytorch3d is a CPU-only build and needs torch at build time
    assert "FORCE_CUDA=0" in _XPU and "--no-build-isolation" in _XPU
    assert "ENV ATTN_BACKEND=sdpa" in _XPU and "ENV SPARSE_ATTN_BACKEND=sdpa" in _XPU
    # device-specific edits to third-party code are pinned patches, never sed in the Dockerfile
    code = [l for l in _XPU.splitlines() if not l.lstrip().startswith("#")]
    assert not [l for l in code if l.split() and "sed" in l.split()], "no sed on third-party code"
    assert "git apply" in _XPU


def test_xpu_dockerfile_keeps_the_egl_contract():
    for dependency in ("libgles2", "libxrender1", "pyrender==0.1.45", "pyglet==2.1.15", "networkx"):
        assert dependency in _XPU
    assert "ENV PYOPENGL_PLATFORM=egl" in _XPU


def test_dockerfile_xpu_ignore_keeps_patches_in_context():
    ignore = (_DOCKER_DIR / "Dockerfile.xpu.dockerignore").read_text().splitlines()
    assert "!v2d_sam3d/docker/patches/" in ignore


@pytest.mark.parametrize("patch", _PATCHES, ids=lambda p: p.name)
def test_patches_are_well_formed(patch):
    text = patch.read_text()
    assert text.startswith("diff --git ")
    # a patch must apply to something: validate syntax without a tree via --stat
    result = subprocess.run(["git", "apply", "--stat"], input=text, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_wrappers_use_backend_helpers():
    for name in ("run_shell.py", "run_download_weights.py", "build.py", "run_image_to_mesh.py", "run_render_debug_image.py"):
        text = (_DOCKER_DIR / name).read_text()
        assert "--gpus" not in text and "--runtime=nvidia" not in text, name
    assert "image_ref" in (_DOCKER_DIR / "run_shell.py").read_text()
    assert "proxy_env_args" in (_DOCKER_DIR / "run_download_weights.py").read_text()
    assert "build_image" in (_DOCKER_DIR / "build.py").read_text()
