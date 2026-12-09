# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

import pytest

from v2d.docker import backend, container


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("V2D_"):
            monkeypatch.delenv(key)


def _fake_host(monkeypatch, nvidia: bool, intel: bool):
    monkeypatch.setattr(backend, "has_nvidia", lambda: nvidia)
    monkeypatch.setattr(backend, "intel_render_nodes", lambda: ["/dev/dri/renderD128"] if intel else [])
    monkeypatch.setattr(backend, "_group_gid", lambda name, fallback=None: {"render": 992, "video": 44}[name])


def _run(monkeypatch, tmp_path, image="v2d_moge", gpus=True, env=None):
    calls = []
    monkeypatch.setattr(container.subprocess, "run", lambda cmd, check: calls.append(cmd))
    container.run_in_container(
        image=image, module="v2d.moge.lib.x",
        inputs={"video_path": str(tmp_path / "in.mp4")}, outputs={"out": str(tmp_path / "out" / "o.png")},
        gpus=gpus, env=env,
    )
    return calls[0]


@pytest.mark.parametrize("nvidia,intel,expected", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "xpu"), (False, False, "cpu"),
])
def test_auto_detect_prefers_cuda_then_xpu_then_cpu(monkeypatch, nvidia, intel, expected):
    _fake_host(monkeypatch, nvidia, intel)
    assert backend.resolve_backend() == expected


def test_explicit_and_per_stage_override(monkeypatch):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    monkeypatch.setenv("V2D_DEVICE", "cuda")
    assert backend.resolve_backend("sam3d") == "cuda"
    monkeypatch.setenv("V2D_DEVICE_SAM3D", "cpu")
    assert backend.resolve_backend("sam3d") == "cpu"
    assert backend.resolve_backend("moge") == "cuda"


def test_invalid_backend_rejected(monkeypatch):
    monkeypatch.setenv("V2D_DEVICE", "tpu")
    with pytest.raises(ValueError):
        backend.resolve_backend()


def test_cuda_command_unchanged(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=True, intel=False)
    cmd = _run(monkeypatch, tmp_path)
    assert cmd[:6] == ["docker", "run", "--rm", "--runtime=nvidia", "--gpus", "all"]
    assert cmd[6:10] == ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    assert "v2d_moge" in cmd and "v2d_moge:xpu" not in cmd
    assert not any(a.startswith("V2D_DEVICE") for a in cmd)


def test_xpu_command(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    monkeypatch.setenv("V2D_SYCL_CACHE", str(tmp_path / "sycl"))
    cmd = _run(monkeypatch, tmp_path)
    assert "--runtime=nvidia" not in cmd and "--gpus" not in cmd
    assert cmd[3:5] == ["--device", "/dev/dri"]
    assert cmd.count("--group-add") == 2 and "992" in cmd and "44" in cmd
    assert "V2D_DEVICE=xpu" in cmd and "ZE_AFFINITY_MASK=0" in cmd
    assert "SYCL_CACHE_PERSISTENT=1" in cmd
    assert f"{tmp_path / 'sycl'}:/sycl_cache" in cmd
    assert "v2d_moge:xpu" in cmd


def test_xpu_device_index_maps_to_affinity_mask(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    monkeypatch.setenv("V2D_SYCL_CACHE", str(tmp_path / "sycl"))
    monkeypatch.setenv("V2D_DEVICE_INDEX", "2")
    assert "ZE_AFFINITY_MASK=2" in _run(monkeypatch, tmp_path)


def test_caller_env_overrides_backend_env(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    monkeypatch.setenv("V2D_SYCL_CACHE", str(tmp_path / "sycl"))
    cmd = _run(monkeypatch, tmp_path, env={"ZE_AFFINITY_MASK": "1"})
    assert "ZE_AFFINITY_MASK=1" in cmd and "ZE_AFFINITY_MASK=0" not in cmd


def test_per_stage_cpu_keeps_image_flavor_without_device_flags(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    monkeypatch.setenv("V2D_DEVICE_MOGE", "cpu")
    cmd = _run(monkeypatch, tmp_path)
    assert "--device" not in cmd and "--gpus" not in cmd
    assert "V2D_DEVICE=cpu" in cmd and "v2d_moge:xpu" in cmd


def test_no_gpu_flags_when_gpus_false(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    cmd = _run(monkeypatch, tmp_path, gpus=False)
    assert "--device" not in cmd and not any(a.startswith("V2D_DEVICE") for a in cmd)


def test_image_ref_leaves_tagged_images_alone(monkeypatch):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    assert backend.image_ref("v2d_moge:custom") == "v2d_moge:custom"


def test_dockerfile_for(monkeypatch, tmp_path):
    (tmp_path / "Dockerfile").write_text("")
    assert backend.dockerfile_for(str(tmp_path), "xpu").endswith("Dockerfile")
    (tmp_path / "Dockerfile.xpu").write_text("")
    assert backend.dockerfile_for(str(tmp_path), "xpu").endswith("Dockerfile.xpu")
    assert backend.dockerfile_for(str(tmp_path), "cuda").endswith("Dockerfile")


def test_build_image_xpu_uses_shared_base(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    (tmp_path / "Dockerfile").write_text("")
    calls = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    backend.build_image("v2d_moge", str(tmp_path), "/ctx")
    cmd = calls[0]
    assert cmd[:4] == ["docker", "build", "-t", "v2d_moge:xpu"]
    assert "BASE_IMAGE=v2d_base:xpu" in cmd and "V2D_BACKEND=xpu" in cmd and cmd[-1] == "/ctx"


def test_build_image_cuda_command_unchanged(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=True, intel=False)
    (tmp_path / "Dockerfile").write_text("")
    calls = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    backend.build_image("v2d_moge", str(tmp_path), "/ctx")
    assert calls[0] == ["docker", "build", "-t", "v2d_moge", "-f", str(tmp_path / "Dockerfile"), "/ctx"]


def test_xpu_build_forwards_proxy_build_args(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    (tmp_path / "Dockerfile").write_text("")
    calls = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    backend.build_image("v2d_moge", str(tmp_path), "/ctx")
    assert "https_proxy=http://proxy.example:912" in calls[0]


def test_cuda_build_does_not_forward_proxy(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=True, intel=False)
    monkeypatch.setenv("https_proxy", "http://proxy.example:912")
    (tmp_path / "Dockerfile").write_text("")
    calls = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    backend.build_image("v2d_moge", str(tmp_path), "/ctx")
    assert not any("proxy" in a for a in calls[0])


def test_fork_context_resolution(monkeypatch, tmp_path):
    (tmp_path / "DROID-SLAM").mkdir()
    monkeypatch.setenv("V2D_FORKS_DIR", str(tmp_path))
    assert backend.fork_context("droid_slam", "DROID-SLAM") == str(tmp_path / "DROID-SLAM")
    assert backend.fork_context("lietorch") is None  # not cloned
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setenv("V2D_LIETORCH_SRC", str(other))
    assert backend.fork_context("lietorch") == str(other)


def test_xpu_build_passes_existing_fork_contexts_only(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=False, intel=True)
    forks = tmp_path / "forks"
    (forks / "DROID-SLAM").mkdir(parents=True)
    monkeypatch.setenv("V2D_FORKS_DIR", str(forks))
    (tmp_path / "Dockerfile").write_text("")
    calls = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    backend.build_image("v2d_droid_slam", str(tmp_path), "/ctx",
                        build_contexts={"droid_slam": "DROID-SLAM", "lietorch": "lietorch"})
    cmd = calls[0]
    assert f"droid_slam={forks / 'DROID-SLAM'}" in cmd
    assert not any(a.startswith("lietorch=") for a in cmd)


def test_cuda_build_ignores_fork_contexts(monkeypatch, tmp_path):
    _fake_host(monkeypatch, nvidia=True, intel=False)
    (tmp_path / "x").mkdir()
    monkeypatch.setenv("V2D_FORKS_DIR", str(tmp_path))
    (tmp_path / "Dockerfile").write_text("")
    calls = []
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    backend.build_image("v2d_moge", str(tmp_path), "/ctx", build_contexts={"x": "x"})
    assert "--build-context" not in calls[0]
