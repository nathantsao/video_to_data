# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Host-side accelerator backend selection for docker wrappers (no torch imports).

Maps the requested backend (``V2D_DEVICE`` / ``V2D_DEVICE_<MODULE>``, see
``v2d.common.device``) to ``docker run`` flags, container environment, volume
mounts and image tags.

* cuda: ``--runtime=nvidia --gpus all`` and the plain image tag (unchanged).
* xpu:  ``--device /dev/dri`` plus the render/video groups, ``ZE_AFFINITY_MASK``
        and a persistent SYCL kernel cache; images carry the ``:xpu`` tag.
* cpu:  no device flags.

``auto`` prefers CUDA when an NVIDIA driver is present (so existing setups are
unchanged), then an Intel GPU render node, then cpu.
"""
from __future__ import annotations

import glob
import grp
import os
import shutil
from pathlib import Path

from v2d.common.device import ENV_DEVICE, ENV_DEVICE_INDEX, requested_backend

XPU_TAG = "xpu"
INTEL_VENDOR_ID = "0x8086"
SYCL_CACHE_ENV = "V2D_SYCL_CACHE"
SYCL_CACHE_CONTAINER_DIR = "/sycl_cache"


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None or os.path.exists("/proc/driver/nvidia/version")


def intel_render_nodes() -> list[str]:
    nodes = []
    for node in sorted(glob.glob("/sys/class/drm/renderD*")):
        try:
            vendor = Path(node, "device", "vendor").read_text().strip()
        except OSError:
            continue
        if vendor == INTEL_VENDOR_ID:
            nodes.append(os.path.join("/dev/dri", os.path.basename(node)))
    return nodes


def has_intel_gpu() -> bool:
    return bool(intel_render_nodes())


def _detect() -> str:
    if has_nvidia():
        return "cuda"
    if has_intel_gpu():
        return "xpu"
    return "cpu"


def resolve_backend(module: str | None = None) -> str:
    """Backend for one stage: per-stage override, then ``V2D_DEVICE``, then auto-detect.

    ``module`` is the short module name, e.g. ``"sam3d"`` for ``V2D_DEVICE_SAM3D``.
    """
    want = requested_backend(module)
    return _detect() if want == "auto" else want


def host_flavor() -> str:
    """Which image flavor (``cuda`` or ``xpu``) is used on this host.

    Independent of per-stage CPU overrides: a stage forced to ``cpu`` runs in the
    same image flavor as the rest of the pipeline.
    """
    want = requested_backend()
    if want in ("cuda", "xpu"):
        return want
    return "xpu" if _detect() == "xpu" else "cuda"


def stage_name(image: str) -> str:
    """``v2d_sam3d`` / ``v2d_sam3d:xpu`` -> ``sam3d``."""
    return image.split(":")[0].removeprefix("v2d_")


def image_ref(image: str) -> str:
    """Image reference for the host flavor. CUDA tags are unchanged."""
    if ":" in image:
        return image
    return f"{image}:{XPU_TAG}" if host_flavor() == "xpu" else image


def _group_gid(name: str, fallback_path: str | None = None) -> int | None:
    try:
        return grp.getgrnam(name).gr_gid
    except KeyError:
        pass
    if fallback_path and os.path.exists(fallback_path):
        return os.stat(fallback_path).st_gid
    return None


def docker_device_args(backend: str) -> list[str]:
    """``docker run`` flags that expose the accelerator to the container."""
    if backend == "cuda":
        return ["--runtime=nvidia", "--gpus", "all"]
    if backend == "xpu":
        nodes = intel_render_nodes()
        args = ["--device", "/dev/dri", "--ipc=host"]
        render_gid = _group_gid("render", nodes[0] if nodes else None)
        video_gid = _group_gid("video")
        for gid in (render_gid, video_gid):
            if gid is not None:
                args += ["--group-add", str(gid)]
        return args
    return []


def sycl_cache_dir() -> str:
    return os.path.abspath(os.path.expanduser(os.environ.get(SYCL_CACHE_ENV, "~/.cache/v2d/sycl")))


def docker_env(backend: str) -> dict[str, str]:
    """Environment variables for the container (caller-supplied env takes precedence)."""
    # cuda: V2D_DEVICE is omitted so the command line stays identical to the pre-XPU one.
    # CUDA images only carry CUDA torch, so the container's "auto" already resolves to cuda.
    env = {} if backend == "cuda" else {ENV_DEVICE: backend}
    index = os.environ.get(ENV_DEVICE_INDEX)
    if backend == "xpu":
        # One card per container: keeps the persistent SYCL cache safe (it must not be
        # used with multi-card xccl) and avoids three-way contention on this host.
        env["ZE_AFFINITY_MASK"] = index if index else "0"
        env["SYCL_CACHE_PERSISTENT"] = "1"
        env["SYCL_CACHE_DIR"] = SYCL_CACHE_CONTAINER_DIR
    elif backend == "cuda":
        if index:
            env["CUDA_VISIBLE_DEVICES"] = index
    return env


def docker_volumes(backend: str) -> list[str]:
    """Extra ``-v`` mounts (``host:container``) required by the backend."""
    if backend == "xpu":
        host_dir = sycl_cache_dir()
        os.makedirs(host_dir, exist_ok=True)
        return [f"{host_dir}:{SYCL_CACHE_CONTAINER_DIR}"]
    return []


def docker_accelerator_args(image: str, gpus: bool = True, env: dict[str, str] | None = None) -> list[str]:
    """Complete accelerator-related ``docker run`` arguments for hand-built commands.

    Returns device flags, ``-e`` entries and ``-v`` mounts for ``image``'s stage
    (empty when ``gpus`` is False). ``env`` entries override the backend defaults.
    """
    if not gpus:
        return []
    backend = resolve_backend(stage_name(image))
    args = docker_device_args(backend)
    merged = {**docker_env(backend), **(env or {})}
    for key, value in merged.items():
        args += ["-e", f"{key}={value}"]
    for vol in docker_volumes(backend):
        args += ["-v", vol]
    return args


def dockerfile_for(docker_dir: str, backend: str | None = None) -> str:
    """``Dockerfile.xpu`` when the module ships one and the flavor is xpu, else ``Dockerfile``."""
    flavor = backend or host_flavor()
    xpu_file = os.path.join(docker_dir, "Dockerfile.xpu")
    if flavor == "xpu" and os.path.exists(xpu_file):
        return xpu_file
    return os.path.join(docker_dir, "Dockerfile")


PROXY_VARS = ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")


def proxy_build_args() -> list[str]:
    """``--build-arg`` entries forwarding the host proxy settings.

    ``docker build`` does not inherit proxy variables, so apt/pip/git steps (and
    ``add-apt-repository`` for the Intel graphics PPA) fail behind a corporate proxy.
    These are Docker's predefined proxy ARGs; they are not persisted in the image env.
    """
    args: list[str] = []
    for name in PROXY_VARS:
        value = os.environ.get(name)
        if not value:
            continue
        if name.lower() == "no_proxy":
            # Intel hosts (apt.repos.intel.com, the oneAPI key) must go through the proxy from inside the build.
            value = ",".join(e for e in value.split(",") if e.strip() and ".intel.com" not in e.strip().lower())
            if not value:
                continue
        args += ["--build-arg", f"{name}={value}"]
    return args


def proxy_env_args() -> list[str]:
    """``-e`` entries forwarding host proxy settings to a container that downloads files."""
    args: list[str] = []
    for name in PROXY_VARS:
        if os.environ.get(name):
            args += ["-e", f"{name}={os.environ[name]}"]
    return args


FORKS_DIR_ENV = "V2D_FORKS_DIR"


def forks_dir() -> Path:
    """Directory holding local Intel-enabled forks of third-party dependencies.

    ``$V2D_FORKS_DIR`` or, by default, the ``enabling/`` directory that contains this monorepo
    checkout (``enabling/video_to_data/reconstruction/modules/v2d_docker/backend.py``).
    """
    env = os.environ.get(FORKS_DIR_ENV)
    return Path(env).expanduser() if env else Path(__file__).resolve().parents[4]


def fork_context(name: str, directory: str | None = None) -> str | None:
    """Local checkout path of a forked dependency, or None when it is not available.

    ``name`` is the Docker named-context name (e.g. ``droid_slam``); ``directory`` is the
    checkout's directory name under the forks dir (default: ``name``). ``$V2D_<NAME>_SRC``
    overrides the location.
    """
    env = os.environ.get(f"V2D_{name.upper()}_SRC")
    path = Path(env).expanduser() if env else forks_dir() / (directory or name)
    return str(path) if path.is_dir() else None


def build_context_args(build_contexts: dict[str, str] | None) -> list[str]:
    """``--build-context name=path`` entries for the forks that exist locally.

    ``build_contexts`` maps the Docker named-context name to the fork's directory name. A named
    context overrides a same-named stage in the Dockerfile, so Dockerfiles define a fallback
    stage (a ``git clone`` at a pinned ref) with that name and use ``COPY --from=<name>``;
    machines without the local fork simply build from the fallback.
    """
    args: list[str] = []
    for name, directory in (build_contexts or {}).items():
        path = fork_context(name, directory)
        if path:
            args += ["--build-context", f"{name}={path}"]
    return args


def build_image(
    image_name: str,
    docker_dir: str,
    context_dir: str,
    build_contexts: dict[str, str] | None = None,
) -> None:
    """``docker build`` for the host flavor.

    cuda keeps the exact existing command. xpu builds ``<image>:xpu`` from the shared
    ``v2d_base:xpu`` image (via ``--build-arg BASE_IMAGE``), unless the module has its own
    ``Dockerfile.xpu``. ``build_contexts`` (xpu only) passes local forks of third-party
    dependencies as named build contexts, see ``build_context_args``.
    """
    import subprocess

    flavor = host_flavor()
    dockerfile = dockerfile_for(docker_dir, flavor)
    cmd = ["docker", "build", "-t", image_ref(image_name), "-f", dockerfile]
    if flavor == "xpu":
        cmd += proxy_build_args()
        cmd += build_context_args(build_contexts)
        cmd += ["--build-arg", "V2D_BACKEND=xpu"]
        if os.path.basename(dockerfile) == "Dockerfile":
            cmd += ["--build-arg", f"BASE_IMAGE=v2d_base:{XPU_TAG}"]
    cmd.append(context_dir)
    subprocess.run(cmd, check=True)
