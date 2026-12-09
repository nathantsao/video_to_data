# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import subprocess

from v2d.docker.backend import build_image, host_flavor

IMAGE_NAME = "v2d_cari4d"
# Intel-enabled fork consumed by Dockerfile.xpu as a named build context (name -> dir under enabling/).
FORK_CONTEXTS = {"nvdiffrast": "nvdiffrast"}


def build_docker_image() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    modules_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
    if host_flavor() == "xpu":
        # Picks Dockerfile.xpu (tag v2d_cari4d:xpu) on Intel XPU hosts.
        build_image(IMAGE_NAME, current_dir, modules_dir, build_contexts=FORK_CONTEXTS)
        return
    dockerfile = os.path.join(current_dir, "Dockerfile")
    subprocess.run(["docker", "build", "-t", "v2d_cari4d:latest", "-f", dockerfile, modules_dir], check=True)


if __name__ == "__main__":
    build_docker_image()
