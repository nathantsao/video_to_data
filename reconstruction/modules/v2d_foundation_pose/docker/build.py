# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.backend import build_image

IMAGE_NAME = "v2d_foundation_pose"
# Intel-enabled fork consumed by Dockerfile.xpu as a named build context (name -> dir under enabling/).
FORK_CONTEXTS = {"nvdiffrast": "nvdiffrast"}

current_dir = os.path.dirname(os.path.abspath(__file__))
module_dir = os.path.join(current_dir, "..")
root_dir = os.path.join(module_dir, "..")

def build_docker_image() -> None:
    # Picks Dockerfile.xpu (tag v2d_foundation_pose:xpu) on Intel XPU hosts, Dockerfile otherwise.
    build_image(IMAGE_NAME, current_dir, root_dir, build_contexts=FORK_CONTEXTS)

if __name__ == "__main__":
    build_docker_image()
