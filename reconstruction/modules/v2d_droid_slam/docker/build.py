# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.backend import build_image

IMAGE_NAME = "v2d_droid_slam"

current_dir = os.path.dirname(os.path.abspath(__file__))
module_dir = os.path.join(current_dir, "..")
root_dir = os.path.join(module_dir, "..")
# Intel-enabled forks consumed by Dockerfile.xpu as named build contexts (name -> dir under enabling/).
FORK_CONTEXTS = {"droid_slam": "DROID-SLAM", "lietorch": "lietorch"}


def build_docker_image() -> None:
    build_image(IMAGE_NAME, current_dir, root_dir, build_contexts=FORK_CONTEXTS)


if __name__ == "__main__":
    build_docker_image()
