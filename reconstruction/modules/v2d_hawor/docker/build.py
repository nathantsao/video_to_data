# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.backend import build_image

IMAGE_NAME = "v2d_hawor"

current_dir = os.path.dirname(os.path.abspath(__file__))
module_dir = os.path.join(current_dir, "..")
root_dir = os.path.join(module_dir, "..")


def build_docker_image() -> None:
    # xpu hosts build Dockerfile.xpu (tag v2d_hawor:xpu); other hosts build Dockerfile.
    # Local Intel forks of DROID-SLAM and lietorch are used when present, else the Dockerfile clones them.
    build_image(
        IMAGE_NAME,
        current_dir,
        root_dir,
        build_contexts={"droid_slam": "DROID-SLAM", "lietorch": "lietorch"},
    )


if __name__ == "__main__":
    build_docker_image()
