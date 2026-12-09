# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.backend import build_image
from v2d.geocalib.docker._config import IMAGE_NAME


current_dir = os.path.dirname(os.path.abspath(__file__))
module_dir = os.path.join(current_dir, "..")
root_dir = os.path.join(module_dir, "..")


def build_docker_image() -> None:
    build_image(IMAGE_NAME, current_dir, root_dir)


if __name__ == "__main__":
    build_docker_image()

