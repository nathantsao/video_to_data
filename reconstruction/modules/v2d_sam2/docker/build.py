# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.backend import build_image

IMAGE_NAME = "v2d_sam2"

current_dir = os.path.dirname(os.path.abspath(__file__))

module_dir = os.path.join(current_dir, "..")
root_dir = os.path.join(module_dir, "..")
lib_dir = os.path.join(module_dir, "lib")

dockerfile_path = os.path.join(current_dir, "Dockerfile")

print(os.path.abspath(module_dir))
print(os.path.abspath(lib_dir))
print(os.path.abspath(dockerfile_path))
print(os.path.abspath(root_dir))

def build_docker_image() -> None:
    build_image(IMAGE_NAME, current_dir, root_dir)

if __name__ == "__main__":
    build_docker_image()
