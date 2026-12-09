# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the shared Intel XPU base image ``v2d_base:xpu`` used by every ported module."""
import argparse
import os
import subprocess

from v2d.docker.backend import proxy_build_args

BASE_IMAGE = "v2d_base:xpu"
ONEAPI_IMAGE = "v2d_oneapi:xpu"
_here = os.path.dirname(os.path.abspath(__file__))
DOCKERFILE = os.path.join(_here, "base", "Dockerfile.xpu")
ONEAPI_DOCKERFILE = os.path.join(_here, "oneapi", "Dockerfile.xpu")


def build_base_image(build_args: dict[str, str] | None = None) -> None:
    cmd = ["docker", "build", "-t", BASE_IMAGE, "-f", DOCKERFILE, *proxy_build_args()]
    for key, value in (build_args or {}).items():
        cmd += ["--build-arg", f"{key}={value}"]
    cmd.append(os.path.join(_here, "base"))
    subprocess.run(cmd, check=True)


def build_oneapi_image() -> None:
    cmd = ["docker", "build", "-t", ONEAPI_IMAGE, "-f", ONEAPI_DOCKERFILE, *proxy_build_args(),
           "--build-arg", f"BASE_IMAGE={BASE_IMAGE}", os.path.join(_here, "oneapi")]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build v2d_base:xpu and v2d_oneapi:xpu")
    parser.add_argument("--build_arg", action="append", default=[], metavar="KEY=VALUE",
                        help="Forwarded to docker build, e.g. COMPUTE_RUNTIME_VERSION=26.35.39758.17")
    args = parser.parse_args()
    build_base_image(dict(item.split("=", 1) for item in args.build_arg))
    build_oneapi_image()
