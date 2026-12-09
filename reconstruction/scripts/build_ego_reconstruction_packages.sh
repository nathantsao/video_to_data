#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build only Docker images required by run_ego_reconstruction.py.
#
# Run from reconstruction/ or repo root. Requires Docker, plus either the NVIDIA Container
# Toolkit (CUDA) or an Intel GPU with /dev/dri (XPU). The backend follows V2D_DEVICE
# (xpu|cuda|auto; auto prefers CUDA). On XPU the shared v2d_base:xpu image is built first and
# the ego_hand_reconstruction and hand_alignment images are not built (CUDA-only).
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
# Build modules with the same interpreter environment that runs run_e2e.sh.
PYTHON_BIN="${PYTHON:-python3}"

# The E2E HaMeR route omits unrelated HAWOR and DynHaMR images to limit disk use.
# Keep `all` as the backward-compatible default for standalone callers.
MODE="all"
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 2 || "$1" != "--mode" ]]; then
    echo "Usage: $0 [--mode all|hamer]" >&2
    exit 2
  fi
  MODE="$2"
fi

case "$MODE" in
  all)
    MODULES=(anycalib moge grounding_dino sam2 sam3d foundation_pose hamer wilor hawor geocalib droid_slam gsplat_refinement)
    ;;
  hamer)
    MODULES=(anycalib moge grounding_dino sam2 sam3d foundation_pose hamer wilor geocalib droid_slam gsplat_refinement)
    ;;
  *)
    echo "Unknown mode: $MODE (expected all or hamer)" >&2
    exit 2
    ;;
esac

FLAVOR="$("$PYTHON_BIN" -c 'from v2d.docker.backend import host_flavor; print(host_flavor())')"
if [[ "$FLAVOR" == "xpu" ]]; then
  echo "Building shared XPU images v2d_base:xpu and v2d_oneapi:xpu..."
  "$PYTHON_BIN" -m v2d.docker.build_base
fi

for module in "${MODULES[@]}"; do
  echo "Building v2d_${module}..."
  "$PYTHON_BIN" -m "v2d.${module}.docker.build"
done

# The legacy ViPE/DynHaMR pipeline and its alignment adapter are not used by
# the HaMeR path. Keep them in the standalone full-build mode.
if [[ "$MODE" == "all" && "$FLAVOR" != "xpu" ]]; then
  echo "Building v2d_ego_hand_reconstruction..."
  "$PYTHON_BIN" modules/v2d_ego_hand_reconstruction/docker/build.py
  echo "Building v2d_hand_alignment..."
  "$PYTHON_BIN" modules/v2d_hand_alignment/docker/build.py
fi

echo "Ego reconstruction containers built successfully (mode: $MODE)."
