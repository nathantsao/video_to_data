# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-fetch WiLoR weights into ``<weights_dir>/pretrained_models/``.

The pipeline auto-downloads its four files (mano_mean_params.npz,
MANO_RIGHT.pkl, wilor_final.ckpt, detector.pt) on first instantiation; the
``wilor_pretrained_dir`` kwarg redirects them out of the package dir into a
user-writable location. Running this once primes the cache so subsequent
runs are offline.
"""

import argparse
import os


def run_download(weights_dir: str) -> None:
    os.makedirs(weights_dir, exist_ok=True)
    print(f"  Downloading WiLoR weights → {weights_dir}/pretrained_models/")
    from v2d.wilor.lib._wilor import get_pipeline

    get_pipeline(weights_dir)
    print(f"  Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights_dir", required=True)
    args = parser.parse_args()
    run_download(args.weights_dir)
