#!/usr/bin/env python3
"""Stage an MV-HOI reconstruction as a SOMA input folder.

Links the MV-HOI outputs into ``<reconstructed_root>/<sequence_id>/`` in the
layout read by ``soma_loader_probe.py`` and ``soma_to_g1.py``:

- ``soma_params.npz``           <- sam3d_body/export_soma/soma_params.npz
- ``poses.npy``                 <- foundation_pose/poses.npy (OpenCV camera frame)
- ``object_mesh/``              <- preprocess/object_mesh/ (output_aligned.glb)
- ``ground_plane.json``         <- postprocess/ground_plane/ (optional)
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECONSTRUCTED_ROOT = REPO_ROOT / "reconstructed_data"

SOMA_PARAMS_REL = Path("sam3d_body/export_soma/soma_params.npz")
POSES_REL = Path("foundation_pose/poses.npy")
OBJECT_MESH_DIR_REL = Path("preprocess/object_mesh")
OBJECT_MESH_FILE = "output_aligned.glb"
GROUND_PLANE_REL = Path("postprocess/ground_plane/ground_plane.json")


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"MV-HOI output missing: {path}")
    return path


def _link(dest: Path, target: Path) -> None:
    if dest.is_symlink() or dest.is_file():
        dest.unlink()
    elif dest.exists():
        raise FileExistsError(f"Refusing to replace non-link path: {dest}")
    dest.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def stage(mv_output_dir: Path, dest_dir: Path) -> Path:
    """Create ``dest_dir`` with symlinks to the MV-HOI SOMA inputs."""
    mv_output_dir = Path(mv_output_dir)
    dest_dir = Path(dest_dir)

    soma_params = _require(mv_output_dir / SOMA_PARAMS_REL)
    poses = _require(mv_output_dir / POSES_REL)
    mesh_dir = mv_output_dir / OBJECT_MESH_DIR_REL
    _require(mesh_dir / OBJECT_MESH_FILE)

    dest_dir.mkdir(parents=True, exist_ok=True)
    _link(dest_dir / "soma_params.npz", soma_params)
    _link(dest_dir / "poses.npy", poses)
    _link(dest_dir / "object_mesh", mesh_dir)

    ground_plane = mv_output_dir / GROUND_PLANE_REL
    if ground_plane.is_file():
        _link(dest_dir / "ground_plane.json", ground_plane)
    return dest_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mv_output_dir", type=Path, help="MV-HOI output directory.")
    parser.add_argument("sequence_id", help="Sequence id; becomes the staged folder name.")
    parser.add_argument(
        "--reconstructed_root",
        type=Path,
        default=DEFAULT_RECONSTRUCTED_ROOT,
        help="Root that holds per-sequence SOMA folders (default: reconstructed_data/).",
    )
    args = parser.parse_args()
    dest = stage(args.mv_output_dir, args.reconstructed_root / args.sequence_id)
    print(f"Staged SOMA input: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
