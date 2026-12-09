"""Tests for staging MV-HOI outputs as a SOMA input folder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "retarget" / "stage_mv_hoi_soma.py"
_spec = importlib.util.spec_from_file_location("stage_mv_hoi_soma", _SCRIPT)
stage_mv_hoi_soma = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage_mv_hoi_soma)


def _make_mv_output(root: Path, *, ground_plane: bool) -> Path:
    (root / "sam3d_body/export_soma").mkdir(parents=True)
    np.savez(root / "sam3d_body/export_soma/soma_params.npz", poses=np.zeros((2, 3)))
    (root / "foundation_pose").mkdir(parents=True)
    np.save(root / "foundation_pose/poses.npy", np.zeros((2, 4, 4)))
    (root / "preprocess/object_mesh").mkdir(parents=True)
    (root / "preprocess/object_mesh/output_aligned.glb").write_bytes(b"glTF")
    if ground_plane:
        (root / "postprocess/ground_plane").mkdir(parents=True)
        (root / "postprocess/ground_plane/ground_plane.json").write_text("{}")
    return root


def test_stage_links_soma_inputs(tmp_path: Path) -> None:
    mv = _make_mv_output(tmp_path / "mv", ground_plane=True)
    dest = stage_mv_hoi_soma.stage(mv, tmp_path / "recon" / "seq_a")

    assert (dest / "soma_params.npz").is_symlink()
    assert (dest / "poses.npy").is_symlink()
    assert (dest / "object_mesh" / "output_aligned.glb").read_bytes() == b"glTF"
    assert (dest / "ground_plane.json").read_text() == "{}"


def test_stage_without_ground_plane_is_valid(tmp_path: Path) -> None:
    mv = _make_mv_output(tmp_path / "mv", ground_plane=False)
    dest = stage_mv_hoi_soma.stage(mv, tmp_path / "recon" / "seq_b")

    assert not (dest / "ground_plane.json").exists()


def test_stage_is_idempotent(tmp_path: Path) -> None:
    mv = _make_mv_output(tmp_path / "mv", ground_plane=False)
    dest = tmp_path / "recon" / "seq_c"
    stage_mv_hoi_soma.stage(mv, dest)
    stage_mv_hoi_soma.stage(mv, dest)

    assert (dest / "soma_params.npz").is_symlink()


def test_stage_fails_on_missing_soma_params(tmp_path: Path) -> None:
    mv = _make_mv_output(tmp_path / "mv", ground_plane=False)
    (mv / "sam3d_body/export_soma/soma_params.npz").unlink()

    with pytest.raises(FileNotFoundError, match="soma_params.npz"):
        stage_mv_hoi_soma.stage(mv, tmp_path / "recon" / "seq_d")


def test_stage_refuses_to_replace_real_file(tmp_path: Path) -> None:
    mv = _make_mv_output(tmp_path / "mv", ground_plane=False)
    dest = tmp_path / "recon" / "seq_e"
    dest.mkdir(parents=True)
    (dest / "object_mesh").write_text("user data")

    with pytest.raises(FileExistsError):
        stage_mv_hoi_soma.stage(mv, dest)
