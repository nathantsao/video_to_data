# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Pipeline: single third-person video -> human + object reconstruction -> SOMA export.

Steps:
  1. Extract frames      - video -> frames/
  2. SAM2                - video + prompts -> masks/{human_id}/ and masks/{object_id}/
  3. MoGe                - video -> depth/ + intrinsics/
  4. SAM3D Body (human)  - frames + human masks -> sam3d_body/mhr_params.pt + mhr_mesh.pt
  5. SOMA export         - MHR params -> export_soma/soma_params.npz
  6. SAM3D (object)      - reference frame + object mask -> object mesh + transform
  7. Simplify + scale    - object mesh -> metric scale aligned to MoGe depth
  8. FoundationPose      - scaled mesh + depth + masks -> poses/*.json
  9. Export for retarget - poses/*.json -> poses.npy, mesh -> reconstructed_mesh/output_aligned.glb

The output folder matches the layout consumed by
robotic_grounding/scripts/retarget/soma_to_g1.py (soma_params.npz, poses.npy,
reconstructed_mesh/output_aligned.glb).

Run from reconstruction/:
    python3 -m v2d.pipelines.run_sv_hoi_reconstruction \
        --video_path <video.mp4> --prompts_path <prompts.json> \
        --human_id 0 --object_id 1 --output_dir data/outputs/sv_hoi
"""

import argparse
import glob
import os
import shutil

import numpy as np

from v2d.common.datatypes import Transform3d
from v2d.pipelines.extract_images import extract_images
from v2d.sam2.docker.run_video_to_masks import run_video_to_masks
from v2d.moge.docker.run_video_to_depth import run_video_to_depth
from v2d.sam3d.docker.run_image_to_mesh import run_image_to_mesh
from v2d.sam3d_body.docker.run_estimate_mhr_params import run_estimate_mhr_params
from v2d.sam3d_body.docker.run_export_soma import run_export_soma
from v2d.mesh.docker.run_mesh_simplify import run_mesh_simplify
from v2d.mesh.docker.run_mesh_transform import run_mesh_transform
from v2d.mesh.docker.run_mesh_align_depth import run_mesh_align_depth
from v2d.foundation_pose.docker.run_video_to_poses import run_video_to_poses


def _export_poses_npy(poses_dir: str, output_path: str) -> None:
    """Stack per-frame Transform3d JSON files (sorted by frame index) into an (N, 4, 4) array."""
    files = sorted(glob.glob(os.path.join(poses_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"No pose JSON files found in {poses_dir}")
    mats = np.stack([Transform3d.load(p).to_matrix() for p in files]).astype(np.float64)
    np.save(output_path, mats)


def run_sv_hoi_reconstruction(
    video_path: str,
    prompts_path: str,
    human_id: int,
    object_id: int,
    output_dir: str,
    sam2_weights: str,
    moge_weights: str,
    sam3d_body_weights: str,
    sam3d_weights: str,
    fp_weights: str,
    reference_frame: int = 0,
    simplify_factor: float = 0.5,
    autograd_iters: int = 100,
    foot_weight: float = 50.0,
) -> None:
    """
    Single-view human-object reconstruction from one third-person camera, exported to SOMA format.

    Args:
        video_path:          Input single-camera video.
        prompts_path:        SAM2 prompts JSON containing both the human and object ids.
        human_id:            Prompt id of the human to reconstruct.
        object_id:           Prompt id of the object to reconstruct.
        output_dir:          Root directory for all outputs.
        sam2_weights:        SAM2 weights directory.
        moge_weights:        MoGe weights directory.
        sam3d_body_weights:  SAM3D Body weights directory (MHR model under sam-3d-body-dinov3/).
        sam3d_weights:       SAM3D weights directory (object mesh).
        fp_weights:          FoundationPose weights directory.
        reference_frame:     Frame used for body/object initialisation and FoundationPose registration.
        simplify_factor:     Target face fraction for object mesh simplification.
        autograd_iters:      SOMA export autograd refinement iterations.
        foot_weight:         SOMA export foot weight.
    """
    frames_dir = f"{output_dir}/frames"
    masks_dir = f"{output_dir}/masks"
    depth_dir = f"{output_dir}/depth"
    intrinsics_dir = f"{output_dir}/intrinsics"

    body_dir = f"{output_dir}/sam3d_body"
    body_params = f"{body_dir}/mhr_params.pt"
    body_mesh = f"{body_dir}/mhr_mesh.pt"
    export_dir = f"{output_dir}/export_soma"
    soma_params = f"{export_dir}/soma_params.npz"

    obj_dir = f"{output_dir}/object"
    sam3d_mesh = f"{obj_dir}/sam3d_mesh.glb"
    sam3d_transform = f"{obj_dir}/sam3d_transform.json"
    sam3d_intrinsics = f"{obj_dir}/sam3d_intrinsics.json"
    simplified_mesh = f"{obj_dir}/simplified_mesh.glb"
    scale_transform = f"{obj_dir}/scale_transform.json"
    scaled_mesh = f"{obj_dir}/scaled_mesh.glb"
    poses_dir = f"{obj_dir}/poses"

    export_root = f"{output_dir}/export"
    recon_mesh_dir = f"{export_root}/reconstructed_mesh"

    ref = f"{reference_frame:06d}"

    # Step 1: frames
    print("Step 1: Extracting frames...")
    extract_images(video_path, frames_dir)

    # Step 2: SAM2 masks for both human and object
    print("Step 2: SAM2 segmentation...")
    run_video_to_masks(
        video_path=video_path,
        prompts_path=prompts_path,
        masks_dir=masks_dir,
        weights_dir=sam2_weights,
    )

    # Step 3: MoGe depth + intrinsics
    print("Step 3: MoGe depth estimation...")
    run_video_to_depth(
        video_path=video_path,
        depth_folder=depth_dir,
        intrinsics_folder=intrinsics_dir,
        weights_path=moge_weights,
    )

    # Step 4: single-view SAM3D Body (MHR parameters per frame)
    print("Step 4: SAM3D Body human reconstruction...")
    os.makedirs(body_dir, exist_ok=True)
    run_estimate_mhr_params(
        rgb_path=frames_dir,
        weights_dir=sam3d_body_weights,
        output_params_path=body_params,
        cam_intrinsics_path=f"{intrinsics_dir}/{ref}.json",
        mask_path=f"{masks_dir}/{human_id}",
        output_mesh_path=body_mesh,
        debug=0,
    )

    # Step 5: SOMA export
    print("Step 5: Exporting SOMA parameters...")
    run_export_soma(
        params_path=body_params,
        output_path=soma_params,
        mesh_path=body_mesh,
        weights_dir=sam3d_body_weights,
        autograd_iters=autograd_iters,
        foot_weight=foot_weight,
        debug=1,
    )

    # Step 6: SAM3D object mesh from reference frame
    print("Step 6: SAM3D object reconstruction...")
    os.makedirs(obj_dir, exist_ok=True)
    run_image_to_mesh(
        image_path=f"{frames_dir}/{ref}.png",
        mask_path=f"{masks_dir}/{object_id}/{ref}.png",
        mesh_path=sam3d_mesh,
        transform_path=sam3d_transform,
        intrinsics_path=sam3d_intrinsics,
        weights_dir=sam3d_weights,
        with_layout_postprocess=True,
    )

    # Step 7: simplify and scale to metric depth
    print("Step 7: Simplifying and scaling object mesh...")
    run_mesh_simplify(
        input_mesh_path=sam3d_mesh,
        output_mesh_path=simplified_mesh,
        factor=simplify_factor,
    )
    run_mesh_align_depth(
        mesh_path=simplified_mesh,
        depth_path=f"{depth_dir}/{ref}.png",
        intrinsics_path=f"{intrinsics_dir}/{ref}.json",
        output_transform_path=scale_transform,
        transform_path=sam3d_transform,
    )
    run_mesh_transform(
        input_mesh_path=simplified_mesh,
        transform_path=scale_transform,
        output_mesh_path=scaled_mesh,
    )

    # Step 8: FoundationPose object tracking
    print("Step 8: FoundationPose tracking...")
    run_video_to_poses(
        video_path=video_path,
        depth_folder=depth_dir,
        masks_folder=f"{masks_dir}/{object_id}",
        camera_intrinsics_path=f"{intrinsics_dir}/{ref}.json",
        mesh_path=scaled_mesh,
        poses_dir=poses_dir,
        weights_dir=fp_weights,
        reference_frame=reference_frame,
    )

    # Step 9: retarget-ready folder
    print("Step 9: Writing soma_to_g1 input folder...")
    os.makedirs(recon_mesh_dir, exist_ok=True)
    _export_poses_npy(poses_dir, f"{export_root}/poses.npy")
    shutil.copyfile(scaled_mesh, f"{recon_mesh_dir}/output_aligned.glb")
    shutil.copyfile(soma_params, f"{export_root}/soma_params.npz")

    print(f"Done. soma_to_g1 input folder: {export_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--prompts_path", required=True)
    parser.add_argument("--human_id", type=int, required=True)
    parser.add_argument("--object_id", type=int, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sam2_weights", default="data/weights/sam2")
    parser.add_argument("--moge_weights", default="data/weights/moge")
    parser.add_argument("--sam3d_body_weights", default="data/weights/sam3d_body")
    parser.add_argument("--sam3d_weights", default="data/weights/sam3d")
    parser.add_argument("--fp_weights", default="data/weights/foundation_pose")
    parser.add_argument("--reference_frame", type=int, default=0)
    parser.add_argument("--simplify_factor", type=float, default=0.5)
    args = parser.parse_args()

    run_sv_hoi_reconstruction(
        video_path=args.video_path,
        prompts_path=args.prompts_path,
        human_id=args.human_id,
        object_id=args.object_id,
        output_dir=args.output_dir,
        sam2_weights=args.sam2_weights,
        moge_weights=args.moge_weights,
        sam3d_body_weights=args.sam3d_body_weights,
        sam3d_weights=args.sam3d_weights,
        fp_weights=args.fp_weights,
        reference_frame=args.reference_frame,
        simplify_factor=args.simplify_factor,
    )


if __name__ == "__main__":
    main()
