<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Running reconstruction on Intel XPU

The ego reconstruction pipeline can run on Intel GPUs (tested on Arc Pro B70) through torch XPU, in addition to CUDA.
The host/container split is unchanged: the host stays free of ML dependencies, and XPU images are built from a shared
`v2d_base:xpu` image with torch 2.15.0+xpu.

## Host prerequisites

- Docker, and an Intel GPU exposed as `/dev/dri/renderD*`. Check with `xpu-smi discovery` and `ls /dev/dri`.
- Your user in the `render` and `video` groups (the wrappers pass the group ids to the container with `--group-add`,
  because containers run as `--user uid:gid`).
- No NVIDIA toolkit is needed. If an NVIDIA driver is also present, `auto` picks CUDA; force XPU with `V2D_DEVICE=xpu`.

## Build and run

```bash
# From reconstruction/ (host install of the wrappers, as for CUDA)
./scripts/install_ego_reconstruction_packages.sh

# XPU hosts: builds v2d_base:xpu first, then the module images (CUDA-only modules are skipped)
V2D_DEVICE=xpu ./scripts/build_ego_reconstruction_packages.sh --mode hamer

python modules/v2d_pipelines/run_ego_reconstruction.py --device xpu --device_index 0 ...
```

`python -m v2d.docker.build_base` builds `v2d_base:xpu` (runtime only; pin the driver with
`--build_arg COMPUTE_RUNTIME_VERSION=<apt version>`) and then `v2d_oneapi:xpu`, the shared oneAPI
DPC++ compiler layer (2026.1.1-325) used by the SYCL-built modules droid_slam, gsplat_refinement and sam3d_body.

## Environment variables

| Variable | Meaning |
|---|---|
| `V2D_DEVICE` | `xpu`, `cuda`, `cpu` or `auto` (default). `auto` prefers CUDA, then an Intel render node, then cpu. |
| `V2D_DEVICE_<MODULE>` | Per-stage override, e.g. `V2D_DEVICE_SAM3D=cpu` runs that stage on CPU (slow; warns). |
| `V2D_DEVICE_INDEX` | Card index seen by the container: `ZE_AFFINITY_MASK` on XPU (default `0`), `CUDA_VISIBLE_DEVICES` on CUDA. |
| `V2D_SYCL_CACHE` | Host dir for the persistent SYCL kernel cache (default `~/.cache/v2d/sycl`). |
| `V2D_COMPILE` | `1` enables `torch.compile` on non-CUDA backends (off by default on XPU). |

Containers see one card at a time, which also keeps the persistent SYCL cache safe (it must not be used with
multi-card xccl). The first run on a new model JIT-compiles kernels and can take many minutes; later runs reuse the cache.

## Troubleshooting

- **Image missing (`v2d_<module>:xpu` not found):** build it (`python -m v2d.<module>.docker.build` on an XPU host).
- **`torch.xpu.is_available()` is False in the container:** check `--device /dev/dri` and the group ids; check the
  userspace driver vs host kernel with `docker run --rm --device /dev/dri v2d_base:xpu clinfo`.
- **Builds time out behind a proxy:** `docker build` does not inherit proxy variables. The XPU build path forwards
  `http(s)_proxy`/`no_proxy` as build args, and weight-download wrappers forward them to the container.
- **`No module named 'encodings'` in a container:** the interpreter must be readable by the non-root `--user`
  (the base image installs it under `/opt/python`, not `/root`).
- **A package install replaced XPU torch:** every XPU build asserts `torch.__version__` ends with `+xpu`;
  `PIP_CONSTRAINT=/etc/v2d/constraints.txt` in the base image pins torch and the Intel runtime set.
  Never upgrade `oneccl`, `intel-sycl-rt` or `dpcpp-*` individually.
- **Silent fp32 on XPU:** a hard-coded `autocast(device_type="cuda")` runs XPU tensors in fp32 without error. Use
  `v2d.common.device.autocast`.

## Known issues

- **Rasterizer backend on XPU is nvdiffrast (SYCL):** `v2d.rasterize` no longer has a pytorch3d backend. On XPU,
  `auto` picks the Intel nvdiffrast fork (`NVDIFFRAST_BACKEND=sycl`, a port of CudaRaster) when it imports, else
  `torch_raster`. Select explicitly with `V2D_RASTERIZER=nvdiffrast|torch_raster`; `V2D_RASTERIZER=pytorch3d` is rejected
  with a pointer to nvdiffrast. Forward only: no gradients, antialiasing, mipmaps, cube maps or depth peeling.
- **pytorch3d `rasterize_meshes` drops pixels on shared triangle edges (renderer path only):** the rule is `bary > 0` on
  all three coordinates (`pytorch3d/csrc/rasterize_meshes/*`), so edge pixels are covered by neither triangle. The
  rasterizer backend no longer uses it. Code that calls pytorch3d's renderer (`MeshRasterizer`, shaders) is still
  affected. `v2d_sam3d/lib/tests/test_xpu_bake.py` compares `torch_raster` against nvdiffrast.
- **DROID-SLAM on XPU:** `v2d_droid_slam/docker/Dockerfile.xpu` builds `droid_backends` from the fork's SYCL kernels (`src/*.sycl`: BA, corr, altcorr, projmap, iproj, frame_distance, depth_filter) with oneAPI `icpx` and `intel-ocloc` (`DROID_BACKEND=sycl`). It is the same module name and inference API as the CUDA build, so no routing code is involved. Backward kernels are not ported (inference only).
- **lietorch on XPU:** the DROID-SLAM image installs the `enabling/lietorch` fork (`port-to-intel`) with `LIETORCH_SYCL=1`, which builds `lietorch_sycl` (SYCL SE3 ops, used for XPU tensors) from `lietorch/src/lietorch_xpu_*.sycl`. Backward-vs-CPU-reference tests for the SYCL ops need a CPU reference build and are not run in the image; inference does not use them.
- **gsplat refinement on XPU:** `v2d_gsplat_refinement/docker/Dockerfile.xpu` builds the Intel gsplat fork (`isl-org/gsplat`, branch `sycl_code_integration`, pinned by `GSPLAT_REF`) with `BUILD_SYCL=1 BUILD_NO_CUDA=1` (verified: image builds, `gsplat.BACKEND == "sycl"` on XPU). The build needs the system GLM headers (the glm submodule is not checked out in the build clone) and the oneAPI compiler pinned to `2026.1.1-325` to match the `intel-sycl-rt` 2026.1 runtime in the base image; a newer compiler fails at import with an undefined `libsycl` symbol. `gsplat.sycl._backend._C` provides the dense 3DGS/2DGS SYCL kernels. `build.py` passes the local clone `enabling/gsplat` as the `gsplat` named context. `lib/raster.py` uses these kernels on xpu when `gsplat.BACKEND == "sycl"` (`V2D_GSPLAT_IMPL=auto`). The fork has no packed 2DGS, so 2DGS runs unpacked on xpu. The torch rasterizer remains the fallback (`V2D_GSPLAT_IMPL=torch`). Kernel results differ slightly from CUDA (mixed precision), so compare against the torch path with tolerances, not exact equality.

## Stage support

See the table maintained alongside the port status; stages that cannot run on XPU raise a clear error on the host
before any container starts, or run on CPU with a warning when `V2D_DEVICE_<MODULE>=cpu` is set.

## MV-HOI local pipeline status

`run_mv_hoi_reconstruction.py` refuses an XPU run when a stage in `XPU_STAGE_IMAGES` has no XPU build
(`docker/Dockerfile.xpu`, or a Dockerfile with a `V2D_BACKEND` branch). Stages with no tensor compute are listed in
`CPU_ONLY_STAGE_IMAGES` and run on CPU by design.

| Stage (`v2d_<module>`) | XPU status |
|---|---|
| `rosbag`, `mv_preprocess` | CPU-only by design: ROS bag parsing and geometry, no tensor compute. Excluded from the XPU gate. |
| `face_detector` | Runs on XPU through OpenCV's OpenCL DNN target (`V2D_DEVICE=xpu` only; auto/cpu keep the CPU target). Image `v2d_face_detector:xpu` builds. Smoke test on the `v2d_grounding_dino` test frame: XPU returns the same face as CPU (bbox 1066.49, 652.18, 50.63, 59.56; score 0.8603). Steady state 0.152 s/frame on XPU vs 0.240 s on CPU; the first call takes about 109 s for OpenCL kernel JIT. Two forked `ProcessPoolExecutor` workers (as in `mv_detect_and_blur_faces.py`) each build an XPU detector and return the same face. `cv2.FaceDetectorYN` on this OpenCV build has no `setBackendAndTarget`; the backend and target are passed to `create()`. |
| `grounding_dino` | Image `v2d_grounding_dino:xpu`; XPU inference verified (`get_device` = xpu:0, one person detection on the test frame). |
| `sam2` | Image `v2d_sam2:xpu`; XPU image prediction verified (mask 1x1536x2048). The bfloat16 video path is not verified on XPU. |
| `foundation_stereo` | OpenVINO CPU plugin verified (median 20.02 px). The GPU plugin is not used (see above). |
| `sam3d_body` | Partly verified; see above. CUDA literals in `renderer_gpu.py`, `sam_3d_body_estimator.py`, and `estimate_mhr_params.py` now route through `v2d.common.device`. `utils/dist.py` routes the NCCL, smddp, and xccl process-group branches through `v2d.common.device.get_device()`. The module is in the CUDA-literal ratchet (`test_no_hardcoded_cuda`). |
| `foundation_pose` | Image `v2d_foundation_pose:xpu`. The NVLabs PyTorch backend loads both checkpoints on XPU (`create_predictor_backend('nvlabs_pytorch', weights)`). Test suite: 72 pass, 31 fail, 11 skip. The failures are a test-harness gap and a stale expectation, not XPU kernels (see below). Full scorer/refiner inference on a real object is not yet run. |
| `cari4d` | Device routing applied (`lib/cari4d`): `Utils.py`, `estimater.py`, `learning/training/predict_pose_refine.py`, and `predict_score.py` route through `v2d.common.device`. Depth erode and bilateral filters use torch on non-CUDA backends (Warp stays CUDA-only). nvdiffrast uses the XPU fork via `RasterizeCudaContext(str(device))`. Not yet built or run on XPU. Not in the CUDA-literal ratchet: about 117 literal hits remain across 26 lib files (training, prep, tools, datasets, `Utils.py` Warp dispatch). |
| `detectron2` | Image `v2d_detectron2:xpu` builds (needs `build-essential` for the CPU `_C` extension; setuptools pinned `<81` for `pkg_resources`). ViTDet-B forward on XPU completes with random weights (0 boxes, numerics not checked). Default stays `V2D_DEVICE_DETECTRON2=cpu` until real-weight detections match CPU. |
| `mv_postprocess` | CPU-only by design: the stage has no tensor compute. Its `torch.load(..., map_location="cpu")` calls only deserialize `.pt` files, followed by `.cpu().numpy()`. The geometry and rendering run on numpy, trimesh, pyglet, pyrender, and OSMesa/EGL. Excluded from the XPU gate and listed in `CPU_ONLY_STAGE_IMAGES`. |

The OSMO workflow (`workflows/mv_hoi/osmo/mv_hoi_reconstruction.yaml`) still hardcodes `--device cuda`, and
`workflows/mv_hoi/build_images.sh` has no XPU path.

- **HaMeR (`v2d_hamer`):** runs on XPU. Inference returns finite `pred_vertices` (778x3) with the model on XPU.
- **WiLoR (`v2d_wilor`):** runs on XPU. The model and detector load on XPU; the test frame had no hands, so the regressor path is not yet exercised.
- **sam3d_body (`v2d_sam3d_body`):** `Dockerfile.xpu` builds with SYCL pytorch3d. The image checks `get_device` = xpu, pytorch3d import, and an XPU matmul. The MHR TorchScript model (`sam-3d-body-dinov3/assets/mhr_model.pt`) loads on XPU; the full MHR head forward is not yet run.
- **HaWoR (`v2d_hawor`):** built with `docker/Dockerfile.xpu`, which applies `docker/patches/xpu/0001-hawor-xpu-device-selection.patch` to the pinned HaWoR commit. It also builds pytorch3d 0.7.9 from the Intel fork (`nathantsao/pytorch3d`, `port-to-intel`, `FORCE_CUDA=0` SYCL build against the XPU torch, `--no-deps`) so the renderer uses `rasterize_meshes` on XPU. The image builds (`v2d_hawor:xpu`) and passes its import check, including `pytorch3d.renderer`. The Dockerfile also patches the Metric3D decoders to select the device from `HAWOR_DEVICE`. XPU inference is validated on `assets/airplane.mp4` (`--max_num 60`, `HAWOR_DEVICE=xpu`): the run exits 0 and exports both hands plus `_metadata.json`. Camera-space export reads `frame_chunks_all.npy` from disk, because the in-memory chunk map from the cached motion path does not match the chunk files.
- **FoundationStereo (`v2d_foundation_stereo`):** TensorRT on CUDA. On XPU the OpenVINO CPU plugin runs the ONNX model (about 2 min compile, cached under `<model_dir>/ov_cache`; about 8 s per pair); the verified output matches the reference (median 20.02 px). The OpenVINO GPU plugin is not used: on Arc Pro B70 the f32 path returns wrong disparity (median 13.4 vs 24.0 px), f16 returns NaN, and the ORT OpenVINO provider aborts on GPU with `CL_OUT_OF_RESOURCES`. `V2D_DEVICE_INDEX` has no effect here. `build.py` is CUDA-only; build `Dockerfile.xpu` directly with the proxy build args.
- **FoundationPose test suite on XPU (`v2d_foundation_pose:xpu`):** 31 failures, none caused by the device. `test_multiview_recovery.py` (28 tests) stubs `v2d` as an empty package but not `v2d.rasterize`, which `multiview_tracker.py` imports at load time. `test_trt_engine.py::test_backend_names_and_default` expects a TensorRT default, but `lib/backends.py` now defaults to `auto`. `test_trt_engine.py::test_model_manifest_records_pinned_hashes` reads `workflows/` from the repo root, which is not in the image. The 11 `test_depth_filters.py` cases skip with "no cuda"; they should run on XPU and are not yet covered.
- **Still CUDA-only:** `ego_hand_reconstruction`, `hand_alignment`, and dynhamr.
