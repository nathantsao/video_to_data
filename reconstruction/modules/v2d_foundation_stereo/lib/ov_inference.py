# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenVINO-based Foundation Stereo inference (Intel GPU/XPU and CPU).

Drop-in counterpart of ``trt_inference.FoundationStereoInference`` with the
same ``preprocess_image`` / ``infer`` / ``_transform_to_original`` API. It runs
the ONNX model directly through the OpenVINO GPU plugin (``GPU.<index>``) or the
CPU plugin, so no build-time engine export is needed. Preprocessing and
postprocessing mirror ``trt_inference`` exactly; keep the two in sync.

Usage:
    with FoundationStereoOpenVINOInference(onnx_path, device="GPU", device_index=0) as inference:
        disparity, metadata = inference.infer(left_bgr, right_bgr)
"""

import os

import cv2
import numpy as np
import openvino as ov


# Foundation Stereo model constants (must match trt_inference.py)
MODEL_INPUT_HEIGHT = 576
MODEL_INPUT_WIDTH = 960
BASE_MODEL_NAME = 'deployable_foundationstereo_small_576x960_v2.0'

# ImageNet normalization parameters used during training
IMAGENET_MEAN = [123.675, 116.28, 103.53]
IMAGENET_STDDEV = [58.395, 57.12, 57.375]

INPUT_NAMES = ['left_image', 'right_image']
OUTPUT_NAME = 'disparity'


class FoundationStereoOpenVINOInference:
    """OpenVINO Foundation Stereo inference engine.

    Args:
        onnx_path: path to the deployable ONNX model (static 576x960 inputs).
        device: OpenVINO device name, ``"GPU"`` for Intel XPU or ``"CPU"``.
        device_index: GPU index used when ``device == "GPU"`` (``GPU.<index>``).
        cache_dir: optional OpenVINO compiled-model cache directory; speeds up
            repeated runs because GPU compilation of the graph is slow.
        precision: ``"f32"`` (default, matches fp32 TensorRT accuracy) or ``"f16"``.
    """

    def __init__(self, onnx_path: str, device: str = "GPU", device_index: int = 0,
                 cache_dir: str | None = None, precision: str = "f32", verbose: bool = False):
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        self.onnx_path = onnx_path
        self.verbose = verbose
        self._initialized = False

        core = ov.Core()
        target = f"{device}.{device_index}" if device.upper() == "GPU" else device.upper()
        if target not in core.available_devices:
            raise RuntimeError(f"OpenVINO device {target!r} not available; found {core.available_devices}")

        config = {"INFERENCE_PRECISION_HINT": precision}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            config["CACHE_DIR"] = cache_dir

        model = core.read_model(onnx_path)
        self._compiled = core.compile_model(model, target, config)
        self._request = self._compiled.create_infer_request()
        self.device = target
        self._initialized = True

        if verbose:
            print(f"FoundationStereoOpenVINOInference initialized: {onnx_path} on {target}")
            print(f"OpenVINO version: {ov.__version__}")

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    def cleanup(self):
        self._request = None
        self._compiled = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Preprocessing (identical to trt_inference.FoundationStereoInference)
    # ------------------------------------------------------------------

    def preprocess_image(self, image: np.ndarray):
        """Preprocess a BGR image for Foundation Stereo.

        Returns:
            (nchw_array, metadata) where nchw_array is float32 (1x3x576x960).
        """
        h, w = image.shape[:2]
        scale_w = MODEL_INPUT_WIDTH / w
        scale_h = MODEL_INPUT_HEIGHT / h
        scale = min(scale_w, scale_h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

        pad_w = MODEL_INPUT_WIDTH - new_w
        pad_h = MODEL_INPUT_HEIGHT - new_h
        padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        for c in range(3):
            rgb[:, :, c] = (rgb[:, :, c] - IMAGENET_MEAN[c]) / IMAGENET_STDDEV[c]

        nchw = np.ascontiguousarray(rgb.transpose(2, 0, 1)[np.newaxis])  # (1,3,H,W)

        metadata = {
            'scale': scale,
            'resized_w': new_w,
            'resized_h': new_h,
            'pad_w': pad_w,
            'pad_h': pad_h,
            'orig_w': w,
            'orig_h': h,
        }
        return nchw, metadata

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer(self, left_image: np.ndarray, right_image: np.ndarray):
        """Run stereo inference.

        Returns:
            (disparity, metadata) — float32 disparity in original image resolution
            and preprocessing metadata from the left image.
        """
        if not self._initialized:
            raise RuntimeError("FoundationStereoOpenVINOInference has been cleaned up")

        left_nchw, metadata = self.preprocess_image(left_image)
        right_nchw, _ = self.preprocess_image(right_image)

        result = self._request.infer({INPUT_NAMES[0]: left_nchw, INPUT_NAMES[1]: right_nchw})
        raw = np.asarray(result[self._compiled.output(OUTPUT_NAME)], dtype=np.float32)

        # Collapse batch/channel dims -> (H, W)
        d = raw
        while d.ndim > 2:
            d = d[0]

        disparity = self._transform_to_original(d, metadata)
        return disparity, metadata

    # ------------------------------------------------------------------
    # Postprocessing (identical to trt_inference.FoundationStereoInference)
    # ------------------------------------------------------------------

    def _transform_to_original(self, disparity: np.ndarray, metadata: dict) -> np.ndarray:
        """Crop padding, scale disparity values, resize to original dims."""
        cropped = disparity[:metadata['resized_h'], :metadata['resized_w']]
        scaled = cropped / metadata['scale']
        return cv2.resize(
            scaled,
            (metadata['orig_w'], metadata['orig_h']),
            interpolation=cv2.INTER_LINEAR,
        )
