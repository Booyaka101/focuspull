"""Opt-in Apple Depth Pro 2 backend (apple-amlr non-commercial license)."""

from __future__ import annotations

import gc
from functools import partial
from typing import Iterable, Iterator

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .base import (
    DepthFrame,
    ProgressCallback,
    check_backend_consent,
    estimate_default_focal_px,
    sanitize_depth_meters,
)

DEPTHPRO2_FOCAL_REPO = "apple/DepthPro2-focal"


class DepthPro2Backend:
    """Streaming metric video depth using Apple's Depth Pro 2 + FOVEstimator.

    Requires explicit acceptance of the Apple Machine Learning Research Model
    License (``--accept-apple-amlr``) and the opt-in ``depth_pro_2`` package from
    ``https://github.com/apple-aiml-research/ml-depth-pro-2``.
    """

    def __init__(
        self,
        backend_id: str = "depthpro2-l",
        *,
        accept_apple_amlr: bool = False,
        device: str | None = None,
        precision: str = "bf16",
        window: int = 16,
        overlap: int = 4,
        max_infer_dim: int = 1920,
        focal_length_px: float | None = None,
    ) -> None:
        if not backend_id.startswith("depthpro2-"):
            raise ValueError(f"DepthPro2Backend only supports depthpro2-* models, got '{backend_id}'")
        self.spec = check_backend_consent(backend_id, accept_apple_amlr=accept_apple_amlr)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = precision
        self.window = max(2, int(window))
        self.overlap = max(0, min(int(overlap), self.window - 1))
        self.max_infer_dim = max(320, int(max_infer_dim))
        self.focal_length_px = focal_length_px
        self._model = None

    def _torch_precision(self) -> torch.dtype:
        if self.device == "cuda" and self.precision == "bf16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if self.device == "cuda" and self.precision == "fp16":
            return torch.float16
        return torch.float32

    def _import_depth_pro_2(self):
        try:
            import depth_pro_2
            from depth_pro_2.model import to_normalized_tensor
            from depth_pro_2.network.fov import FOVEstimator

            return depth_pro_2, to_normalized_tensor, FOVEstimator
        except ImportError as exc:
            raise RuntimeError(
                "Apple Depth Pro 2 is an opt-in non-commercial backend and is not installed yet. "
                "Install it with:\n"
                "  pip install pillow-heif && pip install --no-deps git+https://github.com/apple-aiml-research/ml-depth-pro-2.git\n"
                "or run with the default Apache-2.0 backend '--backend vda-metric-small'."
            ) from exc

    def _load_model(self):
        if self._model is not None:
            return self._model
        depth_pro_2, to_normalized_tensor, FOVEstimator = self._import_depth_pro_2()
        dtype = self._torch_precision()
        try:
            model = depth_pro_2.DepthPro2.from_pretrained(self.spec.repo_id, precision=dtype)
            fov_weights = hf_hub_download(DEPTHPRO2_FOCAL_REPO, "model.safetensors")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download Depth Pro 2 weights from '{self.spec.repo_id}' or '{DEPTHPRO2_FOCAL_REPO}' ({exc}). "
                f"Check network access or Hugging Face rate limits, or use '--backend vda-metric-small'."
            ) from exc
        model.fov = FOVEstimator(dtype)
        model.fov.load_state_dict(load_file(fov_weights))
        model = model.to(self.device).eval()
        self._model = (model, partial(to_normalized_tensor, device=torch.device(self.device)))
        return self._model

    def infer_frames(
        self,
        frames: Iterable[np.ndarray],
        *,
        width: int,
        height: int,
        fps: float,
        total_frames: int,
        progress_cb: ProgressCallback | None = None,
    ) -> Iterator[DepthFrame]:
        model, transform = self._load_model()
        fallback_f_px = (
            float(self.focal_length_px)
            if self.focal_length_px
            else estimate_default_focal_px(width, height)
        )

        # Cap inference long edge so 4K clips stay comfortably inside 24 GB VRAM on RTX 4090.
        long_edge = max(width, height)
        if long_edge > self.max_infer_dim:
            scale = self.max_infer_dim / float(long_edge)
            inf_w = max(32, int(round((width * scale) / 32.0)) * 32)
            inf_h = max(32, int(round((height * scale) / 32.0)) * 32)
            x_scale = inf_w / float(width)
        else:
            inf_w, inf_h = width, height
            x_scale = 1.0

        def _prep_stream():
            for rgb in frames:
                if inf_w != width or inf_h != height:
                    resized = cv2.resize(rgb, (inf_w, inf_h), interpolation=cv2.INTER_AREA)
                    yield transform(resized)
                else:
                    yield transform(rgb)

        scaled_f_px = (self.focal_length_px * x_scale) if self.focal_length_px else None
        emitted = 0
        with torch.inference_mode():
            for pred in model.infer_video(
                _prep_stream(),
                f_px=scaled_f_px,
                window=self.window,
                overlap=self.overlap,
                mode="buffered",
            ):
                depth_t = pred["depth"]
                depth_np = (
                    depth_t.detach().float().cpu().numpy()
                    if isinstance(depth_t, torch.Tensor)
                    else np.asarray(depth_t, dtype=np.float32)
                )
                if depth_np.shape != (height, width):
                    depth_np = cv2.resize(depth_np, (width, height), interpolation=cv2.INTER_LINEAR)
                f_val = pred.get("focallength_px")
                if isinstance(f_val, torch.Tensor):
                    f_px = float(f_val.detach().float().cpu().item()) / x_scale
                elif f_val is not None:
                    f_px = float(f_val) / x_scale
                else:
                    f_px = fallback_f_px

                yield DepthFrame(
                    index=emitted,
                    depth_m=sanitize_depth_meters(depth_np),
                    focallength_px=f_px,
                )
                emitted += 1
                if progress_cb:
                    progress_cb(emitted, max(total_frames, emitted), f"DepthPro2 frame {emitted}/{total_frames}")

        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
