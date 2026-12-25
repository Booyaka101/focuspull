"""Metric Video-Depth-Anything backend (Apache-2.0 Small default + opt-in CC-BY-NC Large)."""

from __future__ import annotations

import gc
import os
from collections import deque
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torchvision.transforms import Compose

from ._vda.dinov2 import DINOv2
from ._vda.dpt_temporal import DPTHeadTemporal
from ._vda.util.transform import NormalizeImage, PrepareForNet, Resize
from .base import (
    ChunkStitcher,
    DepthFrame,
    ProgressCallback,
    check_backend_consent,
    estimate_default_focal_px,
    sanitize_depth_meters,
)

# Video-Depth-Anything temporal window settings trained with 32-frame motion modules.
VDA_INFER_LEN = 32
VDA_OVERLAP = 10
VDA_KEYFRAMES = [0, 12, 24, 25, 26, 27, 28, 29, 30, 31]
VDA_INTERP_LEN = 8

_MODEL_CONFIGS: dict[str, dict] = {
    "vda-metric-small": {
        "encoder": "vits",
        "features": 64,
        "out_channels": [48, 96, 192, 384],
    },
    "vda-metric-large": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    },
}


class _MetricVideoDepthAnythingNet(nn.Module):
    """Minimal metric Video-Depth-Anything wrapper backed by native PyTorch SDPA."""

    def __init__(
        self,
        encoder: str = "vits",
        features: int = 64,
        out_channels: list[int] | None = None,
        num_frames: int = VDA_INFER_LEN,
    ) -> None:
        super().__init__()
        self.intermediate_layer_idx = {
            "vits": [2, 5, 8, 11],
            "vitb": [2, 5, 8, 11],
            "vitl": [4, 11, 17, 23],
        }
        self.encoder = encoder
        self.pretrained = DINOv2(model_name=encoder)
        self.head = DPTHeadTemporal(
            self.pretrained.embed_dim,
            features,
            use_bn=False,
            out_channels=out_channels or [48, 96, 192, 384],
            use_clstoken=False,
            num_frames=num_frames,
            pe="ape",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _, h, w = x.shape
        patch_h, patch_w = h // 14, w // 14
        features = self.pretrained.get_intermediate_layers(
            x.flatten(0, 1),
            self.intermediate_layer_idx[self.encoder],
            return_class_token=True,
        )
        depth = self.head(features, patch_h, patch_w, t)[0]
        depth = F.interpolate(depth, size=(h, w), mode="bilinear", align_corners=True)
        depth = F.relu(depth)
        return depth.squeeze(1).unflatten(0, (b, t))


class VDAMetricBackend:
    """Temporally consistent metric video depth via Metric-Video-Depth-Anything."""

    def __init__(
        self,
        backend_id: str = "vda-metric-small",
        *,
        accept_cc_by_nc: bool = False,
        device: str | None = None,
        input_size: int = 518,
        precision: str = "bf16",
        checkpoint_path: str | Path | None = None,
        focal_length_px: float | None = None,
    ) -> None:
        if backend_id not in _MODEL_CONFIGS:
            raise ValueError(f"VDAMetricBackend only supports {list(_MODEL_CONFIGS)}, got '{backend_id}'")
        self.spec = check_backend_consent(backend_id, accept_cc_by_nc=accept_cc_by_nc)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = int(input_size)
        self.precision = precision
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.focal_length_px = focal_length_px
        self._model: _MetricVideoDepthAnythingNet | None = None

    def _resolve_checkpoint(self) -> Path:
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
            return self.checkpoint_path
        env_dir = os.environ.get("FOCUSPULL_CHECKPOINT_DIR")
        if env_dir and self.spec.checkpoint_file:
            candidate = Path(env_dir) / self.spec.checkpoint_file
            if candidate.exists():
                return candidate
        assert self.spec.checkpoint_file is not None
        try:
            downloaded = hf_hub_download(repo_id=self.spec.repo_id, filename=self.spec.checkpoint_file)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download checkpoint '{self.spec.checkpoint_file}' from '{self.spec.repo_id}' ({exc}). "
                f"If offline or rate-limited, place the weights in a local directory and set FOCUSPULL_CHECKPOINT_DIR."
            ) from exc
        return Path(downloaded)

    def _load_model(self) -> _MetricVideoDepthAnythingNet:
        if self._model is not None:
            return self._model
        ckpt_path = self._resolve_checkpoint()
        cfg = _MODEL_CONFIGS[self.spec.id]
        model = _MetricVideoDepthAnythingNet(**cfg, num_frames=VDA_INFER_LEN)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model = model.to(self.device).eval()
        self._model = model
        return model

    def _autocast_dtype(self) -> torch.dtype | None:
        if self.device != "cuda" or self.precision == "fp32":
            return None
        if self.precision == "bf16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def _build_transform(self, height: int, width: int) -> Compose:
        size = self.input_size
        ratio = max(height, width) / max(1, min(height, width))
        if ratio > 1.78:
            size = int(size * 1.777 / ratio)
            size = max(14, round(size / 14) * 14)
        return Compose(
            [
                Resize(
                    width=size,
                    height=size,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method="lower_bound",
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ]
        )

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
        model = self._load_model()
        transform = self._build_transform(height, width)
        f_px = float(self.focal_length_px) if self.focal_length_px else estimate_default_focal_px(width, height)
        amp_dtype = self._autocast_dtype()

        # Stream in bounded overlapping 32-frame windows so 1080p/4K clips fit in 24 GB VRAM.
        step = VDA_INFER_LEN - VDA_OVERLAP
        stitcher = ChunkStitcher(overlap=VDA_INTERP_LEN, align_median=True, max_scale_correction=0.05)

        buffer: deque[torch.Tensor] = deque()
        prev_window_tensor: torch.Tensor | None = None
        emitted = 0
        total_read = 0
        last_tensor: torch.Tensor | None = None

        def _prep(rgb: np.ndarray) -> torch.Tensor:
            arr = transform({"image": rgb.astype(np.float32) / 255.0})["image"]
            return torch.from_numpy(arr)

        def _run_window(win_tensors: list[torch.Tensor], valid_new: int) -> list[np.ndarray]:
            nonlocal prev_window_tensor
            cur_input = torch.stack(win_tensors, dim=0).unsqueeze(0).to(self.device)
            if prev_window_tensor is not None:
                # Condition the leading overlap slots on prior keyframes matching upstream VDA.
                cur_input[:, :VDA_OVERLAP, ...] = prev_window_tensor[:, VDA_KEYFRAMES, ...]

            with torch.inference_mode():
                if amp_dtype is not None:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        depth_t = model(cur_input)
                else:
                    depth_t = model(cur_input)
            depth_up = F.interpolate(
                depth_t.float().flatten(0, 1).unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=True,
            ).squeeze(1)
            win_np = depth_up.cpu().numpy()
            prev_window_tensor = cur_input.detach()

            if emitted == 0 and not stitcher._held:
                useful = win_np[:valid_new]
            else:
                # Slots [VDA_OVERLAP - VDA_INTERP_LEN : VDA_OVERLAP] overlap the previous window tail.
                start_slot = VDA_OVERLAP - VDA_INTERP_LEN
                useful = win_np[start_slot : VDA_OVERLAP + valid_new]
            return stitcher.push_window(useful)

        is_first = True
        for rgb in frames:
            t_frame = _prep(rgb)
            last_tensor = t_frame
            buffer.append(t_frame)
            total_read += 1

            needed = VDA_INFER_LEN if is_first else step
            if len(buffer) >= needed:
                if is_first:
                    win = [buffer.popleft() for _ in range(VDA_INFER_LEN)]
                    # Keep the trailing VDA_OVERLAP slots only via prev_window_tensor.
                    ready = _run_window(win, valid_new=VDA_INFER_LEN)
                    is_first = False
                else:
                    new_frames = [buffer.popleft() for _ in range(step)]
                    win = [new_frames[0]] * VDA_OVERLAP + new_frames
                    ready = _run_window(win, valid_new=step)

                for depth_m in ready:
                    yield DepthFrame(index=emitted, depth_m=depth_m, focallength_px=f_px)
                    emitted += 1
                    if progress_cb:
                        progress_cb(emitted, max(total_frames, emitted), f"Depth frame {emitted}/{total_frames}")

        # Flush final partial window by padding tail slots with the last frame.
        if buffer and last_tensor is not None:
            rem = list(buffer)
            buffer.clear()
            if is_first:
                pad = [last_tensor] * (VDA_INFER_LEN - len(rem))
                ready = _run_window(rem + pad, valid_new=len(rem))
            else:
                pad = [last_tensor] * (step - len(rem))
                win = [rem[0]] * VDA_OVERLAP + rem + pad
                ready = _run_window(win, valid_new=len(rem))
            for depth_m in ready:
                if emitted < total_read:
                    yield DepthFrame(index=emitted, depth_m=depth_m, focallength_px=f_px)
                    emitted += 1
                    if progress_cb:
                        progress_cb(emitted, max(total_frames, emitted), f"Depth frame {emitted}/{total_frames}")

        for depth_m in stitcher.flush():
            if emitted < total_read:
                yield DepthFrame(
                    index=emitted,
                    depth_m=sanitize_depth_meters(depth_m),
                    focallength_px=f_px,
                )
                emitted += 1
                if progress_cb:
                    progress_cb(emitted, max(total_frames, emitted), f"Depth frame {emitted}/{total_frames}")

        del prev_window_tensor
        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
