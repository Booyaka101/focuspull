"""Shared depth inference pipeline and system diagnostics used by CLI and Studio UI."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import av
import cv2
import OpenEXR
import torch

from .backends import (
    BACKEND_REGISTRY,
    DEFAULT_BACKEND_ID,
    ProgressCallback,
    check_backend_consent,
    create_backend,
    estimate_default_focal_px,
)
from .cache import CacheDType, DepthCache, default_cache_dir, hash_video_header
from .video import iter_video_frames, normalize_to_cfr, probe_video


def run_depth_pipeline(
    video_path: str | Path,
    *,
    backend_id: str = DEFAULT_BACKEND_ID,
    cache_dir: str | Path | None = None,
    dtype: CacheDType = "float32",
    precision: str = "bf16",
    input_size: int = 518,
    focal_length_px: float | None = None,
    normalize_vfr: bool = True,
    accept_cc_by_nc: bool = False,
    accept_apple_amlr: bool = False,
    force: bool = False,
    device: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> DepthCache:
    """Run (or reuse) temporal metric depth estimation and return an open ``DepthCache``."""
    # Enforce license consent before probing or touching Hugging Face.
    check_backend_consent(
        backend_id,
        accept_cc_by_nc=accept_cc_by_nc,
        accept_apple_amlr=accept_apple_amlr,
    )

    src = Path(video_path).resolve()
    info = probe_video(src)
    source_sha256 = hash_video_header(src)
    target_dir = Path(cache_dir).resolve() if cache_dir else default_cache_dir(src, backend_id)

    if not force and (target_dir / DepthCache.META_NAME).exists() and (target_dir / DepthCache.DATA_NAME).exists():
        existing = DepthCache.open(target_dir, mode="r")
        focal_matches = (
            focal_length_px is None
            or abs(existing.meta.focallength_px - float(focal_length_px)) <= 1e-2
        )
        if (
            existing.meta.source_sha256 == source_sha256
            and existing.meta.backend == backend_id
            and existing.meta.width == info.width
            and existing.meta.height == info.height
            and existing.meta.dtype == dtype
            and existing.meta.input_size == input_size
            and existing.meta.precision == precision
            and focal_matches
        ):
            if progress_cb:
                progress_cb(existing.meta.num_frames, existing.meta.num_frames, "Loaded existing depth cache")
            return existing
        existing.close()

    working_video = src
    cfr_normalized = False
    if info.is_vfr and normalize_vfr:
        if progress_cb:
            progress_cb(0, info.frame_count, "VFR detected; normalizing to CFR for frame-locked EXR export")
        cfr_path = target_dir / "cfr_normalized.mp4"
        working_video = normalize_to_cfr(src, cfr_path, target_fps=info.fps)
        info = probe_video(working_video)
        cfr_normalized = True

    est_focal = float(focal_length_px) if focal_length_px else estimate_default_focal_px(info.width, info.height)
    cache = DepthCache.create(
        target_dir,
        backend=backend_id,
        source_path=src,
        working_video_path=working_video,
        width=info.width,
        height=info.height,
        fps=info.fps,
        num_frames=info.frame_count,
        focallength_px=est_focal,
        dtype=dtype,
        cfr_normalized=cfr_normalized,
        input_size=input_size,
        precision=precision,
    )

    try:
        backend = create_backend(
            backend_id,
            accept_cc_by_nc=accept_cc_by_nc,
            accept_apple_amlr=accept_apple_amlr,
            device=device,
            precision=precision,
            input_size=input_size,
            focal_length_px=focal_length_px,
        )
        written = 0
        for df in backend.infer_frames(
            iter_video_frames(working_video, max_frames=info.frame_count),
            width=info.width,
            height=info.height,
            fps=info.fps,
            total_frames=info.frame_count,
            progress_cb=progress_cb,
        ):
            if df.index >= cache.meta.num_frames:
                break
            cache.write_frame(df.index, df.depth_m, focallength_px=df.focallength_px)
            written = df.index + 1

        if written == 0:
            raise RuntimeError(f"Depth backend '{backend_id}' produced zero frames for '{src.name}'.")
        cache.finalize(actual_frames=written)
    except Exception:
        cache.close()
        raise

    cache.close()
    return DepthCache.open(target_dir, mode="r")


def _probe_ffmpeg_encoders() -> dict[str, bool]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"ffmpeg": False, "h264_nvenc": False, "hevc_nvenc": False, "prores_ks": False}
    proc = subprocess.run([ffmpeg, "-v", "error", "-encoders"], capture_output=True, text=True)
    out = proc.stdout
    return {
        "ffmpeg": True,
        "h264_nvenc": "h264_nvenc" in out,
        "hevc_nvenc": "hevc_nvenc" in out,
        "prores_ks": "prores_ks" in out,
    }


def collect_doctor_report() -> dict:
    """Gather local CUDA, PyTorch SDPA, OpenEXR, FFmpeg/NVENC, and backend diagnostics."""
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0
    )
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    sdpa_ok = hasattr(torch.nn.functional, "scaled_dot_product_attention")
    enc = _probe_ffmpeg_encoders()
    dp2_installed = importlib.util.find_spec("depth_pro_2") is not None

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_ok,
        "sdpa_available": sdpa_ok,
        "openexr": getattr(OpenEXR, "__version__", "3.x"),
        "opencv": cv2.__version__,
        "pyav": av.__version__,
        "ffmpeg": enc["ffmpeg"],
        "ffprobe": shutil.which("ffprobe") is not None,
        "nvenc_h264": enc["h264_nvenc"],
        "nvenc_hevc": enc["hevc_nvenc"],
        "prores_ks": enc["prores_ks"],
        "depth_pro_2_installed": dp2_installed,
        "backends": [spec.to_dict() for spec in BACKEND_REGISTRY.values()],
    }
