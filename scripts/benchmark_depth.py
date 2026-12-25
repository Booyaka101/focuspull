"""Live 1080p and 4K CUDA benchmark comparing Metric-Video-Depth-Anything-Small vs Apple DepthPro2-L."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from focuspull.backends import create_backend
from focuspull.video import iter_video_frames


def generate_benchmark_clip(dst: Path, *, width: int, height: int, num_frames: int, fps: int = 24) -> Path:
    """Create a synthetic multi-depth perspective clip at exact 1080p or 4K resolution."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(dst), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "18"}

        horizon = int(height * 0.46)
        sx = width / 640.0
        sy = height / 360.0

        # Precompute static sky + ground backdrop once for fast 4K generation.
        base = np.zeros((height, width, 3), dtype=np.uint8)
        y_sky = np.linspace(0.0, 1.0, max(1, horizon), dtype=np.float32)[:, None]
        base[:horizon, :, 0] = (42 + 65 * y_sky).astype(np.uint8)
        base[:horizon, :, 1] = (58 + 75 * y_sky).astype(np.uint8)
        base[:horizon, :, 2] = (92 + 85 * y_sky).astype(np.uint8)
        y_gnd = np.linspace(0.0, 1.0, max(1, height - horizon), dtype=np.float32)[:, None]
        shade = (48 + 42 * y_gnd).astype(np.uint8)
        base[horizon:, :, 0] = shade
        base[horizon:, :, 1] = np.clip(shade.astype(np.int16) - 2, 0, 255).astype(np.uint8)
        base[horizon:, :, 2] = np.clip(shade.astype(np.int16) - 4, 0, 255).astype(np.uint8)

        vp = (width // 2, horizon)
        cv2.line(base, vp, (int(40 * sx), height), (210, 200, 180), max(2, int(2 * sx)), cv2.LINE_AA)
        cv2.line(base, vp, (width - int(40 * sx), height), (210, 200, 180), max(2, int(2 * sx)), cv2.LINE_AA)
        cv2.rectangle(base, (int(width * 0.68), horizon - int(30 * sy)), (int(width * 0.84), horizon + int(25 * sy)), (34, 110, 74), -1)
        cv2.rectangle(base, (int(width * 0.75), horizon + int(25 * sy)), (int(width * 0.77), int(height * 0.78)), (90, 90, 95), -1)

        for f in range(num_frames):
            img = base.copy()
            sway = int(round(12 * sx * np.sin(2.0 * np.pi * f / max(1, num_frames))))
            cx = int(width * 0.28) + sway
            cv2.ellipse(img, (cx, int(height * 0.78)), (int(68 * sx), int(95 * sy)), 0, 0, 360, (185, 76, 48), -1)
            cv2.circle(img, (cx, int(height * 0.44)), int(44 * sx), (224, 186, 158), -1)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return dst


def run_one(
    backend_id: str,
    clip_path: Path,
    *,
    width: int,
    height: int,
    num_frames: int,
    precision: str,
    accept_apple_amlr: bool,
    accept_cc_by_nc: bool,
) -> dict:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    backend = create_backend(
        backend_id,
        precision=precision,
        accept_apple_amlr=accept_apple_amlr,
        accept_cc_by_nc=accept_cc_by_nc,
    )
    # Trigger weight load before timing inference loop, then measure pure streaming pass.
    if hasattr(backend, "_load_model"):
        t_load0 = time.perf_counter()
        backend._load_model()
        load_s = time.perf_counter() - t_load0
    else:
        load_s = 0.0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    prev = None
    diffs: list[float] = []
    min_m = float("inf")
    max_m = 0.0
    meds: list[float] = []
    focal_px = 0.0
    count = 0

    for df in backend.infer_frames(
        iter_video_frames(clip_path, max_frames=num_frames),
        width=width,
        height=height,
        fps=24.0,
        total_frames=num_frames,
    ):
        d = df.depth_m
        focal_px = df.focallength_px
        min_m = min(min_m, float(np.min(d)))
        max_m = max(max_m, float(np.max(d)))
        meds.append(float(np.median(d)))
        if prev is not None:
            diffs.append(float(np.mean(np.abs(d - prev))))
        prev = d
        count += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)
    else:
        peak_alloc_gb = 0.0
        peak_res_gb = 0.0

    elapsed_s = time.perf_counter() - t0
    fps = count / max(1e-6, elapsed_s)

    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "backend": backend_id,
        "resolution": f"{width}x{height}",
        "frames": count,
        "precision": precision,
        "load_s": round(load_s, 2),
        "infer_s": round(elapsed_s, 2),
        "fps": round(fps, 2),
        "peak_alloc_vram_gb": round(peak_alloc_gb, 2),
        "peak_reserved_vram_gb": round(peak_res_gb, 2),
        "focallength_px": round(focal_px, 1),
        "depth_min_m": round(min_m, 2),
        "depth_median_m": round(float(np.median(meds)) if meds else 0.0, 2),
        "depth_max_m": round(max_m, 2),
        "temporal_mad_m": round(float(np.mean(diffs)) if diffs else 0.0, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FocusPull metric depth backends at 1080p and 4K.")
    parser.add_argument("--accept-apple-amlr", action="store_true", help="Enable Apple DepthPro2-L benchmark.")
    parser.add_argument("--accept-cc-by-nc", action="store_true", help="Enable VDA-Large benchmark.")
    parser.add_argument("--backends", nargs="+", default=["vda-metric-small", "depthpro2-l"])
    parser.add_argument("--frames-1080p", type=int, default=36)
    parser.add_argument("--frames-4k", type=int, default=24)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"GPU: {gpu} ({vram} GB VRAM) | PyTorch {torch.__version__} | precision={args.precision}")

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="focuspull_bench_") as td:
        td_path = Path(td)
        clip_1080 = generate_benchmark_clip(td_path / "bench_1080p.mp4", width=1920, height=1080, num_frames=args.frames_1080p)
        clip_4k = generate_benchmark_clip(td_path / "bench_4k.mp4", width=3840, height=2160, num_frames=args.frames_4k)

        for bid in args.backends:
            for label, clip, w, h, n in (
                ("1080p", clip_1080, 1920, 1080, args.frames_1080p),
                ("4K", clip_4k, 3840, 2160, args.frames_4k),
            ):
                print(f"Running {bid} @ {label} ({w}x{h}, {n} frames)...", flush=True)
                row = run_one(
                    bid,
                    clip,
                    width=w,
                    height=h,
                    num_frames=n,
                    precision=args.precision,
                    accept_apple_amlr=args.accept_apple_amlr,
                    accept_cc_by_nc=args.accept_cc_by_nc,
                )
                results.append(row)
                print(json.dumps(row), flush=True)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"gpu": gpu, "vram_gb": vram, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
