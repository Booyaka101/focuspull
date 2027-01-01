# FocusPull

Offline Windows 11 + NVIDIA CUDA desktop studio and CLI for temporally consistent metric video depth estimation, click-to-focus & auto-tracked rack-focus bokeh rendering, and linear 32-bit float OpenEXR Z-depth VFX export.

Built for editors, colorists, and VFX artists who want shallow depth of field and frame-locked Z-depth passes on deep-focus or cinema Log footage without cloud uploads, subscriptions, or Linux-only `flash-attn`/`triton` builds.

![FocusPull Studio Dark](docs/studio_dark.png)

![FocusPull Studio Light](docs/studio_light.png)

## What It Solves

- **Temporal flicker on video depth**: single-frame depth models shimmer across frames; FocusPull runs overlapping temporal windows (`Metric-Video-Depth-Anything` or opt-in `Apple Depth Pro 2`) with median-aligned overlap cross-fading so focus planes hold steady.
- **Commercial vs. non-commercial licensing**: ships with Apache-2.0 `depth-anything/Metric-Video-Depth-Anything-Small` as the zero-prompt default. Non-commercial checkpoints (`CC-BY-NC-4.0` Large and Apple's `apple-amlr` Depth Pro 2) are strictly opt-in behind explicit CLI flags and Studio UI consent modals; no weights are bundled or redistributed.
- **Real optical bokeh, Log/ACES pipelines & VFX handoff**: renders thin-lens Circle-of-Confusion (CoC) bokeh in scene-referred linear light across `sRGB`, `Rec.709`, `Sony S-Log3`, `Panasonic V-Log`, `Apple Log`, and `ACEScct` transfer curves on CUDA with occlusion-ordered layers, RGB-guided depth-edge refinement, selectable camera sensor presets (`full_frame`, `super35`, `apsc`, `mft`, `phone`, or custom mm), selectable aperture blades (`circular`, `6-blade`, `8-blade`, `anamorphic`), log-aware specular highlight bloom, bidirectional optical-flow subject auto-tracking, 32-bit float OpenEXR `Z` sequences, 16-bit depth mattes, DaVinci Resolve Free Fusion `.setting` VariBlur macros, and Blender 4.x / 5.0+ Compositor scripts.

## Requirements

- Windows 11 (or Windows 10) with an NVIDIA CUDA GPU (tested on RTX 4090, 24 GB VRAM)
- Python 3.11+ with PyTorch CUDA (`torch>=2.5`, native PyTorch SDPA, no `flash-attn`/`xformers`/`triton` required)
- `ffmpeg` and `ffprobe` on `PATH` (NVENC `h264_nvenc`/`hevc_nvenc` used automatically when available, with `libx264`/`libx265` fallback)

## Install

```powershell
git clone https://github.com/Booyaka101/focuspull.git
cd focuspull
python -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

Verify your local CUDA, OpenEXR, and FFmpeg/NVENC setup:

```powershell
focuspull doctor
```

Measured output on Windows + RTX 4090:

```text
FocusPull v1.1.0 environment check
  OS / Python : Windows 10 / Python 3.11.9
  PyTorch     : 2.6.0+cu124 (CUDA=True, bf16=True, SDPA=True)
  GPU         : NVIDIA GeForce RTX 4090 (23.99 GB VRAM)
  OpenEXR     : 3.5.5 | OpenCV 5.0.0 | PyAV 18.1.0
  FFmpeg      : available=True | NVENC H.264=True | NVENC HEVC=True | ProRes=True
  DepthPro2   : opt-in package installed=True
  Backends:
    - vda-metric-small   Apache-2.0                   default, no prompt
    - vda-metric-large   CC-BY-NC-4.0                 opt-in (--accept-cc-by-nc)
    - depthpro2-s        Apple AMLR (Non-Commercial)  opt-in (--accept-apple-amlr)
    - depthpro2-b        Apple AMLR (Non-Commercial)  opt-in (--accept-apple-amlr)
    - depthpro2-l        Apple AMLR (Non-Commercial)  opt-in (--accept-apple-amlr)
    - depthpro2-h        Apple AMLR (Non-Commercial)  opt-in (--accept-apple-amlr)
```

### Optional: Apple Depth Pro 2 (Non-Commercial Research Opt-In)

If you want to use `depthpro2-s/b/l/h` + `FOVEstimator` for non-commercial work, install `pillow-heif` and Apple's package separately, then pass `--accept-apple-amlr`:

```powershell
pip install pillow-heif
pip install --no-deps git+https://github.com/apple-aiml-research/ml-depth-pro-2.git
focuspull depth clip.mp4 --backend depthpro2-l --accept-apple-amlr
```

## RTX 4090 Benchmarks (1080p & 4K, `bf16`)

Full methodology and notes in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), reproducible via `python scripts/benchmark_depth.py --accept-apple-amlr`.

| Backend | License | Resolution | Frames | Throughput | Peak Alloc VRAM | Peak Reserved VRAM | Focal Length (px) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vda-metric-small` | Apache-2.0 | 1920x1080 | 36 | **8.97 fps** | 2.60 GB | 3.09 GB | 2058.7 (pinhole) |
| `vda-metric-small` | Apache-2.0 | 3840x2160 | 24 | **4.45 fps** | 2.42 GB | 4.07 GB | 4117.5 (pinhole) |
| `depthpro2-l` | Apple AMLR | 1920x1080 | 36 | **1.72 fps** | 8.70 GB | 13.04 GB | 3726.0 (FOVEstimator) |
| `depthpro2-l` (`max_infer_dim=1920`) | Apple AMLR | 3840x2160 | 24 | **1.51 fps** | 8.52 GB | 12.86 GB | 8114.1 (FOVEstimator) |

`DepthPro2Backend` automatically caps its internal inference long edge at 1920px on 4K clips (rescaling `focallength_px` and upsampling depth back to 3840x2160) so 4K runs never spill past 24 GB VRAM into shared system memory. Pair with `--edge-refine` to snap upsampled 4K silhouettes to native RGB edges.

## Usage

### 1. Interactive Local Studio UI

```powershell
focuspull ui
# or preload a clip directly:
focuspull ui --video examples\street_walk_demo.mp4
```

Opens on `http://127.0.0.1:8765` (loopback only, zero external CDN requests):

- Load a clip by local path or file upload, then run metric depth estimation into a local memory-mapped disk cache.
- Click anywhere on the frame to probe metric depth in meters and lock a focus keyframe, or click **Auto-Track Subject** to follow a moving subject bidirectionally across the whole clip via optical flow.
- Drag keyframe handles directly on the zoomable (`1x` to `16x`) spline timeline, cycle per-keyframe easing (`cubic`, `linear`, `hold`), pick transfer curves (`sRGB`, `Rec.709`, `S-Log3`, `V-Log`, `Apple Log`, `ACEScct`), and toggle **RGB-guided edge refinement**.
- Inspect `Bokeh`, `Source`, `Depth Z`, `Peaking`, and `Split Wipe` overlays live, then open **Render & Export Deliverables** (`Ctrl+Enter`).

### 2. CLI Pipeline

Estimate metric depth (meters) into a local disk cache:

```powershell
focuspull depth examples\street_walk_demo.mp4
```

Render a smooth cubic rack-focus pull (`1.45 m` at frame 0 to `11.80 m` at frame 36, `f/1.4`) with RGB-guided edge refinement, S-Log3/sRGB transfer support, float32 OpenEXR Z-depth, DaVinci Resolve Free `.setting`, and Blender Compositor script:

```powershell
focuspull render examples\street_walk_demo.mp4 `
  --keyframes "0:1.45:1.4,36:11.80:1.4" `
  --aperture circular `
  --sensor-width super35 `
  --color-space srgb `
  --edge-refine `
  --output street_walk_focuspull.mp4 `
  --exr-dir street_walk_zdepth `
  --resolve-setting FocusPull_ResolveFree.setting `
  --blender-script focuspull_blender_comp.py
```

Or auto-follow a moving subject from a clicked pixel `(frame:x:y)` with zero manual keyframes:

```powershell
focuspull render examples\street_walk_demo.mp4 `
  --track-point "0:358:396" `
  --fstop 1.4 `
  --edge-refine `
  --output street_walk_autofollow.mp4
```

## Configuration & Data Formats

- **Local checkpoint override (air-gapped machines)**: set `FOCUSPULL_CHECKPOINT_DIR` to a folder containing `metric_video_depth_anything_vits.pth` (or `vitl.pth`) to skip Hugging Face downloads completely.
- **VFR smartphone clips**: `probe_video` detects variable frame rate streams via frame-rate divergence and packet PTS jitter; by default `focuspull depth` normalizes VFR inputs to CFR before indexing so OpenEXR sequences stay frame-locked (`--no-normalize-vfr` disables this).
- **OpenEXR Z-depth layout**: single-part scanline ZIP-compressed float32 `.exr` (`frame_0001.exr`..`frame_NNNN.exr`), `Z` channel in linear meters clamped to `[0.05, 200.0]`, with header attributes `focuspull.focalLengthPx`, `focuspull.backend`, and `focuspull.frameIndex`.
- **Camera sensor presets**: `--sensor-width` accepts `full_frame` (36.0 mm), `super35` (24.89 mm), `apsc` (23.5 mm), `mft` (17.3 mm), `phone` (6.4 mm), or any custom millimeter value in `(0, 100]`, threaded through bokeh rendering, Resolve `.setting`, and Blender camera setup.
- **Highlight bloom threshold**: `--highlight-threshold` defaults automatically from `--color-space` (`0.95` for Log/ACES, `0.85` for sRGB/Rec.709) and accepts scene-referred values in `[0.2, 4.0]`.
- **Video formats**: `--format mp4_h264` (NVENC/x264), `--format mp4_hevc` (NVENC/x265), `--format prores_422_hq` (10-bit 4:2:2 `.mov`).

## Limitations

- `Metric-Video-Depth-Anything-Small` estimates monocular metric depth without a learned FOV head, so focal length defaults to a 50-degree pinhole estimate unless you pass `--focal-px` (or opt into `depthpro2-*` with `FOVEstimator`).
- Extreme foreground occlusions (transparent glass, heavy motion blur) may still benefit from manual mask refinement in DaVinci Resolve Fusion or Blender using the exported 32-bit OpenEXR `Z` sequence.
- FocusPull targets local desktop GPU workflows (no native C++ Resolve OFX plugin, 3D Gaussian splatting, stereo calibration, or cloud rendering).

## Testing

```powershell
pytest -v
```

Tests cover thin-lens CoC monotonicity and sky/NaN clamping, aperture PSF kernels, overlapping temporal window stitching (`<1%` median drift), `float32`/`float16` memmap cache round-trips and full cache invalidation checks, consent-gate enforcement, cubic keyframe easing, bit-exact float32 OpenEXR round-trips, VFR detection and CFR normalization, non-zero `start_time` video seeking, fake `bpy` 4.x/5.0+ execution of exported Blender scripts, Resolve step-hold / `NumberIn5` macros, all 6 Log/ACES transfer curves, RGB-guided depth silhouette refinement, bidirectional optical-flow point tracking, plus an end-to-end RTX 4090 inference + NVENC render + Playwright Studio UI test (click-to-focus, timeline drag/zoom, sensor presets, easing preservation, auto-track reticle frame, and consent modal).

## First Distribution Step

Publish v1.2.0 as a GitHub Release on `Booyaka101/focuspull` with the built wheel, the RTX 4090 1080p/4K benchmark table, and a 15-second before/after rack-focus comparison clip, then share it in `r/davinciresolve` and `r/LocalLLaMA` / `r/VFX`.

## License

Dual-licensed under **AGPL-3.0-or-later** and a **Commercial License**.

Copyright (C) 2026 Christo Bosch (`Booyaka101`). For commercial licensing inquiries (closed-source redistribution or hosted/SaaS integration without AGPL-3.0 disclosure obligations), contact `cbosch101@gmail.com`.
