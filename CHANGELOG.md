# Changelog

All notable changes to FocusPull are documented in this file.

## [1.1.0] - 2026-12-25

### Added
- **Bidirectional optical-flow point tracker (`focuspull.tracker`)**: tracks a clicked subject forward and backward via pyramidal Lucas-Kanade optical flow with forward-backward consistency checking, occlusion hold, Savitzky-Golay depth smoothing, and Ramer-Douglas-Peucker spline simplification. Available via CLI (`--track-point "frame:x:y"`), REST (`POST /api/track`), and the Studio UI **Auto-Track Subject** button.
- **RGB-guided depth-edge refinement (`focuspull.refine`)**: multi-iteration 3-channel RGB Guided Filter operating in inverse-depth space on CUDA to snap coarse monocular depth edges tightly to sharp hair, foliage, and subject silhouettes. Available in live preview, video render, and OpenEXR export (`--edge-refine`).
- **ACES & Cinema Log transfer curves (`focuspull.color`)**: exact invertible linear-light transfer functions for `srgb`, `rec709`, `slog3` (Sony S-Log3), `vlog` (Panasonic V-Log), `apple_log` (Apple Log), and `acescct` (ACEScct v1.0.3), preserving >1.0 scene-referred highlight headroom for authentic bokeh discs on Log footage (`--color-space` and Studio UI selector).
- **Draggable & zoomable Studio timeline (`Timeline.tsx`)**: direct pointer-drag keyframe handles (frame + log-depth meters with live HUD readout), `1x` to `16x` zoom via buttons or mouse wheel, and horizontal pan bar for long clips.
- **Live RTX 4090 1080p & 4K benchmark (`scripts/benchmark_depth.py`, `docs/BENCHMARKS.md`)**: measured throughput, peak VRAM, focal estimation, and temporal stability for `vda-metric-small` and `depthpro2-l` in `bf16`.

### Fixed
- **4K VRAM safety for `DepthPro2Backend`**: added `max_infer_dim=1920` scaling (multiple-of-32 aligned, proportionally rescaling `focallength_px` and bilinearly upsampling depth back to 4K) so 4K clips run at 1.51 fps in 12.86 GB reserved VRAM on RTX 4090 instead of spilling past 24 GB VRAM into shared system memory.
- Updated `DepthPro2Backend` missing-package instructions to include `pillow-heif` alongside `ml-depth-pro-2`.

## [1.0.0] - 2026-12-25

### Added
- Multi-backend temporal metric video depth engine running natively on Windows 11 PyTorch CUDA with native SDPA (no `flash-attn`, `xformers`, or `triton` required): Apache-2.0 `vda-metric-small` default plus opt-in `vda-metric-large` (`CC-BY-NC-4.0`) and Apple `depthpro2-s/b/l/h` + `FOVEstimator` (`apple-amlr`).
- Local memory-mapped disk Z-depth cache (`depths.dat` in `float32`/`float16` meters + `meta.json` clip intrinsics).
- Variable Frame Rate (VFR) detection and automatic CFR normalization for frame-locked OpenEXR export.
- Linear-light PyTorch CUDA thin-lens CoC bokeh renderer with back-to-front occlusion compositing, FFT convolution, 4 aperture blade shapes, and specular highlight bloom.
- Monotone cubic spline keyframe interpolator (`cubic`, `linear`, `hold`).
- Exporters for MP4 H.264/HEVC (NVENC/software), ProRes 422 HQ `.mov`, float32 OpenEXR `Z` sequences, 16-bit PNG depth mattes, DaVinci Resolve Free `.setting` VariBlur macros, and Blender 4.x Compositor scripts.
- Typer CLI (`doctor`, `depth`, `render`, `ui`) and bundled offline FastAPI + React/TypeScript/Vite Studio UI in the Booyaka Instrument design system.
