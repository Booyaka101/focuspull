# Changelog

All notable changes to FocusPull are documented in this file.

## [1.3.0] - 2027-01-02

### Changed
- **Booyaka v3 design system (`tokens.css`, `studio.css`, `Modals.tsx`, `App.tsx`)**: upgraded the Studio UI from Warm Stone / Matte Carbon (v2) to Pure Paper Light / Crisp Obsidian Dark (v3) with Signal Terracotta accent, translucent semantic tints, subtle elevation shadows (`--shadow-sm`, `--shadow-md`), refined radii, tinted easing pills, grouped export deliverable switches with live selected count, sentence-case headings, and flat neutral disabled states.
- **Pre-paint theme & embed sync (`index.html`, `App.tsx`)**: added an inline boot script setting `data-theme` from `localStorage["booyaka:theme"]` or `prefers-color-scheme` plus `?embed=1`, live system scheme change tracking when unset, and same-origin `booyaka:theme` `postMessage` sync.

### Added
- **Upgraded SVG focus timeline (`Timeline.tsx`)**: measures container dimensions with `ResizeObserver`, renders an accent area gradient, frame tick gridlines with min/max depth labels, a playhead triangle marker, and easing-specific keyframe shapes (`circle` cubic, `rect` linear, `diamond` hold).
- **Overlay mode shortcuts & split-wipe tags (`App.tsx`)**: added `1` to `5` keyboard shortcuts to switch overlay modes (documented in the shortcuts popover) and corner `Source` / `Bokeh` tags in split wipe view.

### Fixed
- Hid timeline frame tick labels within `56px` of the right edge to prevent overlap with the min-depth label.
- Added `onPointerCancel` handling on the timeline scrubber so cancelled drags clear the drag HUD.

## [1.2.0] - 2027-01-01

### Added
- **Camera sensor-width presets**: selectable `full_frame` (36.0 mm), `super35` (24.89 mm), `apsc` (23.5 mm), `mft` (17.3 mm), and `phone` (6.4 mm) presets plus custom numeric millimeter values via `--sensor-width`, FastAPI requests, Studio UI (`Camera sensor` selector), peaking overlay, bokeh render, DaVinci Resolve `.setting`, and Blender Compositor script (`cam_data.sensor_width`).
- **Slider divergence indicator in Studio UI**: surfaces a clickable `Update F<n>` / `Unkeyed · +F<n>` pill in `03 / OPTICS & BOKEH` when focus or aperture sliders differ from the active keyframe or spline curve.
- **Blender 5.0+ Compositor export**: `export_blender_script` now emits version-aware Python targeting both Blender 5.0+ (`scene.compositing_node_group`, `CompositorNodeTree`, `tree.interface.new_socket`, `NodeGroupOutput`) and Blender 4.x (`scene.use_nodes`, `scene.node_tree`, `CompositorNodeComposite`) with dynamic `focuspull.__version__` headers.

### Fixed
- **Blender script Python serialization**: replaced `json.dumps` with `pprint.pformat` for `KEYFRAMES` so `None` fields no longer emit `null` and crash with `NameError` when run in Blender.
- **DaVinci Resolve `.setting` macro**: emitted Fusion `BezierSpline` step-hold flags (`StepOut = true` on `hold` keyframes, `StepIn = true` on the next keyframe) instead of `Linear = false`, and bound `NumberIn5` to `FocusPull_VariBlur.BlurSize` so `RedExpression` scales dynamically with BlurSize.
- **Log-aware highlight bloom threshold**: wired `color.default_highlight_threshold(color_space)` (`0.95` for Log/ACES, `0.85` otherwise) when omitted, raised `ExportRequest.highlight_threshold` cap to `4.0`, and added `--highlight-threshold` plus `preview_frame` forwarding.
- **Depth cache reuse validation**: added optional `input_size` and `precision` fields to `DepthCacheMeta` (compatible with legacy `meta.json`) and required `source_sha256`, `backend`, `width`, `height`, `dtype`, `input_size`, `precision`, and explicit `focallength_px` to match before reusing a cached depth volume.
- **Non-zero PTS seek drift**: offset both `target_pts` and `est_idx` by `stream.start_time or 0` in `video.py:read_frame_at`.
- **NVENC-to-software fallback**: rewrote `-c:v`, `-preset`, and `-cq` flag-value pairs without corrupting matching substrings in input or output paths.
- **Studio Auto-Track & keyframe easing**: stored `frame` on the clicked `reticle` so Auto-Track seeds from the clicked frame after scrubbing away, and preserved existing keyframe `easing` (plus `pick_x`/`pick_y`) in `upsertKeyframe`.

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
