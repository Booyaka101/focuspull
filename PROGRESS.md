# FocusPull Build Progress

## Status: v1.1.0 Complete and Verified

All v1.0.0 deliverables AND all 5 requested v1.1.0 features are implemented, tested, and verified live on Windows + NVIDIA RTX 4090.

## Verified Working (v1.1.0)
- **Bidirectional Point-Tracker Auto-Follow Focus**: pyramidal Lucas-Kanade optical flow with forward-backward consistency, occlusion hold, Savitzky-Golay smoothing, and RDP keyframe simplification (`tracker.py`, `--track-point`, `POST /api/track`, Studio UI **Auto-Track Subject** button).
- **RGB-Guided Depth-Edge Refinement**: 2-iteration 3-channel RGB Guided Filter in inverse-depth space on CUDA (`refine.py`, `--edge-refine`, live preview, bokeh render, and EXR export).
- **ACES & Cinema Log Transfer Curves**: exact bidirectional `srgb`, `rec709`, `slog3`, `vlog`, `apple_log`, and `acescct` linear-light curves (`color.py`, `--color-space`, Studio UI dropdown).
- **Draggable & Zoomable Keyframe Timeline**: direct pointer drag of keyframe handles (frame + meters with live HUD), `1x` to `16x` zoom via buttons/mouse wheel, and pan bar for long clips (`Timeline.tsx`).
- **Live RTX 4090 1080p & 4K Benchmark**: installed `ml-depth-pro-2` + `pillow-heif`, proved and fixed 4K `DepthPro2-L` VRAM spill via `max_infer_dim=1920`, and recorded full measured numbers for `vda-metric-small` (8.97 fps @ 1080p, 4.45 fps @ 4K) and `depthpro2-l` (1.72 fps @ 1080p, 1.51 fps @ 4K) in `docs/BENCHMARKS.md`.
- **Packaging & QA**: `focuspull-1.1.0-py3-none-any.whl` verified with bundled static UI, zero em dashes, zero sibling function clones, and 24/24 pytest tests passing.

## Next Steps (Future v1.2+ Ideas)
1. **Multi-point / CoTracker3 optional backend**: pluggable deep point tracker for heavy 360-degree subject rotations or long multi-second occlusions.
2. **10-bit ProRes / DNxHR ingest decoding**: direct 10-bit `rgb48le` decoding path in `video.py` so 10-bit Log footage stays 16-bit end-to-end without 8-bit quantization before linearization.
3. **Interactive split-wipe drag handle on canvas**: let users drag the vertical split-wipe divider directly over the preview image in Split Wipe mode.
