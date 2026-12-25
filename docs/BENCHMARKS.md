# FocusPull RTX 4090 Benchmarks (1080p & 4K)

Measured live on **NVIDIA GeForce RTX 4090 (23.99 GB VRAM)**, Windows, Python 3.11.9, PyTorch `2.6.0+cu124` (native SDPA, no `flash-attn`/`xformers`), `bf16` precision.

Reproduce with:

```powershell
python scripts/benchmark_depth.py --accept-apple-amlr --backends vda-metric-small depthpro2-l --frames-1080p 36 --frames-4k 24 --precision bf16 --out-json docs/benchmarks.json
```

## Results

| Backend | License | Resolution | Frames | Model Load | Inference | Throughput | Peak Alloc VRAM | Peak Reserved VRAM | Focal Length (px) | Temporal MAD (m) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vda-metric-small` | Apache-2.0 | 1920x1080 | 36 | 1.35 s | 4.01 s | **8.97 fps** | 2.60 GB | 3.09 GB | 2058.7 (pinhole) | 0.2288 |
| `vda-metric-small` | Apache-2.0 | 3840x2160 | 24 | 0.63 s | 5.39 s | **4.45 fps** | 2.42 GB | 4.07 GB | 4117.5 (pinhole) | 0.2631 |
| `depthpro2-l` | Apple AMLR | 1920x1080 | 36 | 5.02 s | 20.98 s | **1.72 fps** | 8.70 GB | 13.04 GB | 3726.0 (FOVEstimator) | 0.4896 |
| `depthpro2-l` (`max_infer_dim=1920`) | Apple AMLR | 3840x2160 | 24 | 4.26 s | 15.89 s | **1.51 fps** | 8.52 GB | 12.86 GB | 8114.1 (FOVEstimator) | 0.5669 |

## Key Engineering Notes

- **Why `DepthPro2Backend` caps `max_infer_dim=1920` for 4K**: `DepthPro2.forward()` encodes frames at native resolution (unlike Video-Depth-Anything, which resizes internally to 518). Running raw 3840x2160 with a 16-frame window exceeds 24 GB VRAM and spills into Windows shared system memory (24.05 GB VRAM used, GPU stalls at ~26% PCIe thrashing). Capping the inference long edge to 1920px (multiple-of-32 aligned), proportionally rescaling `focallength_px`, and bilinearly upsampling depth back to 3840x2160 keeps peak reserved VRAM at **12.86 GB** and achieves **1.51 fps** at 4K. Pair with `--edge-refine` to snap upsampled 4K depth silhouettes to full 4K RGB edges.
- **VDA-Small vs DepthPro2-L**: `vda-metric-small` is ~5.2x faster at 1080p, uses 4.2x less VRAM, and is commercially permissive (`Apache-2.0`). `depthpro2-l` adds a learned `FOVEstimator` and sharper native 1080p boundary detail under Apple's non-commercial `apple-amlr` license.
