"""Memory-mapped local disk cache for metric Z-depth maps and clip intrinsics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np

from .backends.base import sanitize_depth_meters

CacheDType = Literal["float32", "float16"]


class CacheError(RuntimeError):
    """Raised when a depth cache directory is missing, corrupt, or incompatible."""


@dataclass
class DepthCacheMeta:
    version: int
    backend: str
    source_path: str
    working_video_path: str
    source_sha256: str
    width: int
    height: int
    fps: float
    num_frames: int
    focallength_px: float
    dtype: CacheDType
    cfr_normalized: bool
    depth_min_m: float
    depth_max_m: float
    created_at: str
    input_size: int | None = None
    precision: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> DepthCacheMeta:
        return cls(**data)


def hash_video_header(path: str | Path, chunk_bytes: int = 2 * 1024 * 1024) -> str:
    """Fast content fingerprint using file size plus first/last 2 MiB."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    with p.open("rb") as fh:
        h.update(fh.read(chunk_bytes))
        if size > chunk_bytes:
            fh.seek(max(0, size - chunk_bytes))
            h.update(fh.read(chunk_bytes))
    return h.hexdigest()[:16]


def default_cache_dir(video_path: str | Path, backend: str, root: str | Path | None = None) -> Path:
    base = Path(root) if root else Path(video_path).resolve().parent / ".focuspull_cache"
    digest = hash_video_header(video_path)
    stem = Path(video_path).stem
    return base / f"{stem}_{digest}_{backend}"


class DepthCache:
    """Memory-mapped ``(N, H, W)`` float32/float16 metric Z-depth store with JSON intrinsics."""

    META_NAME = "meta.json"
    DATA_NAME = "depths.dat"

    def __init__(self, cache_dir: str | Path, meta: DepthCacheMeta, memmap: np.memmap) -> None:
        self.cache_dir = Path(cache_dir)
        self.meta = meta
        self._memmap = memmap
        self._observed_min = float("inf")
        self._observed_max = 0.0

    @classmethod
    def create(
        cls,
        cache_dir: str | Path,
        *,
        backend: str,
        source_path: str | Path,
        working_video_path: str | Path,
        width: int,
        height: int,
        fps: float,
        num_frames: int,
        focallength_px: float,
        dtype: CacheDType = "float32",
        cfr_normalized: bool = False,
        input_size: int | None = None,
        precision: str | None = None,
    ) -> DepthCache:
        if dtype not in ("float32", "float16"):
            raise CacheError(f"Cache dtype must be 'float32' or 'float16', got '{dtype}'.")
        if num_frames <= 0 or width <= 0 or height <= 0:
            raise CacheError(f"Invalid cache shape ({num_frames}, {height}, {width}).")

        target = Path(cache_dir)
        target.mkdir(parents=True, exist_ok=True)
        np_dtype = np.float32 if dtype == "float32" else np.float16
        dat_path = target / cls.DATA_NAME
        mm = np.memmap(dat_path, mode="w+", dtype=np_dtype, shape=(num_frames, height, width))
        meta = DepthCacheMeta(
            version=1,
            backend=backend,
            source_path=str(Path(source_path).resolve()),
            working_video_path=str(Path(working_video_path).resolve()),
            source_sha256=hash_video_header(source_path),
            width=int(width),
            height=int(height),
            fps=float(fps),
            num_frames=int(num_frames),
            focallength_px=float(focallength_px),
            dtype=dtype,
            cfr_normalized=bool(cfr_normalized),
            depth_min_m=0.05,
            depth_max_m=200.0,
            created_at=datetime.now(timezone.utc).isoformat(),
            input_size=int(input_size) if input_size is not None else None,
            precision=precision,
        )
        cache = cls(target, meta, mm)
        cache._write_meta()
        return cache

    @classmethod
    def open(cls, cache_dir: str | Path, *, mode: Literal["r", "r+"] = "r") -> DepthCache:
        target = Path(cache_dir)
        meta_path = target / cls.META_NAME
        dat_path = target / cls.DATA_NAME
        if not meta_path.exists() or not dat_path.exists():
            raise CacheError(f"Depth cache incomplete or missing at: {target}")
        try:
            meta = DepthCacheMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception as exc:
            raise CacheError(f"Corrupt depth cache metadata at '{meta_path}': {exc}") from exc

        np_dtype = np.float32 if meta.dtype == "float32" else np.float16
        expected_bytes = meta.num_frames * meta.height * meta.width * np.dtype(np_dtype).itemsize
        actual_bytes = dat_path.stat().st_size
        if actual_bytes < expected_bytes:
            raise CacheError(
                f"Depth cache data truncated ({actual_bytes} bytes < expected {expected_bytes} bytes)."
            )
        mm = np.memmap(dat_path, mode=mode, dtype=np_dtype, shape=(meta.num_frames, meta.height, meta.width))
        return cls(target, meta, mm)

    def _write_meta(self) -> None:
        meta_path = self.cache_dir / self.META_NAME
        meta_path.write_text(json.dumps(self.meta.to_dict(), indent=2), encoding="utf-8")

    def write_frame(self, index: int, depth_m: np.ndarray, focallength_px: float | None = None) -> None:
        if not (0 <= index < self.meta.num_frames):
            raise IndexError(f"Frame index {index} out of range [0, {self.meta.num_frames})")
        clean = sanitize_depth_meters(depth_m)
        if clean.shape != (self.meta.height, self.meta.width):
            raise CacheError(
                f"Depth frame shape {clean.shape} does not match cache ({self.meta.height}, {self.meta.width})."
            )
        self._memmap[index] = clean.astype(self._memmap.dtype, copy=False)
        fmin = float(np.min(clean))
        fmax = float(np.max(clean))
        if fmin < self._observed_min:
            self._observed_min = fmin
        if fmax > self._observed_max:
            self._observed_max = fmax
        if focallength_px is not None and focallength_px > 0:
            self.meta.focallength_px = float(focallength_px)

    def finalize(self, actual_frames: int | None = None) -> None:
        """Flush memmap to disk and persist final frame count and depth bounds."""
        if actual_frames is not None and 0 < actual_frames < self.meta.num_frames:
            self.meta.num_frames = int(actual_frames)
        if self._observed_min < float("inf"):
            self.meta.depth_min_m = round(self._observed_min, 4)
        if self._observed_max > 0:
            self.meta.depth_max_m = round(self._observed_max, 4)
        self._memmap.flush()
        self._write_meta()

    def get_frame(self, index: int) -> np.ndarray:
        """Return frame ``index`` as a contiguous float32 array in linear meters."""
        idx = max(0, min(int(index), self.meta.num_frames - 1))
        return np.asarray(self._memmap[idx], dtype=np.float32)

    def probe_depth(self, index: int, x: int, y: int, radius: int = 3) -> float:
        """Return robust median metric depth (meters) around pixel ``(x, y)``."""
        depth = self.get_frame(index)
        h, w = depth.shape
        cx = max(0, min(int(x), w - 1))
        cy = max(0, min(int(y), h - 1))
        r = max(0, int(radius))
        patch = depth[max(0, cy - r) : min(h, cy + r + 1), max(0, cx - r) : min(w, cx + r + 1)]
        return float(np.median(patch))

    def frame_percentiles(self, index: int) -> dict[str, float]:
        depth = self.get_frame(index)
        p5, p50, p95 = np.percentile(depth, [5, 50, 95])
        return {
            "p5_m": round(float(p5), 3),
            "median_m": round(float(p50), 3),
            "p95_m": round(float(p95), 3),
        }

    def close(self) -> None:
        """Release underlying mmap handle cleanly (important on Windows before unlink)."""
        mm = getattr(self, "_memmap", None)
        if mm is not None:
            try:
                mm.flush()
            except Exception:
                pass
            base_mmap = getattr(mm, "_mmap", None)
            if base_mmap is not None:
                try:
                    base_mmap.close()
                except Exception:
                    pass
            self._memmap = None

    def __enter__(self) -> DepthCache:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
