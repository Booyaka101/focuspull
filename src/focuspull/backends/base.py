"""Metric video depth backend protocol, registry, consent gates, and chunk stitcher."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Iterator, Literal, Protocol

import numpy as np


ConsentKind = Literal["cc-by-nc", "apple-amlr"]


class ConsentError(PermissionError):
    """Raised when a non-commercial model backend is requested without explicit consent."""

    def __init__(self, backend_id: str, consent_kind: ConsentKind, license_name: str, cli_flag: str):
        self.backend_id = backend_id
        self.consent_kind = consent_kind
        self.license_name = license_name
        self.cli_flag = cli_flag
        super().__init__(
            f"Backend '{backend_id}' uses non-commercial weights ({license_name}). "
            f"Pass {cli_flag} (or accept the non-commercial consent modal in the Studio UI) "
            f"to download and run it, or use the Apache-2.0 default 'vda-metric-small'."
        )


@dataclass(frozen=True)
class BackendSpec:
    id: str
    label: str
    repo_id: str
    checkpoint_file: str | None
    license: str
    commercial_ok: bool
    requires_consent: ConsentKind | None
    cli_consent_flag: str | None
    params_m: float
    default_window: int
    default_overlap: int
    description: str

    def to_dict(self) -> dict:
        return asdict(self)


BACKEND_REGISTRY: dict[str, BackendSpec] = {
    "vda-metric-small": BackendSpec(
        id="vda-metric-small",
        label="Metric Video Depth Anything (Small)",
        repo_id="depth-anything/Metric-Video-Depth-Anything-Small",
        checkpoint_file="metric_video_depth_anything_vits.pth",
        license="Apache-2.0",
        commercial_ok=True,
        requires_consent=None,
        cli_consent_flag=None,
        params_m=28.4,
        default_window=32,
        default_overlap=10,
        description="Default commercially permissive temporal metric video depth (outputs meters).",
    ),
    "vda-metric-large": BackendSpec(
        id="vda-metric-large",
        label="Metric Video Depth Anything (Large)",
        repo_id="depth-anything/Metric-Video-Depth-Anything-Large",
        checkpoint_file="metric_video_depth_anything_vitl.pth",
        license="CC-BY-NC-4.0",
        commercial_ok=False,
        requires_consent="cc-by-nc",
        cli_consent_flag="--accept-cc-by-nc",
        params_m=381.8,
        default_window=32,
        default_overlap=10,
        description="Higher-detail ViT-L temporal metric depth (non-commercial opt-in).",
    ),
    "depthpro2-s": BackendSpec(
        id="depthpro2-s",
        label="Apple Depth Pro 2 (Small)",
        repo_id="apple/DepthPro2-S",
        checkpoint_file="model.safetensors",
        license="Apple AMLR (Non-Commercial)",
        commercial_ok=False,
        requires_consent="apple-amlr",
        cli_consent_flag="--accept-apple-amlr",
        params_m=24.0,
        default_window=16,
        default_overlap=4,
        description="Fast Depth Pro 2 streaming model + FOVEstimator (non-commercial opt-in).",
    ),
    "depthpro2-b": BackendSpec(
        id="depthpro2-b",
        label="Apple Depth Pro 2 (Base)",
        repo_id="apple/DepthPro2-B",
        checkpoint_file="model.safetensors",
        license="Apple AMLR (Non-Commercial)",
        commercial_ok=False,
        requires_consent="apple-amlr",
        cli_consent_flag="--accept-apple-amlr",
        params_m=97.0,
        default_window=16,
        default_overlap=4,
        description="Balanced Depth Pro 2 streaming model + FOVEstimator (non-commercial opt-in).",
    ),
    "depthpro2-l": BackendSpec(
        id="depthpro2-l",
        label="Apple Depth Pro 2 (Large)",
        repo_id="apple/DepthPro2-L",
        checkpoint_file="model.safetensors",
        license="Apple AMLR (Non-Commercial)",
        commercial_ok=False,
        requires_consent="apple-amlr",
        cli_consent_flag="--accept-apple-amlr",
        params_m=334.0,
        default_window=16,
        default_overlap=4,
        description="Sharp boundary metric video depth + FOVEstimator in bf16 (non-commercial opt-in).",
    ),
    "depthpro2-h": BackendSpec(
        id="depthpro2-h",
        label="Apple Depth Pro 2 (Huge)",
        repo_id="apple/DepthPro2-H",
        checkpoint_file="model.safetensors",
        license="Apple AMLR (Non-Commercial)",
        commercial_ok=False,
        requires_consent="apple-amlr",
        cli_consent_flag="--accept-apple-amlr",
        params_m=872.0,
        default_window=16,
        default_overlap=4,
        description="Maximum-detail Depth Pro 2 model + FOVEstimator in bf16 (non-commercial opt-in).",
    ),
}

DEFAULT_BACKEND_ID = "vda-metric-small"


def get_backend_spec(backend_id: str) -> BackendSpec:
    spec = BACKEND_REGISTRY.get(backend_id)
    if spec is None:
        valid = ", ".join(BACKEND_REGISTRY.keys())
        raise ValueError(f"Unknown depth backend '{backend_id}'. Valid options: {valid}")
    return spec


def check_backend_consent(
    backend_id: str,
    *,
    accept_cc_by_nc: bool = False,
    accept_apple_amlr: bool = False,
) -> BackendSpec:
    """Validate that required non-commercial terms have been accepted before loading weights."""
    spec = get_backend_spec(backend_id)
    if spec.requires_consent == "cc-by-nc" and not accept_cc_by_nc:
        raise ConsentError(spec.id, "cc-by-nc", spec.license, spec.cli_consent_flag or "--accept-cc-by-nc")
    if spec.requires_consent == "apple-amlr" and not accept_apple_amlr:
        raise ConsentError(spec.id, "apple-amlr", spec.license, spec.cli_consent_flag or "--accept-apple-amlr")
    return spec


@dataclass
class DepthFrame:
    index: int
    depth_m: np.ndarray
    focallength_px: float


ProgressCallback = Callable[[int, int, str], None]


class DepthBackend(Protocol):
    spec: BackendSpec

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
        ...


def sanitize_depth_meters(
    depth: np.ndarray,
    *,
    min_m: float = 0.05,
    max_m: float = 200.0,
) -> np.ndarray:
    """Clamp non-finite, zero, and sky/infinity pixels to safe metric bounds in float32."""
    arr = np.asarray(depth, dtype=np.float32)
    # Positive inf / NaN represent sky or invalid far pixels; map to far bound before clamping.
    out = np.where(np.isfinite(arr), arr, max_m)
    return np.clip(out, min_m, max_m).astype(np.float32, copy=False)


def estimate_default_focal_px(width: int, height: int, horizontal_fov_deg: float = 50.0) -> float:
    """Estimate pinhole focal length in pixels when a backend lacks a learned FOV estimator."""
    rad = math.radians(max(10.0, min(140.0, horizontal_fov_deg)))
    return float(0.5 * max(width, height) / math.tan(0.5 * rad))


class ChunkStitcher:
    """Stitches overlapping temporal depth windows with optional median alignment and cross-fading.

    Each call to ``push_window(window_depths)`` receives an array ``(W, H, Width)`` whose first
    ``overlap`` frames overlap the tail of the previous window. The stitcher aligns the incoming
    window to the held overlap region (preserving metric scale while removing window-boundary
    steps) and cross-fades the overlap so transitions remain seamless.
    """

    def __init__(
        self,
        overlap: int,
        *,
        align_median: bool = True,
        max_scale_correction: float = 0.15,
        min_m: float = 0.05,
        max_m: float = 200.0,
    ) -> None:
        if overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        self.overlap = overlap
        self.align_median = align_median
        self.max_scale_correction = max(0.0, max_scale_correction)
        self.min_m = min_m
        self.max_m = max_m
        self._held: list[np.ndarray] = []

    def _compute_alignment_scale(
        self,
        prev_overlap: list[np.ndarray],
        next_overlap: np.ndarray,
    ) -> float:
        if not self.align_median or not prev_overlap:
            return 1.0
        ref = np.stack(prev_overlap, axis=0)
        cur = next_overlap[: len(prev_overlap)]
        # Exclude sky/clamped extremes so foreground/midground geometry anchors alignment.
        valid = (ref > self.min_m * 2.0) & (ref < self.max_m * 0.9) & (cur > self.min_m * 2.0) & (cur < self.max_m * 0.9)
        if int(np.count_nonzero(valid)) < 64:
            return 1.0
        ratios = ref[valid] / cur[valid]
        scale = float(np.median(ratios))
        if not math.isfinite(scale) or scale <= 0:
            return 1.0
        lo = 1.0 - self.max_scale_correction
        hi = 1.0 + self.max_scale_correction
        return float(np.clip(scale, lo, hi))

    def push_window(self, window_depths: np.ndarray) -> list[np.ndarray]:
        """Push one temporal window ``(N, H, W)`` and return finalized frames ready to emit."""
        frames = [
            sanitize_depth_meters(window_depths[i], min_m=self.min_m, max_m=self.max_m)
            for i in range(window_depths.shape[0])
        ]
        if not frames:
            return []

        if not self._held:
            if self.overlap == 0 or len(frames) <= self.overlap:
                self._held = frames
                return []
            emit = frames[: -self.overlap]
            self._held = frames[-self.overlap :]
            return emit

        ov = min(self.overlap, len(self._held), len(frames))
        if ov > 0:
            scale = self._compute_alignment_scale(self._held[-ov:], np.stack(frames[:ov], axis=0))
            if scale != 1.0:
                frames = [
                    sanitize_depth_meters(f * scale, min_m=self.min_m, max_m=self.max_m)
                    for f in frames
                ]
            # Endpoint-excluded ramp matches Depth Pro 2's blend_ramp so seam has no step.
            weights = np.linspace(0.0, 1.0, ov + 2, dtype=np.float32)[1:-1]
            blended = [
                (self._held[len(self._held) - ov + i] * (1.0 - weights[i]) + frames[i] * weights[i]).astype(
                    np.float32
                )
                for i in range(ov)
            ]
            combined = self._held[: len(self._held) - ov] + blended + frames[ov:]
        else:
            combined = self._held + frames

        if self.overlap == 0 or len(combined) <= self.overlap:
            self._held = combined
            return []
        emit = combined[: -self.overlap]
        self._held = combined[-self.overlap :]
        return emit

    def flush(self) -> list[np.ndarray]:
        """Return remaining held tail frames at the end of the clip."""
        tail = self._held
        self._held = []
        return tail
