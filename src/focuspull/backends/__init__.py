"""Backend factory and registry exports."""

from __future__ import annotations

from .base import (
    BACKEND_REGISTRY,
    DEFAULT_BACKEND_ID,
    BackendSpec,
    ChunkStitcher,
    ConsentError,
    DepthBackend,
    DepthFrame,
    ProgressCallback,
    check_backend_consent,
    estimate_default_focal_px,
    get_backend_spec,
    sanitize_depth_meters,
)
from .depthpro2 import DepthPro2Backend
from .vda_metric import VDAMetricBackend


def create_backend(
    backend_id: str = DEFAULT_BACKEND_ID,
    *,
    accept_cc_by_nc: bool = False,
    accept_apple_amlr: bool = False,
    device: str | None = None,
    precision: str = "bf16",
    focal_length_px: float | None = None,
    input_size: int = 518,
    window: int | None = None,
    overlap: int | None = None,
) -> DepthBackend:
    """Instantiate a consent-checked depth backend by registry ID."""
    spec = check_backend_consent(
        backend_id,
        accept_cc_by_nc=accept_cc_by_nc,
        accept_apple_amlr=accept_apple_amlr,
    )
    if spec.id.startswith("vda-metric-"):
        return VDAMetricBackend(
            spec.id,
            accept_cc_by_nc=accept_cc_by_nc,
            device=device,
            precision=precision,
            input_size=input_size,
            focal_length_px=focal_length_px,
        )
    if spec.id.startswith("depthpro2-"):
        return DepthPro2Backend(
            spec.id,
            accept_apple_amlr=accept_apple_amlr,
            device=device,
            precision=precision,
            window=window if window is not None else spec.default_window,
            overlap=overlap if overlap is not None else spec.default_overlap,
            focal_length_px=focal_length_px,
        )
    raise ValueError(f"Unsupported backend ID: {backend_id}")


__all__ = [
    "BACKEND_REGISTRY",
    "DEFAULT_BACKEND_ID",
    "BackendSpec",
    "ChunkStitcher",
    "ConsentError",
    "DepthBackend",
    "DepthFrame",
    "DepthPro2Backend",
    "ProgressCallback",
    "VDAMetricBackend",
    "check_backend_consent",
    "create_backend",
    "estimate_default_focal_px",
    "get_backend_spec",
    "sanitize_depth_meters",
]
