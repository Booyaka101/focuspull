"""Unit tests for temporal window stitching, disk memmap cache, and consent gates."""

from __future__ import annotations

import json

import av
import numpy as np
import pytest

from focuspull.backends import (
    ChunkStitcher,
    ConsentError,
    DepthFrame,
    check_backend_consent,
)
from focuspull.cache import CacheError, DepthCache
from focuspull.pipeline import run_depth_pipeline


def test_chunk_stitcher_overlap_continuity_under_1_percent_drift():
    rng = np.random.default_rng(42)
    h, w = 48, 64
    base = np.linspace(1.2, 14.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    # 3 overlapping windows of 16 frames with 4-frame overlap; simulate 4% scale drift on window 2 & 3.
    gt = np.stack([base + 0.02 * i for i in range(40)], axis=0)
    win1 = gt[0:16]
    win2 = gt[12:28] * 1.04 + rng.normal(0, 0.005, size=(16, h, w)).astype(np.float32)
    win3 = gt[24:40] * 0.96 + rng.normal(0, 0.005, size=(16, h, w)).astype(np.float32)

    stitcher = ChunkStitcher(overlap=4, align_median=True, max_scale_correction=0.15)
    out = []
    out.extend(stitcher.push_window(win1))
    out.extend(stitcher.push_window(win2))
    out.extend(stitcher.push_window(win3))
    out.extend(stitcher.flush())

    assert len(out) == 40
    stitched = np.stack(out, axis=0)
    # Check median drift across the two stitch boundaries (frames 11->12..16 and 23->24..28).
    for boundary in (12, 24):
        rel_err = np.median(np.abs(stitched[boundary] - gt[boundary]) / gt[boundary])
        assert rel_err < 0.01, f"Drift {rel_err:.4f} exceeded 1% at boundary {boundary}"


def test_depth_cache_roundtrip_float32_and_float16(tmp_path):
    dummy_vid = tmp_path / "sample.mp4"
    dummy_vid.write_bytes(b"fake-header-bytes-for-hash" * 16)

    for dtype, tol in (("float32", 1e-6), ("float16", 1e-2)):
        cdir = tmp_path / f"cache_{dtype}"
        frame0 = np.full((32, 48), 2.25, dtype=np.float32)
        frame0[10:20, 10:20] = 1.45
        frame1 = np.full((32, 48), 9.75, dtype=np.float32)

        cache = DepthCache.create(
            cdir,
            backend="vda-metric-small",
            source_path=dummy_vid,
            working_video_path=dummy_vid,
            width=48,
            height=32,
            fps=24.0,
            num_frames=2,
            focallength_px=1120.5,
            dtype=dtype,
        )
        cache.write_frame(0, frame0)
        cache.write_frame(1, frame1)
        cache.finalize()
        cache.close()

        with DepthCache.open(cdir, mode="r") as opened:
            assert opened.meta.focallength_px == pytest.approx(1120.5)
            assert opened.meta.num_frames == 2
            np.testing.assert_allclose(opened.get_frame(0), frame0, atol=tol)
            assert opened.probe_depth(0, 15, 15, radius=2) == pytest.approx(1.45, abs=tol)
            assert opened.probe_depth(1, 24, 16, radius=2) == pytest.approx(9.75, abs=tol)
            stats = opened.frame_percentiles(0)
            assert stats["p5_m"] <= stats["median_m"] <= stats["p95_m"]


def test_depth_cache_missing_raises_clean_error(tmp_path):
    with pytest.raises(CacheError, match="incomplete or missing"):
        DepthCache.open(tmp_path / "does_not_exist")


def test_consent_gate_enforcement():
    # Apache-2.0 default requires zero consent flags.
    spec = check_backend_consent("vda-metric-small")
    assert spec.commercial_ok is True

    # CC-BY-NC-4.0 backend refuses without accept_cc_by_nc.
    with pytest.raises(ConsentError) as exc_nc:
        check_backend_consent("vda-metric-large")
    assert "--accept-cc-by-nc" in str(exc_nc.value)
    assert check_backend_consent("vda-metric-large", accept_cc_by_nc=True).id == "vda-metric-large"

    # Apple Depth Pro 2 backends refuse without accept_apple_amlr.
    for dp2_id in ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"):
        with pytest.raises(ConsentError) as exc_amlr:
            check_backend_consent(dp2_id)
        assert "--accept-apple-amlr" in str(exc_amlr.value)
        assert check_backend_consent(dp2_id, accept_apple_amlr=True).id == dp2_id


def _write_tiny_clip(path, color: int, *, width: int = 64, height: int = 48, frames: int = 3) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            rgb = np.full((height, width, 3), (color + i * 7) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_depth_cache_legacy_meta_json_compatibility(tmp_path):
    dummy_vid = tmp_path / "legacy.mp4"
    dummy_vid.write_bytes(b"legacy-clip-data" * 16)
    cdir = tmp_path / "legacy_cache"
    cache = DepthCache.create(
        cdir,
        backend="vda-metric-small",
        source_path=dummy_vid,
        working_video_path=dummy_vid,
        width=16,
        height=12,
        fps=24.0,
        num_frames=2,
        focallength_px=500.0,
    )
    cache.write_frame(0, np.full((12, 16), 2.0, dtype=np.float32))
    cache.write_frame(1, np.full((12, 16), 3.0, dtype=np.float32))
    cache.finalize()
    cache.close()

    meta_path = cdir / DepthCache.META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("input_size", None)
    meta.pop("precision", None)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with DepthCache.open(cdir, mode="r") as opened:
        assert opened.meta.input_size is None
        assert opened.meta.precision is None
        assert float(opened.get_frame(0)[0, 0]) == pytest.approx(2.0)


def test_pipeline_cache_invalidation_matrix(tmp_path, monkeypatch):
    clip_a = tmp_path / "clip_a.mp4"
    clip_b = tmp_path / "clip_b.mp4"
    _write_tiny_clip(clip_a, color=30)
    _write_tiny_clip(clip_b, color=180)
    cache_dir = tmp_path / "shared_cache"
    calls = {"n": 0}

    class FakeBackend:
        def __init__(self, focal_px: float):
            self._focal = focal_px

        def infer_frames(self, frames, *, width, height, fps, total_frames, progress_cb=None):
            for idx, _frame in enumerate(frames):
                yield DepthFrame(
                    index=idx,
                    depth_m=np.full((height, width), 2.5 + calls["n"], dtype=np.float32),
                    focallength_px=self._focal,
                )

    def _fake_create_backend(backend_id, **kwargs):
        calls["n"] += 1
        focal = kwargs.get("focal_length_px") or 640.0
        return FakeBackend(float(focal))

    monkeypatch.setattr("focuspull.pipeline.create_backend", _fake_create_backend)

    with run_depth_pipeline(clip_a, cache_dir=cache_dir, input_size=518, precision="bf16", dtype="float32") as c:
        assert calls["n"] == 1
        assert c.meta.input_size == 518
        assert c.meta.precision == "bf16"

    # Exact match reuses cache.
    with run_depth_pipeline(clip_a, cache_dir=cache_dir, input_size=518, precision="bf16", dtype="float32"):
        assert calls["n"] == 1

    # Different clip with equal resolution invalidates via source_sha256.
    with run_depth_pipeline(clip_b, cache_dir=cache_dir, input_size=518, precision="bf16", dtype="float32"):
        assert calls["n"] == 2

    # Different input_size, precision, dtype, and explicit focallength_px each invalidate.
    with run_depth_pipeline(clip_b, cache_dir=cache_dir, input_size=392, precision="bf16", dtype="float32"):
        assert calls["n"] == 3
    with run_depth_pipeline(clip_b, cache_dir=cache_dir, input_size=392, precision="fp16", dtype="float32"):
        assert calls["n"] == 4
    with run_depth_pipeline(clip_b, cache_dir=cache_dir, input_size=392, precision="fp16", dtype="float16"):
        assert calls["n"] == 5
    with run_depth_pipeline(
        clip_b,
        cache_dir=cache_dir,
        input_size=392,
        precision="fp16",
        dtype="float16",
        focal_length_px=1500.0,
    ):
        assert calls["n"] == 6
    with run_depth_pipeline(
        clip_b,
        cache_dir=cache_dir,
        input_size=392,
        precision="fp16",
        dtype="float16",
        focal_length_px=1500.0,
    ):
        assert calls["n"] == 6

    # Legacy meta.json lacking input_size/precision must invalidate rather than silently reuse.
    meta_path = cache_dir / DepthCache.META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("input_size", None)
    meta.pop("precision", None)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with run_depth_pipeline(
        clip_b,
        cache_dir=cache_dir,
        input_size=392,
        precision="fp16",
        dtype="float16",
        focal_length_px=1500.0,
    ):
        assert calls["n"] == 7
