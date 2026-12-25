"""Unit tests for temporal window stitching, disk memmap cache, and consent gates."""

from __future__ import annotations

import numpy as np
import pytest

from focuspull.backends import (
    ChunkStitcher,
    ConsentError,
    check_backend_consent,
)
from focuspull.cache import CacheError, DepthCache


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
