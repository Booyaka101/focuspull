"""Unit tests for keyframe spline easing, float32 OpenEXR round-trip, VFR detection, and VFX exporters."""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import subprocess

import av
import cv2
import numpy as np
import pytest

from focuspull.cache import DepthCache
from focuspull.exporter import (
    export_blender_script,
    export_depth_matte_png16,
    export_resolve_setting,
    read_zdepth_exr,
    write_zdepth_exr,
)
from focuspull.keyframes import FocusKeyframe, FocusTrack, parse_cli_keyframes
from focuspull.video import normalize_to_cfr, probe_video


def test_keyframe_cubic_easing_and_cli_parsing():
    track = parse_cli_keyframes("0:1.45:1.4,72:11.80:1.4")
    f0, ap0 = track.evaluate(0)
    f36, ap36 = track.evaluate(36)
    f72, ap72 = track.evaluate(72)
    assert f0 == pytest.approx(1.45)
    assert f72 == pytest.approx(11.80)
    assert ap0 == pytest.approx(1.4)
    assert ap72 == pytest.approx(1.4)
    # Smoothstep midpoint is exact arithmetic mean; quarter-point eases in slower than linear.
    assert f36 == pytest.approx((1.45 + 11.80) / 2.0, abs=1e-3)
    f18, _ = track.evaluate(18)
    linear_18 = 1.45 + 0.25 * (11.80 - 1.45)
    assert f18 < linear_18

    # 3-keyframe PCHIP spline stays monotone without overshooting below min keyframe.
    track3 = FocusTrack(
        [
            FocusKeyframe(0, 1.5, 1.4),
            FocusKeyframe(30, 6.0, 2.8),
            FocusKeyframe(60, 12.0, 4.0),
        ]
    )
    f_arr, ap_arr = track3.sample_range(61)
    assert np.all(np.diff(f_arr) >= -1e-5)
    assert np.all(np.diff(ap_arr) >= -1e-5)


def test_openexr_float32_exact_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    depth = rng.uniform(0.25, 85.0, size=(72, 128)).astype(np.float32)
    exr_path = tmp_path / "frame_0001.exr"

    write_zdepth_exr(
        exr_path,
        depth,
        focal_length_px=1387.25,
        backend="vda-metric-small",
        frame_index=0,
    )
    read_back, header = read_zdepth_exr(exr_path)
    assert read_back.dtype == np.float32
    assert read_back.shape == depth.shape
    assert np.array_equal(read_back, depth)
    assert header["focuspull.focalLengthPx"] == pytest.approx(1387.25)
    assert header["focuspull.backend"] == "vda-metric-small"


def test_matte16_resolve_and_blender_exporters(tmp_path):
    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"video-bytes" * 32)
    cdir = tmp_path / "cache"
    cache = DepthCache.create(
        cdir,
        backend="vda-metric-small",
        source_path=dummy_vid,
        working_video_path=dummy_vid,
        width=64,
        height=48,
        fps=24.0,
        num_frames=3,
        focallength_px=800.0,
    )
    for i in range(3):
        cache.write_frame(i, np.full((48, 64), 1.5 + i * 2.0, dtype=np.float32))
    cache.finalize()

    matte_dir = tmp_path / "mattes"
    mattes = export_depth_matte_png16(cache, matte_dir)
    assert len(mattes) == 3
    img16 = cv2.imread(str(mattes[0]), cv2.IMREAD_UNCHANGED)
    assert img16 is not None and img16.dtype == np.uint16
    sidecar = json.loads((matte_dir / "matte_range.json").read_text(encoding="utf-8"))
    assert sidecar["num_frames"] == 3

    track = parse_cli_keyframes("0:1.5:1.4,2:5.5:2.0")
    exr_dummy = tmp_path / "zdepth" / "frame_0001.exr"
    exr_dummy.parent.mkdir(parents=True, exist_ok=True)
    write_zdepth_exr(exr_dummy, cache.get_frame(0), focal_length_px=800.0, backend="vda-metric-small")

    resolve_path = export_resolve_setting(
        tmp_path / "FocusPull_ResolveFree.setting",
        exr_first_frame=exr_dummy,
        track=track,
        focal_length_px=800.0,
        width=64,
    )
    resolve_txt = resolve_path.read_text(encoding="utf-8")
    assert "FocusPull_VariBlur" in resolve_txt
    assert "OpenEXRFormat" in resolve_txt
    assert "1.5000" in resolve_txt and "5.5000" in resolve_txt

    blender_path = export_blender_script(
        tmp_path / "focuspull_blender_comp.py",
        video_path=dummy_vid,
        exr_first_frame=exr_dummy,
        track=track,
        focal_length_px=800.0,
        width=64,
        aperture_shape="8-blade",
    )
    blender_src = blender_path.read_text(encoding="utf-8")
    ast.parse(blender_src)
    assert "CompositorNodeDefocus" in blender_src
    assert "OCTAGON" in blender_src
    cache.close()


def test_vfr_detection_and_cfr_normalization(tmp_path):
    """Build a genuine VFR MP4 via PyAV (mixed frame durations), confirm probe_video flags it, then normalize."""
    vfr_path = tmp_path / "phone_vfr.mp4"
    with av.open(str(vfr_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 160
        stream.height = 120
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        pts_ms = 0
        # Alternate 16ms (~60fps) and 66ms (~15fps) frame spacing to create authentic VFR jitter.
        for i in range(24):
            img = np.full((120, 160, 3), (i * 10) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = pts_ms
            pts_ms += 16 if i % 2 == 0 else 66
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    vfr_info = probe_video(vfr_path)
    assert vfr_info.is_vfr is True, f"Expected VFR flag, got {vfr_info}"

    cfr_path = normalize_to_cfr(vfr_path, tmp_path / "normalized_cfr.mp4", target_fps=24.0)
    cfr_info = probe_video(cfr_path)
    assert cfr_info.is_vfr is False
    assert cfr_info.fps == pytest.approx(24.0, abs=0.1)
    assert cfr_info.frame_count >= 16
