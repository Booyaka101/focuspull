"""Tests for FocusPull v1.1 features: Log/ACES curves, RGB-guided depth refinement, and optical-flow auto-tracker."""

from __future__ import annotations

from pathlib import Path
import time

import av
import cv2
from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError
import pytest
import torch
from typer.testing import CliRunner

from focuspull.bokeh import BokehParams, BokehRenderer, SENSOR_PRESETS, resolve_sensor_width_mm
from focuspull.cache import DepthCache
from focuspull.cli import app as cli_app
from focuspull.color import VALID_COLOR_SPACES, default_highlight_threshold, from_linear, to_linear
from focuspull.exporter import RenderResult
from focuspull.refine import refine_depth_map
from focuspull.server import ExportRequest, create_app
from focuspull.tracker import track_subject_focus


@pytest.mark.parametrize("color_space", VALID_COLOR_SPACES)
def test_log_and_aces_transfer_curves_invertible(color_space):
    """Every supported transfer curve must round-trip cleanly across its valid domain."""
    # Avoid deep black clip floors in log spaces (S-Log3 black sits at ~95/1023, V-Log at ~0.125).
    lo = 0.16 if color_space in ("slog3", "vlog", "apple_log", "acescct") else 0.0
    hi = 0.92 if color_space in ("slog3", "vlog", "apple_log", "acescct") else 1.0
    encoded = torch.linspace(lo, hi, 256, dtype=torch.float32)
    linear = to_linear(encoded, color_space)
    assert torch.all(torch.isfinite(linear))
    # Linear values must strictly increase with encoded code value.
    assert torch.all(linear[1:] > linear[:-1])
    re_encoded = from_linear(linear, color_space)
    max_err = float((re_encoded - encoded).abs().max().item())
    assert max_err < 1e-4, f"{color_space} round-trip error too high: {max_err}"


def test_bokeh_renderer_supports_log_color_spaces_and_edge_refine():
    h, w = 96, 128
    # Simulate flat S-Log3 footage (mid-gray ~0.41, bright highlight ~0.78).
    rgb = np.full((h, w, 3), 105, dtype=np.uint8)
    rgb[20:76, 16:56] = 140
    rgb[44:50, 92:98] = 215  # specular point light in background
    # Soft/blurred depth boundary around the sharp RGB box at x=56.
    depth = np.full((h, w), 14.0, dtype=np.float32)
    depth[20:76, 16:56] = 1.8
    soft_depth = cv2.GaussianBlur(depth, (15, 15), 4.0)

    renderer = BokehRenderer()
    out = renderer.render_frame(
        rgb,
        soft_depth,
        BokehParams(
            focus_m=1.8,
            fstop=1.4,
            focal_length_px=900.0,
            color_space="slog3",
            edge_refine=True,
            edge_refine_radius=6,
        ),
    )
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8
    assert int(out.max()) > 105


def test_rgb_guided_depth_refinement_sharpens_blurred_silhouette():
    """RGB-guided filtering must snap a blurry depth boundary back onto a crisp RGB foreground silhouette."""
    h, w = 128, 128
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    # Crisp foreground rectangle in RGB (simulating sharp subject edge against dark background).
    rgb[24:104, 24:64] = (220, 195, 170)

    true_depth = np.full((h, w), 15.0, dtype=np.float32)
    true_depth[24:104, 24:64] = 1.5
    # Blur the depth map heavily across the silhouette boundary (simulating coarse monocular depth).
    blurry_depth = cv2.GaussianBlur(true_depth, (21, 21), 5.0)

    refined = refine_depth_map(rgb, blurry_depth, radius=8, eps=1e-4)
    assert refined.shape == true_depth.shape
    assert np.all(np.isfinite(refined))

    # Measure MAE right along the silhouette band (columns 56..72, rows 32..96).
    band_blur_err = float(np.mean(np.abs(blurry_depth[32:96, 56:72] - true_depth[32:96, 56:72])))
    band_ref_err = float(np.mean(np.abs(refined[32:96, 56:72] - true_depth[32:96, 56:72])))
    assert band_ref_err < band_blur_err * 0.65, (
        f"Expected guided refinement to cut silhouette error significantly: "
        f"blurry={band_blur_err:.3f}m vs refined={band_ref_err:.3f}m"
    )


def test_bidirectional_point_tracker_follows_moving_subject(tmp_path: Path):
    """Create a clip with a textured subject moving across screen while moving deeper in Z; verify tracker follows it."""
    w, h, n_frames = 320, 180, 24
    vid_path = tmp_path / "moving_subject.mp4"
    cache_dir = tmp_path / "cache"

    # Build a crisp textured card moving from x=80 -> x=220 and depth 1.5m -> 4.5m.
    rng = np.random.default_rng(123)
    patch_tex = rng.integers(50, 240, size=(48, 48, 3), dtype=np.uint8)
    cv2.rectangle(patch_tex, (2, 2), (45, 45), (240, 100, 60), 3)
    cv2.line(patch_tex, (0, 0), (47, 47), (255, 255, 255), 2)
    cv2.line(patch_tex, (47, 0), (0, 47), (20, 20, 20), 2)

    with av.open(str(vid_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "14"}
        for i in range(n_frames):
            img = np.full((h, w, 3), 25, dtype=np.uint8)
            cx = int(round(80 + (140 * i) / (n_frames - 1)))
            cy = 90
            img[cy - 24 : cy + 24, cx - 24 : cx + 24] = patch_tex
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    cache = DepthCache.create(
        cache_dir,
        backend="vda-metric-small",
        source_path=vid_path,
        working_video_path=vid_path,
        width=w,
        height=h,
        fps=24.0,
        num_frames=n_frames,
        focallength_px=500.0,
    )
    true_depths = np.linspace(1.5, 4.5, n_frames, dtype=np.float32)
    for i in range(n_frames):
        d = np.full((h, w), 18.0, dtype=np.float32)
        cx = int(round(80 + (140 * i) / (n_frames - 1)))
        cy = 90
        d[cy - 24 : cy + 24, cx - 24 : cx + 24] = true_depths[i]
        cache.write_frame(i, d)
    cache.finalize()

    # Seed in the middle (frame 10) to exercise BOTH forward and backward optical flow!
    seed_f = 10
    seed_x = 80 + (140 * seed_f) / (n_frames - 1)
    res = track_subject_focus(cache, seed_frame=seed_f, seed_x=seed_x, seed_y=90.0, fstop=1.8, tolerance_m=0.1)
    cache.close()

    assert len(res.points) == n_frames
    assert res.lost_frames == 0
    assert abs(res.points[0].x - 80.0) < 8.0
    assert abs(res.points[-1].x - 220.0) < 8.0
    assert res.points[0].depth_m == pytest.approx(1.5, abs=0.25)
    assert res.points[-1].depth_m == pytest.approx(4.5, abs=0.25)
    assert len(res.keyframes) >= 2


def test_default_highlight_threshold_and_sensor_presets():
    assert default_highlight_threshold("srgb") == pytest.approx(0.85)
    assert default_highlight_threshold("rec709") == pytest.approx(0.85)
    for cs in ("slog3", "vlog", "apple_log", "acescct"):
        assert default_highlight_threshold(cs) == pytest.approx(0.95)

    for name, width_mm in SENSOR_PRESETS.items():
        assert resolve_sensor_width_mm(name) == pytest.approx(width_mm)
    assert resolve_sensor_width_mm("24.89") == pytest.approx(24.89)
    assert resolve_sensor_width_mm(17.3) == pytest.approx(17.3)
    assert resolve_sensor_width_mm(None) == pytest.approx(36.0)
    with pytest.raises(ValueError):
        resolve_sensor_width_mm("medium_nope")
    with pytest.raises(ValueError):
        resolve_sensor_width_mm(0.0)


def test_server_highlight_threshold_and_sensor_width_wiring(tmp_path: Path, monkeypatch):
    req_default = ExportRequest(color_space="slog3")
    assert req_default.highlight_threshold is None
    assert req_default.sensor_width_mm == pytest.approx(36.0)
    assert ExportRequest(highlight_threshold=2.5, sensor_width_mm=24.89).highlight_threshold == pytest.approx(2.5)
    with pytest.raises(ValidationError):
        ExportRequest(highlight_threshold=4.5)

    vid_path = tmp_path / "mini.mp4"
    cache_dir = tmp_path / "cache"
    with av.open(str(vid_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        for i in range(4):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 100 + i * 10, dtype=np.uint8), format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    with DepthCache.create(
        cache_dir,
        backend="vda-metric-small",
        source_path=vid_path,
        working_video_path=vid_path,
        width=64,
        height=48,
        fps=24.0,
        num_frames=4,
        focallength_px=500.0,
        input_size=518,
        precision="bf16",
    ) as cache:
        for i in range(4):
            cache.write_frame(i, np.full((48, 64), 2.5, dtype=np.float32))
        cache.finalize()

    captured: dict = {}

    def _fake_render_frame(self, rgb, depth, params):
        captured["preview_params"] = params
        return rgb

    def _fake_peaking(rgb, depth, **kwargs):
        captured["peaking_kwargs"] = kwargs
        return rgb

    def _fake_render_video(cache, track, out_path, **kwargs):
        captured["export_video_kwargs"] = kwargs
        return RenderResult(str(out_path), "libx264", 4, 64, 48, 24.0)

    def _fake_resolve(out_path, **kwargs):
        captured["resolve_kwargs"] = kwargs
        return Path(out_path)

    def _fake_blender(out_path, **kwargs):
        captured["blender_kwargs"] = kwargs
        return Path(out_path)

    monkeypatch.setattr(BokehRenderer, "render_frame", _fake_render_frame)
    monkeypatch.setattr("focuspull.server.render_focus_peaking", _fake_peaking)
    monkeypatch.setattr("focuspull.server.render_bokeh_video", _fake_render_video)
    monkeypatch.setattr("focuspull.server.export_resolve_setting", _fake_resolve)
    monkeypatch.setattr("focuspull.server.export_blender_script", _fake_blender)

    app = create_app(initial_video=vid_path, initial_cache_dir=cache_dir, upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        r1 = client.get("/api/frame/0/preview?color_space=slog3&sensor_width_mm=24.89")
        assert r1.status_code == 200
        assert captured["preview_params"].highlight_threshold == pytest.approx(0.95)
        assert captured["preview_params"].sensor_width_mm == pytest.approx(24.89)

        r2 = client.get("/api/frame/0/preview?color_space=acescct&highlight_threshold=2.75")
        assert r2.status_code == 200
        assert captured["preview_params"].highlight_threshold == pytest.approx(2.75)

        r3 = client.get("/api/frame/0/preview?overlay=peaking&sensor_width_mm=17.3")
        assert r3.status_code == 200
        assert captured["peaking_kwargs"]["sensor_width_mm"] == pytest.approx(17.3)

        exp = client.post(
            "/api/export",
            json={
                "output_dir": str(tmp_path / "out"),
                "render_video": True,
                "export_exr": True,
                "export_resolve": True,
                "export_blender": True,
                "color_space": "slog3",
                "sensor_width_mm": 24.89,
            },
        )
        assert exp.status_code == 200
        job_id = exp.json()["job"]["id"]
        for _ in range(50):
            status = client.get(f"/api/jobs/{job_id}").json()
            if status["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert status["status"] == "done", status
        assert captured["export_video_kwargs"]["highlight_threshold"] == pytest.approx(0.95)
        assert captured["export_video_kwargs"]["sensor_width_mm"] == pytest.approx(24.89)
        assert captured["resolve_kwargs"]["sensor_width_mm"] == pytest.approx(24.89)
        assert captured["blender_kwargs"]["sensor_width_mm"] == pytest.approx(24.89)


def test_cli_render_invalid_sensor_and_threshold_fail_cleanly(tmp_path: Path):
    dummy = tmp_path / "dummy.mp4"
    dummy.write_bytes(b"00")
    runner = CliRunner()
    res_sensor = runner.invoke(cli_app, ["render", str(dummy), "--sensor-width", "invalid"])
    assert res_sensor.exit_code != 0
    assert "Invalid sensor width" in res_sensor.output

    res_thresh = runner.invoke(cli_app, ["render", str(dummy), "--highlight-threshold", "9.0"])
    assert res_thresh.exit_code != 0
    assert "Invalid --highlight-threshold" in res_thresh.output
