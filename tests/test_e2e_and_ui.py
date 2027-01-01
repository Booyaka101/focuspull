"""End-to-end integration test: real RTX 4090 depth inference, bokeh render, EXR export, and Playwright UI."""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from focuspull.exporter import read_zdepth_exr
from focuspull.server import create_app
from focuspull.video import probe_video


def _generate_multidepth_clip(dst: Path, *, num_frames: int = 36, width: int = 640, height: int = 360, fps: int = 24) -> Path:
    """Create a realistic perspective corridor clip with near foreground subject, midground sign, and distant lights."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(dst), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16"}

        for f in range(num_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            # Sky gradient (top half) and receding asphalt road with perspective lane markings (bottom half).
            horizon = int(height * 0.46)
            for y in range(horizon):
                t = y / max(1, horizon)
                img[y, :] = (int(42 + 65 * t), int(58 + 75 * t), int(92 + 85 * t))
            for y in range(horizon, height):
                t = (y - horizon) / max(1, height - horizon)
                shade = int(48 + 42 * t)
                img[y, :] = (shade, shade - 2, shade - 4)

            # Perspective road edges + center dashes.
            vp = (width // 2, horizon)
            cv2.line(img, vp, (40, height), (210, 200, 180), 2, cv2.LINE_AA)
            cv2.line(img, vp, (width - 40, height), (210, 200, 180), 2, cv2.LINE_AA)

            # Distant skyline buildings + bright bokeh specular streetlights.
            cv2.rectangle(img, (width // 2 - 140, horizon - 70), (width // 2 - 60, horizon), (38, 42, 52), -1)
            cv2.rectangle(img, (width // 2 + 50, horizon - 95), (width // 2 + 150, horizon), (34, 38, 48), -1)
            for lx, ly in ((width // 2 - 110, horizon - 48), (width // 2 + 85, horizon - 62), (width // 2 + 122, horizon - 35)):
                cv2.circle(img, (lx, ly), 5, (255, 240, 200), -1, cv2.LINE_AA)

            # Midground street sign on right.
            cv2.rectangle(img, (int(width * 0.68), horizon - 30), (int(width * 0.84), horizon + 25), (34, 110, 74), -1)
            cv2.rectangle(img, (int(width * 0.68), horizon - 30), (int(width * 0.84), horizon + 25), (235, 235, 230), 2)
            cv2.putText(img, "EXIT 12", (int(width * 0.695), horizon + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 240), 2, cv2.LINE_AA)
            cv2.rectangle(img, (int(width * 0.75), horizon + 25), (int(width * 0.77), int(height * 0.78)), (90, 90, 95), -1)

            # Close foreground subject (left side, slight natural sway across frames).
            sway = int(round(6 * np.sin(2.0 * np.pi * f / num_frames)))
            cx = int(width * 0.28) + sway
            cv2.ellipse(img, (cx, int(height * 0.78)), (68, 95), 0, 0, 360, (185, 76, 48), -1)
            cv2.circle(img, (cx, int(height * 0.44)), 44, (224, 186, 158), -1)
            cv2.ellipse(img, (cx, int(height * 0.36)), (46, 22), 0, 180, 360, (48, 36, 30), -1)
            cv2.circle(img, (cx - 14, int(height * 0.44)), 4, (30, 28, 28), -1)
            cv2.circle(img, (cx + 14, int(height * 0.44)), 4, (30, 28, 28), -1)

            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return dst


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cli_error_handling_clean_messages(tmp_path):
    """Missing file and gated non-commercial backend must fail cleanly without a Python traceback."""
    missing = subprocess.run(
        [sys.executable, "-m", "focuspull.cli", "depth", str(tmp_path / "missing.mp4")],
        capture_output=True,
        text=True,
    )
    assert missing.returncode != 0
    assert "Traceback" not in missing.stderr
    assert "not found" in missing.stderr.lower()

    dummy = tmp_path / "dummy.mp4"
    dummy.write_bytes(b"00")
    gated = subprocess.run(
        [sys.executable, "-m", "focuspull.cli", "depth", str(dummy), "--backend", "depthpro2-l"],
        capture_output=True,
        text=True,
    )
    assert gated.returncode != 0
    assert "Traceback" not in gated.stderr
    assert "--accept-apple-amlr" in gated.stderr


def test_real_end_to_end_depth_render_exr_and_playwright_ui(tmp_path):
    clip = _generate_multidepth_clip(tmp_path / "street_walk.mp4", num_frames=36)
    cache_dir = tmp_path / "cache"
    out_mp4 = tmp_path / "street_walk_focuspull.mp4"
    exr_dir = tmp_path / "street_walk_zdepth"
    matte_dir = tmp_path / "street_walk_matte16"
    resolve_file = tmp_path / "FocusPull_ResolveFree.setting"
    blender_file = tmp_path / "focuspull_blender_comp.py"

    # 1. Real CLI depth pass using Apache-2.0 Metric-Video-Depth-Anything-Small on CUDA.
    depth_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "focuspull.cli",
            "depth",
            str(clip),
            "--backend",
            "vda-metric-small",
            "--cache-dir",
            str(cache_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert depth_proc.returncode == 0, f"depth failed:\nSTDOUT:\n{depth_proc.stdout}\nSTDERR:\n{depth_proc.stderr}"
    assert (cache_dir / "meta.json").exists()
    assert (cache_dir / "depths.dat").exists()

    # 2. Real CLI rack-focus bokeh render + OpenEXR + 16-bit matte + Resolve + Blender exports.
    render_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "focuspull.cli",
            "render",
            str(clip),
            "--cache-dir",
            str(cache_dir),
            "--keyframes",
            "0:1.45:1.4,30:11.80:1.4",
            "--aperture",
            "circular",
            "--output",
            str(out_mp4),
            "--exr-dir",
            str(exr_dir),
            "--matte-dir",
            str(matte_dir),
            "--resolve-setting",
            str(resolve_file),
            "--blender-script",
            str(blender_file),
        ],
        capture_output=True,
        text=True,
    )
    assert render_proc.returncode == 0, f"render failed:\nSTDOUT:\n{render_proc.stdout}\nSTDERR:\n{render_proc.stderr}"
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    rendered_info = probe_video(out_mp4)
    assert rendered_info.frame_count == 36
    assert rendered_info.width == 640 and rendered_info.height == 360

    exr_files = sorted(exr_dir.glob("frame_*.exr"))
    assert len(exr_files) == 36
    z0, hdr0 = read_zdepth_exr(exr_files[0])
    assert z0.dtype == np.float32
    assert np.all(np.isfinite(z0))
    assert float(z0.max()) > float(z0.min())
    assert hdr0["focuspull.backend"] == "vda-metric-small"
    assert float(hdr0["focuspull.focalLengthPx"]) > 100.0

    assert len(list(matte_dir.glob("matte_*.png"))) == 36
    assert resolve_file.exists() and "FocusPull_VariBlur" in resolve_file.read_text(encoding="utf-8")
    assert blender_file.exists() and "CompositorNodeDefocus" in blender_file.read_text(encoding="utf-8")

    # 3. Live localhost Studio UI verification via Playwright.
    port = _free_port()
    app = create_app(initial_video=clip, initial_cache_dir=cache_dir, upload_dir=tmp_path / "uploads")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        # Wait for server ready.
        deadline = time.time() + 15.0
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started

        console_errors: list[str] = []
        external_reqs: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda e: console_errors.append(str(e)))
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on(
                "request",
                lambda r: external_reqs.append(r.url)
                if not r.url.startswith(f"http://127.0.0.1:{port}") and not r.url.startswith("data:")
                else None,
            )

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            canvas = page.get_by_test_id("preview-canvas")
            canvas.wait_for(state="visible", timeout=10_000)

            # Click foreground subject on frame 0 -> confirm reticle + meter badge appear.
            box = canvas.bounding_box()
            assert box is not None
            page.mouse.click(box["x"] + box["width"] * 0.28, box["y"] + box["height"] * 0.55)
            badge = page.get_by_test_id("reticle-meter-badge")
            badge.wait_for(state="visible", timeout=5_000)
            meter_text = badge.inner_text()
            assert meter_text.endswith(" m"), f"Unexpected meter readout: {meter_text}"

            # Scrub timeline to ~70% and click background sign -> confirm 2nd keyframe created.
            scrubber = page.get_by_test_id("timeline-scrubber")
            sbox = scrubber.bounding_box()
            assert sbox is not None
            page.mouse.click(sbox["x"] + sbox["width"] * 0.72, sbox["y"] + sbox["height"] * 0.5)
            time.sleep(0.3)
            page.mouse.click(box["x"] + box["width"] * 0.76, box["y"] + box["height"] * 0.48)
            page.wait_for_function(
                "document.querySelector('[data-testid=\"keyframe-count\"]')?.textContent?.includes('2 keys')",
                timeout=5_000,
            )

            # Verify v1.1 timeline zoom, keyframe handle drag, Log/ACES color space, edge refine, and Auto-Track!
            page.get_by_test_id("timeline-zoom-in").click()
            assert "2x" in page.get_by_test_id("timeline-zoom-label").inner_text()
            page.get_by_test_id("timeline-zoom-label").click()
            assert "1x" in page.get_by_test_id("timeline-zoom-label").inner_text()

            # Drag the frame-0 keyframe handle vertically/horizontally to verify drag interaction.
            h0 = page.get_by_test_id("kf-handle-0")
            hbox = h0.bounding_box()
            assert hbox is not None
            page.mouse.move(hbox["x"] + hbox["width"] / 2, hbox["y"] + hbox["height"] / 2)
            page.mouse.down()
            page.mouse.move(hbox["x"] + 60, sbox["y"] + sbox["height"] * 0.35, steps=5)
            page.mouse.up()
            time.sleep(0.25)

            # Switch transfer curve to Sony S-Log3, sensor preset to Super35, and enable RGB-guided edge refinement.
            page.get_by_test_id("color-space-select").select_option("slog3")
            page.get_by_test_id("sensor-width-select").select_option("24.89")
            page.get_by_test_id("edge-refine-toggle").check(force=True)
            time.sleep(0.2)

            # Verify upsertKeyframe preserves existing easing (hold) and slider divergence shows indicator.
            kf_row = page.locator(".kf-row").first
            kf_row.click()
            ease_btn = kf_row.locator(".kf-ease")
            while ease_btn.inner_text().strip().lower() != "hold":
                ease_btn.click()
                time.sleep(0.1)
            page.locator("#focus-range").fill("6.5")
            page.locator("#focus-range").dispatch_event("input")
            dirty_pill = page.get_by_test_id("slider-dirty-indicator")
            dirty_pill.wait_for(state="visible", timeout=5_000)
            dirty_pill.click()
            time.sleep(0.2)
            assert ease_btn.inner_text().strip().lower() == "hold"

            # Record clicked reticle on first keyframe (moved off frame 0 by drag above), then scrub away and verify Auto-Track sends reticle.frame.
            first_kf_row = page.locator(".kf-row").first
            first_kf_row.click()
            expected_reticle_frame = int(first_kf_row.locator(".kf-frame").inner_text().strip().lstrip("F"))
            time.sleep(0.15)
            page.mouse.click(box["x"] + box["width"] * 0.28, box["y"] + box["height"] * 0.55)
            time.sleep(0.2)
            page.mouse.click(sbox["x"] + sbox["width"] * 0.55, sbox["y"] + sbox["height"] * 0.5)
            time.sleep(0.2)
            track_payloads: list[dict] = []

            def _capture_track(req):
                if req.method == "POST" and req.url.endswith("/api/track"):
                    track_payloads.append(req.post_data_json)

            page.on("request", _capture_track)
            page.get_by_test_id("auto-track-btn").click()
            page.get_by_test_id("track-notice").wait_for(state="visible", timeout=10_000)
            assert "Auto-tracked 36 frames" in page.get_by_test_id("track-notice").inner_text()
            assert track_payloads and track_payloads[0]["frame"] == expected_reticle_frame, (
                f"Expected reticle.frame={expected_reticle_frame}, got {track_payloads}"
            )

            # Verify non-commercial consent modal gates depthpro2-l in UI without console errors.
            if not page.get_by_test_id("backend-select").is_visible():
                page.get_by_test_id("engine-drawer-summary").click()
            page.get_by_test_id("backend-select").select_option("depthpro2-l")
            page.get_by_test_id("run-depth-btn").click()
            page.get_by_test_id("accept-consent-btn").wait_for(state="visible", timeout=5_000)
            page.keyboard.press("Escape")

            # Also verify server-side HTTP 403 consent enforcement directly.
            resp = page.request.post(
                f"http://127.0.0.1:{port}/api/depth/run",
                data={"backend": "depthpro2-l", "accept_apple_amlr": False},
            )
            assert resp.status == 403
            assert resp.json()["detail"]["code"] == "consent_required"

            assert not external_reqs, f"Unexpected external requests (must be 100% offline): {external_reqs}"
            assert not console_errors, f"Studio UI console errors: {console_errors}"
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        app.state.studio.close_cache()
