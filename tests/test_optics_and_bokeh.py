"""Unit tests for thin-lens CoC optics, aperture kernels, GPU bokeh renderer, and overlays."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from focuspull.bokeh import (
    VALID_APERTURE_SHAPES,
    BokehParams,
    BokehRenderer,
    compute_thin_lens_coc_px,
    make_aperture_kernel,
    render_depth_colormap,
    render_focus_peaking,
    render_split_wipe,
)


def test_thin_lens_coc_zero_at_focus_and_monotonic():
    focus_m = 3.0
    depths = np.array([0.6, 1.0, 1.8, 3.0, 5.0, 10.0, 40.0, 200.0], dtype=np.float32)
    coc = compute_thin_lens_coc_px(
        depths,
        focus_m=focus_m,
        fstop=1.4,
        focal_length_px=1200.0,
        image_width=1920,
        max_coc_px=200.0,
        signed=False,
    )
    assert coc[3] == pytest.approx(0.0, abs=1e-6)
    # Near side (closer than focus): CoC strictly decreases as depth approaches focus_m.
    assert coc[0] > coc[1] > coc[2] > coc[3]
    # Far side (farther than focus): CoC strictly increases as depth moves past focus_m.
    assert coc[3] < coc[4] < coc[5] < coc[6] < coc[7]

    # Wider aperture (smaller f-stop) produces strictly larger CoC away from focus.
    coc_f8 = compute_thin_lens_coc_px(
        depths,
        focus_m=focus_m,
        fstop=8.0,
        focal_length_px=1200.0,
        image_width=1920,
        max_coc_px=200.0,
        signed=False,
    )
    assert coc[5] > coc_f8[5] * 5.0


def test_thin_lens_coc_handles_sky_nan_and_inf():
    raw = np.array([[np.nan, np.inf, -np.inf, 0.0, -5.0, 5000.0, 2.5]], dtype=np.float32)
    coc = compute_thin_lens_coc_px(
        raw,
        focus_m=2.5,
        fstop=2.0,
        focal_length_px=1000.0,
        image_width=1280,
        signed=True,
    )
    assert np.all(np.isfinite(coc))
    assert coc[0, 6] == pytest.approx(0.0, abs=1e-6)
    # Sky/inf pixels clamp to far bound (+signed CoC), zero/negative clamp to near bound (-signed CoC).
    assert coc[0, 0] > 0.0
    assert coc[0, 1] > 0.0
    assert coc[0, 3] < 0.0


def test_aperture_kernels_normalized_and_anamorphic_oval():
    for shape in VALID_APERTURE_SHAPES:
        k = make_aperture_kernel(9.0, shape)
        assert k.ndim == 2
        assert float(k.sum().item()) == pytest.approx(1.0, abs=1e-5)
        assert torch.all(k >= 0.0)

    k_anam = make_aperture_kernel(12.0, "anamorphic").numpy()
    ys, xs = np.nonzero(k_anam > 1e-4)
    height_span = int(ys.max() - ys.min())
    width_span = int(xs.max() - xs.min())
    assert height_span > width_span * 1.4


def test_bokeh_renderer_preserves_focus_plane_and_blurs_background():
    h, w = 128, 128
    # Sharp checkerboard on left (foreground at 1.5m) and right (background at 18m).
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 4) + (yy // 4)) % 2 * 220 + 20).astype(np.uint8)
    rgb = np.stack([checker, checker, checker], axis=-1)
    # Add a bright specular dot in background.
    rgb[60:64, 96:100] = 255

    depth = np.full((h, w), 18.0, dtype=np.float32)
    depth[:, : w // 2] = 1.5

    renderer = BokehRenderer()
    out = renderer.render_frame(
        rgb,
        depth,
        BokehParams(
            focus_m=1.5,
            fstop=1.4,
            focal_length_px=900.0,
            aperture_shape="8-blade",
            max_blur_px=24.0,
            highlight_gain=1.8,
        ),
    )
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8

    # Foreground checkerboard contrast should stay much higher than blurred background contrast.
    fg_std = float(np.std(out[20:108, 16:48].astype(np.float32)))
    bg_std = float(np.std(out[20:50, 76:112].astype(np.float32)))
    assert fg_std > bg_std * 2.0


def test_studio_overlays_shapes():
    rgb = np.full((64, 96, 3), 120, dtype=np.uint8)
    rgb[20:44, 20:44] = 240
    depth = np.linspace(1.0, 20.0, 96, dtype=np.float32)[None, :].repeat(64, axis=0)

    cm = render_depth_colormap(depth)
    pk = render_focus_peaking(rgb, depth, focus_m=3.0, fstop=2.0, focal_length_px=500.0)
    sp = render_split_wipe(rgb, cm, split=0.5)

    for img in (cm, pk, sp):
        assert img.shape == (64, 96, 3)
        assert img.dtype == np.uint8
