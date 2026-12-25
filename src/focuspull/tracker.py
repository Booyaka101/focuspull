"""Bidirectional optical-flow point tracker for automatic subject follow-focus."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.signal import savgol_filter

from .cache import DepthCache
from .keyframes import FocusKeyframe, FocusTrack
from .video import iter_video_frames

TrackProgressCb = Callable[[int, int, str], None]


@dataclass(frozen=True)
class TrackedPoint:
    frame: int
    x: float
    y: float
    depth_m: float
    confidence: float
    occluded: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AutoTrackResult:
    points: list[TrackedPoint]
    keyframes: list[FocusKeyframe]
    lost_frames: int

    def to_dict(self) -> dict:
        return {
            "points": [p.to_dict() for p in self.points],
            "keyframes": [k.to_dict() for k in self.keyframes],
            "lost_frames": self.lost_frames,
        }


def _seed_patch_points(x: float, y: float, width: int, height: int, spread: int = 8) -> np.ndarray:
    """Build a 9-point local rigid stencil around the clicked pixel for robust flow median."""
    offsets = [
        (0, 0),
        (-spread, 0),
        (spread, 0),
        (0, -spread),
        (0, spread),
        (-spread, -spread),
        (spread, -spread),
        (-spread, spread),
        (spread, spread),
    ]
    pts = [
        [float(np.clip(x + dx, 1, width - 2)), float(np.clip(y + dy, 1, height - 2))]
        for dx, dy in offsets
    ]
    return np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)


def _step_lk_fb(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    pts: np.ndarray,
    *,
    fb_thresh_px: float = 2.5,
) -> tuple[np.ndarray, float, bool]:
    """One pyramidal Lucas-Kanade step with forward-backward consistency check."""
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    fwd, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, pts, None, **lk_params)
    if fwd is None or st_f is None:
        return pts, 0.0, True
    bwd, st_b, _ = cv2.calcOpticalFlowPyrLK(next_gray, prev_gray, fwd, None, **lk_params)
    if bwd is None or st_b is None:
        return pts, 0.0, True

    fb_err = np.linalg.norm((pts - bwd).reshape(-1, 2), axis=1)
    good = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_err <= fb_thresh_px)
    n_good = int(np.count_nonzero(good))
    if n_good < 2:
        return pts, 0.0, True

    # Translate the whole stencil rigidly by the median good displacement so points never scatter.
    deltas = (fwd[good] - pts[good]).reshape(-1, 2)
    dx, dy = np.median(deltas, axis=0)
    h, w = next_gray.shape[:2]
    moved = pts.copy()
    moved[:, 0, 0] = np.clip(moved[:, 0, 0] + dx, 1.0, float(w - 2))
    moved[:, 0, 1] = np.clip(moved[:, 0, 1] + dy, 1.0, float(h - 2))
    conf = float(n_good / len(pts))
    return moved, conf, False


def _rdp_simplify(frames: np.ndarray, values: np.ndarray, epsilon_m: float) -> list[int]:
    """Ramer-Douglas-Peucker simplification returning indices of significant focus keyframes."""
    n = len(frames)
    if n <= 2:
        return list(range(n))

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        x0, y0 = float(frames[lo]), float(values[lo])
        x1, y1 = float(frames[hi]), float(values[hi])
        span = max(1e-6, x1 - x0)
        xs = frames[lo + 1 : hi].astype(np.float64)
        ys = values[lo + 1 : hi].astype(np.float64)
        interp = y0 + (y1 - y0) * ((xs - x0) / span)
        err = np.abs(ys - interp)
        rel_idx = int(np.argmax(err))
        if float(err[rel_idx]) > epsilon_m:
            split = lo + 1 + rel_idx
            keep[split] = True
            stack.append((lo, split))
            stack.append((split, hi))
    return [int(i) for i in np.nonzero(keep)[0]]


def track_subject_focus(
    cache: DepthCache,
    *,
    seed_frame: int,
    seed_x: float,
    seed_y: float,
    fstop: float = 2.0,
    tolerance_m: float = 0.08,
    max_keyframes: int = 24,
    probe_radius: int = 3,
    progress_cb: TrackProgressCb | None = None,
) -> AutoTrackResult:
    """Track a clicked subject bidirectionally across the clip and emit smooth focus keyframes."""
    total = cache.meta.num_frames
    w, h = cache.meta.width, cache.meta.height
    seed_idx = max(0, min(int(seed_frame), total - 1))
    sx = float(np.clip(seed_x, 0, w - 1))
    sy = float(np.clip(seed_y, 0, h - 1))

    video_src = Path(cache.meta.working_video_path)
    if not video_src.exists():
        video_src = Path(cache.meta.source_path)

    # Downscale grayscale tracking buffer to max 640px wide so 4K clips track in <1s with tiny RAM.
    scale = min(1.0, 640.0 / float(max(1, w)))
    tw = max(32, int(round(w * scale)))
    th = max(32, int(round(h * scale)))

    grays: list[np.ndarray] = []
    for idx, rgb in enumerate(iter_video_frames(video_src, max_frames=total)):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)
        grays.append(gray)
        if progress_cb and (idx % 10 == 0 or idx + 1 == total):
            progress_cb(idx + 1, total * 2, f"Prepared tracking frame {idx + 1}/{total}")

    n_frames = min(total, len(grays))
    if n_frames == 0:
        raise RuntimeError("Cannot track subject: video decoded zero frames.")
    seed_idx = min(seed_idx, n_frames - 1)

    xs = np.zeros(n_frames, dtype=np.float32)
    ys = np.zeros(n_frames, dtype=np.float32)
    confs = np.zeros(n_frames, dtype=np.float32)
    occluded = np.zeros(n_frames, dtype=bool)

    xs[seed_idx] = sx * scale
    ys[seed_idx] = sy * scale
    confs[seed_idx] = 1.0

    # Forward pass from seed_idx -> n_frames - 1
    pts_fwd = _seed_patch_points(xs[seed_idx], ys[seed_idx], tw, th)
    for i in range(seed_idx + 1, n_frames):
        pts_fwd, conf, occ = _step_lk_fb(grays[i - 1], grays[i], pts_fwd)
        xs[i] = float(pts_fwd[0, 0, 0])
        ys[i] = float(pts_fwd[0, 0, 1])
        confs[i] = conf
        occluded[i] = occ
        if progress_cb and (i % 10 == 0 or i + 1 == n_frames):
            progress_cb(n_frames + i, n_frames * 2, f"Tracked frame {i + 1}/{n_frames}")

    # Backward pass from seed_idx -> 0
    pts_bwd = _seed_patch_points(xs[seed_idx], ys[seed_idx], tw, th)
    for i in range(seed_idx - 1, -1, -1):
        pts_bwd, conf, occ = _step_lk_fb(grays[i + 1], grays[i], pts_bwd)
        xs[i] = float(pts_bwd[0, 0, 0])
        ys[i] = float(pts_bwd[0, 0, 1])
        confs[i] = conf
        occluded[i] = occ

    # Sample metric depth along the tracked trajectory (hold last good depth during occlusion).
    raw_depths = np.empty(n_frames, dtype=np.float32)
    last_good = cache.probe_depth(seed_idx, int(round(sx)), int(round(sy)), radius=probe_radius)
    raw_depths[seed_idx] = last_good
    for i in range(seed_idx + 1, n_frames):
        if not occluded[i]:
            fx = int(round(xs[i] / scale))
            fy = int(round(ys[i] / scale))
            last_good = cache.probe_depth(i, fx, fy, radius=probe_radius)
        raw_depths[i] = last_good
    last_good = float(raw_depths[seed_idx])
    for i in range(seed_idx - 1, -1, -1):
        if not occluded[i]:
            fx = int(round(xs[i] / scale))
            fy = int(round(ys[i] / scale))
            last_good = cache.probe_depth(i, fx, fy, radius=probe_radius)
        raw_depths[i] = last_good

    # Temporal smoothing suppresses micro-jitter without lagging deliberate pulls.
    if n_frames >= 7:
        win = min(11, n_frames if n_frames % 2 == 1 else n_frames - 1)
        smooth_depths = savgol_filter(raw_depths.astype(np.float64), window_length=win, polyorder=2)
        smooth_depths = np.clip(smooth_depths, 0.05, 200.0).astype(np.float32)
    else:
        smooth_depths = raw_depths

    points = [
        TrackedPoint(
            frame=i,
            x=round(float(xs[i] / scale), 2),
            y=round(float(ys[i] / scale), 2),
            depth_m=round(float(smooth_depths[i]), 3),
            confidence=round(float(confs[i]), 3),
            occluded=bool(occluded[i]),
        )
        for i in range(n_frames)
    ]

    # Simplify dense trajectory into compact cubic keyframes (adaptive tolerance if capped).
    frame_indices = np.arange(n_frames, dtype=np.int32)
    eps = max(0.01, float(tolerance_m))
    sel = _rdp_simplify(frame_indices, smooth_depths, eps)
    while len(sel) > max(2, int(max_keyframes)) and eps < 5.0:
        eps *= 1.35
        sel = _rdp_simplify(frame_indices, smooth_depths, eps)
    if seed_idx not in sel:
        sel = sorted(set(sel + [seed_idx]))

    kfs = [
        FocusKeyframe(
            frame=i,
            focus_m=round(float(smooth_depths[i]), 3),
            fstop=round(float(fstop), 2),
            easing="cubic",
            pick_x=round(float(points[i].x / max(1, w - 1)), 4),
            pick_y=round(float(points[i].y / max(1, h - 1)), 4),
        )
        for i in sel
    ]
    # Validate via FocusTrack before returning.
    track = FocusTrack(kfs)
    return AutoTrackResult(
        points=points,
        keyframes=track.keyframes,
        lost_frames=int(np.count_nonzero(occluded)),
    )
