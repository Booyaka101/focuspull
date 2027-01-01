"""Video probing, VFR detection, CFR normalization, and streaming frame decode."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import av
import numpy as np


class VideoError(RuntimeError):
    """Raised when a video file cannot be probed, decoded, or normalized."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    is_vfr: bool
    r_frame_rate: str
    avg_frame_rate: str
    codec: str
    pix_fmt: str
    has_audio: bool
    pts_jitter_ratio: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_fraction(value: str | None) -> float:
    if not value or value in ("0/0", "N/A"):
        return 0.0
    if "/" in value:
        num, den = value.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f != 0 else 0.0
    return float(value)


def require_tool(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise VideoError(f"Required tool '{name}' was not found on PATH. Install FFmpeg and retry.")
    return resolved


def _measure_pts_jitter(path: Path, max_packets: int = 90) -> float:
    """Measure relative standard deviation of frame PTS deltas on the opening packets."""
    try:
        with av.open(str(path)) as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                return 0.0
            stream = vstreams[0]
            time_base = float(stream.time_base) if stream.time_base else 0.0
            pts_list: list[float] = []
            for packet in container.demux(stream):
                if packet.pts is None:
                    continue
                pts_list.append(float(packet.pts) * time_base if time_base else float(packet.pts))
                if len(pts_list) >= max_packets:
                    break
            if len(pts_list) < 6:
                return 0.0
            pts_sorted = sorted(pts_list)
            deltas = np.diff(np.asarray(pts_sorted, dtype=np.float64))
            deltas = deltas[deltas > 1e-6]
            if deltas.size < 4:
                return 0.0
            median = float(np.median(deltas))
            if median <= 0:
                return 0.0
            max_dev = float(np.percentile(np.abs(deltas - median) / median, 95))
            return round(max_dev, 4)
    except Exception:
        return 0.0


def probe_video(path: str | Path) -> VideoInfo:
    """Inspect a video file with ffprobe and flag variable frame rate (VFR) streams."""
    video_path = Path(path)
    if not video_path.exists():
        raise VideoError(f"Video file not found: {video_path}")
    if not video_path.is_file():
        raise VideoError(f"Expected a video file, got directory: {video_path}")

    ffprobe = require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or "unreadable media container"
        raise VideoError(f"ffprobe failed on '{video_path.name}': {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoError(f"ffprobe returned invalid JSON for '{video_path.name}': {exc}") from exc

    streams = payload.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise VideoError(f"No video stream found in '{video_path.name}'.")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise VideoError(f"Invalid video dimensions ({width}x{height}) in '{video_path.name}'.")

    r_str = str(vstream.get("r_frame_rate") or "0/0")
    avg_str = str(vstream.get("avg_frame_rate") or "0/0")
    r_fps = _parse_fraction(r_str)
    avg_fps = _parse_fraction(avg_str)
    fps = avg_fps if avg_fps > 0 else (r_fps if r_fps > 0 else 24.0)

    fmt = payload.get("format") or {}
    duration_s = float(vstream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        frame_count = int(nb_frames_raw)
    elif duration_s > 0 and fps > 0:
        frame_count = max(1, int(round(duration_s * fps)))
    else:
        frame_count = count_video_frames(video_path)
    if duration_s <= 0 and frame_count > 0 and fps > 0:
        duration_s = frame_count / fps

    rate_divergence = 0.0
    if r_fps > 0 and avg_fps > 0:
        rate_divergence = abs(r_fps - avg_fps) / max(r_fps, avg_fps)
    pts_jitter = _measure_pts_jitter(video_path)
    is_vfr = (rate_divergence > 0.02) or (pts_jitter > 0.05)

    return VideoInfo(
        path=str(video_path.resolve()),
        width=width,
        height=height,
        fps=round(fps, 6),
        frame_count=frame_count,
        duration_s=round(duration_s, 4),
        is_vfr=is_vfr,
        r_frame_rate=r_str,
        avg_frame_rate=avg_str,
        codec=str(vstream.get("codec_name") or "unknown"),
        pix_fmt=str(vstream.get("pix_fmt") or "unknown"),
        has_audio=has_audio,
        pts_jitter_ratio=pts_jitter,
    )


def count_video_frames(path: str | Path) -> int:
    """Fallback exact frame counter when container headers omit nb_frames."""
    count = 0
    with av.open(str(path)) as container:
        for _ in container.decode(video=0):
            count += 1
    return count


def normalize_to_cfr(
    input_path: str | Path,
    output_path: str | Path,
    target_fps: float | None = None,
) -> Path:
    """Transcode a VFR clip to a frame-locked CFR MP4 so EXR exports stay aligned."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(src)
    fps = target_fps if target_fps and target_fps > 0 else round(info.fps, 3)
    if fps <= 0 or not math.isfinite(fps):
        fps = 30.0

    ffmpeg = require_tool("ffmpeg")
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-fps_mode",
        "cfr",
        "-r",
        f"{fps:.6f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
    ]
    if info.has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd.append(str(dst))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise VideoError(f"CFR normalization failed for '{src.name}': {proc.stderr.strip()}")
    return dst


def iter_video_frames(
    path: str | Path,
    *,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]:
    """Stream uint8 RGB frames (H, W, 3) from a video without loading the whole clip."""
    video_path = Path(path)
    if not video_path.exists():
        raise VideoError(f"Video file not found: {video_path}")
    try:
        with av.open(str(video_path)) as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                raise VideoError(f"No video stream in '{video_path.name}'.")
            stream = vstreams[0]
            stream.thread_type = "AUTO"
            emitted = 0
            for frame in container.decode(stream):
                yield frame.to_ndarray(format="rgb24")
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
    except av.AVError as exc:
        raise VideoError(f"Failed decoding '{video_path.name}': {exc}") from exc


def read_frame_at(path: str | Path, frame_idx: int) -> np.ndarray:
    """Decode a single uint8 RGB frame at zero-based index `frame_idx`."""
    if frame_idx < 0:
        raise VideoError(f"Frame index must be >= 0, got {frame_idx}.")
    video_path = Path(path)
    if not video_path.exists():
        raise VideoError(f"Video file not found: {video_path}")

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate) if stream.average_rate else 24.0
        # Seek close to the target timestamp on long clips, then step accurately.
        if frame_idx > 30 and stream.time_base and fps > 0:
            start_pts = int(stream.start_time or 0)
            target_pts = start_pts + int(max(0.0, (frame_idx - 12) / fps) / float(stream.time_base))
            try:
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            except av.AVError:
                pass
            current = None
            last_rgb = None
            for frame in container.decode(stream):
                if frame.pts is not None and stream.time_base:
                    est_idx = int(round(float(frame.pts - start_pts) * float(stream.time_base) * fps))
                else:
                    est_idx = 0 if current is None else current + 1
                current = est_idx
                last_rgb = frame.to_ndarray(format="rgb24")
                if current >= frame_idx:
                    return last_rgb
            if last_rgb is not None:
                return last_rgb

        last_rgb = None
        for idx, frame in enumerate(container.decode(stream)):
            last_rgb = frame.to_ndarray(format="rgb24")
            if idx == frame_idx:
                return last_rgb
        if last_rgb is not None:
            return last_rgb
    raise VideoError(f"Frame {frame_idx} could not be decoded from '{video_path.name}'.")
