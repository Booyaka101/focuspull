"""Exporters for MP4/ProRes video, 32-bit float OpenEXR Z-depth, 16-bit PNG mattes, Resolve & Blender."""

from __future__ import annotations

import json
import pprint
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np
import OpenEXR

from . import __version__
from .backends.base import sanitize_depth_meters
from .bokeh import (
    DEFAULT_SENSOR_WIDTH_MM,
    ApertureShape,
    BokehParams,
    BokehRenderer,
    resolve_sensor_width_mm,
)
from .cache import DepthCache
from .color import ColorSpace, default_highlight_threshold
from .keyframes import FocusKeyframe, FocusTrack
from .refine import refine_depth_map
from .video import iter_video_frames, probe_video, require_tool

VideoFormat = Literal["mp4_h264", "mp4_hevc", "prores_422_hq"]
ProgressFn = Callable[[int, int, str], None]


class ExportError(RuntimeError):
    """Raised when an export step fails."""


def write_zdepth_exr(
    output_path: str | Path,
    depth_m: np.ndarray,
    *,
    focal_length_px: float,
    backend: str,
    frame_index: int = 0,
) -> Path:
    """Write a single-part scanline ZIP-compressed float32 OpenEXR with ``Z`` channel in meters."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    z = np.ascontiguousarray(sanitize_depth_meters(depth_m), dtype=np.float32)
    header = {
        "compression": OpenEXR.ZIP_COMPRESSION,
        "type": OpenEXR.scanlineimage,
        "focuspull.focalLengthPx": float(focal_length_px),
        "focuspull.backend": str(backend),
        "focuspull.frameIndex": int(frame_index),
    }
    with OpenEXR.File(header, {"Z": z}) as exr:
        exr.write(str(dst))
    return dst


def read_zdepth_exr(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read a FocusPull float32 ``Z`` OpenEXR file and return ``(depth_m, header_dict)``."""
    src = Path(path)
    if not src.exists():
        raise ExportError(f"OpenEXR file not found: {src}")
    with OpenEXR.File(str(src)) as exr:
        header = dict(exr.header())
        channels = exr.channels()
        if "Z" not in channels:
            raise ExportError(f"OpenEXR '{src.name}' does not contain a 'Z' depth channel.")
        z = np.asarray(channels["Z"].pixels, dtype=np.float32)
    return z, header


def export_exr_sequence(
    cache: DepthCache,
    output_dir: str | Path,
    *,
    prefix: str = "frame_",
    edge_refine: bool = False,
    edge_refine_radius: int = 8,
    progress_cb: ProgressFn | None = None,
) -> list[Path]:
    """Export the full cached clip as linear 32-bit float OpenEXR Z-depth files (1-indexed)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    total = cache.meta.num_frames

    rgb_iter = None
    if edge_refine:
        video_src = Path(cache.meta.working_video_path)
        if not video_src.exists():
            video_src = Path(cache.meta.source_path)
        if video_src.exists():
            rgb_iter = iter_video_frames(video_src, max_frames=total)

    for idx in range(total):
        depth_m = cache.get_frame(idx)
        if rgb_iter is not None:
            rgb_frame = next(rgb_iter, None)
            if rgb_frame is not None:
                depth_m = refine_depth_map(rgb_frame, depth_m, radius=edge_refine_radius)
        out_file = out_dir / f"{prefix}{idx + 1:04d}.exr"
        write_zdepth_exr(
            out_file,
            depth_m,
            focal_length_px=cache.meta.focallength_px,
            backend=cache.meta.backend,
            frame_index=idx,
        )
        paths.append(out_file)
        if progress_cb:
            progress_cb(idx + 1, total, f"Exported EXR {idx + 1}/{total}")
    return paths


def export_depth_matte_png16(
    cache: DepthCache,
    output_dir: str | Path,
    *,
    near_m: float | None = None,
    far_m: float | None = None,
    invert: bool = True,
    prefix: str = "matte_",
    progress_cb: ProgressFn | None = None,
) -> list[Path]:
    """Export 16-bit grayscale PNG depth mattes plus a ``matte_range.json`` calibration sidecar."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lo = float(near_m) if near_m is not None else max(0.05, cache.meta.depth_min_m)
    hi = float(far_m) if far_m is not None else min(200.0, max(lo + 0.5, cache.meta.depth_max_m))

    paths: list[Path] = []
    total = cache.meta.num_frames
    for idx in range(total):
        z = np.clip(cache.get_frame(idx), lo, hi)
        if invert:
            # Inverse depth gives higher precision to foreground/midground focus transitions.
            inv_lo, inv_hi = 1.0 / hi, 1.0 / lo
            norm = (1.0 / z - inv_lo) / max(1e-6, inv_hi - inv_lo)
        else:
            norm = (z - lo) / max(1e-6, hi - lo)
        u16 = np.clip(norm * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        out_file = out_dir / f"{prefix}{idx + 1:04d}.png"
        if not cv2.imwrite(str(out_file), u16):
            raise ExportError(f"Failed writing 16-bit PNG matte: {out_file}")
        paths.append(out_file)
        if progress_cb:
            progress_cb(idx + 1, total, f"Exported 16-bit matte {idx + 1}/{total}")

    sidecar = {
        "near_m": lo,
        "far_m": hi,
        "encoding": "inverse_depth_uint16" if invert else "linear_depth_uint16",
        "focallength_px": cache.meta.focallength_px,
        "backend": cache.meta.backend,
        "num_frames": total,
    }
    (out_dir / "matte_range.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return paths


def _ffmpeg_supports_encoder(ffmpeg: str, encoder: str) -> bool:
    proc = subprocess.run([ffmpeg, "-v", "error", "-encoders"], capture_output=True, text=True)
    return encoder in proc.stdout


def _build_ffmpeg_video_cmd(
    ffmpeg: str,
    *,
    width: int,
    height: int,
    fps: float,
    output_path: Path,
    video_format: VideoFormat,
    audio_source: str | None,
) -> tuple[list[str], str]:
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
    ]
    if audio_source:
        cmd += ["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?", "-shortest"]

    if video_format == "mp4_h264":
        if _ffmpeg_supports_encoder(ffmpeg, "h264_nvenc"):
            codec_used = "h264_nvenc"
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-pix_fmt", "yuv420p"]
        else:
            codec_used = "libx264"
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]
        if audio_source:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart"]
    elif video_format == "mp4_hevc":
        if _ffmpeg_supports_encoder(ffmpeg, "hevc_nvenc"):
            codec_used = "hevc_nvenc"
            cmd += ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]
        else:
            codec_used = "libx265"
            cmd += ["-c:v", "libx265", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]
        if audio_source:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart"]
    elif video_format == "prores_422_hq":
        codec_used = "prores_ks"
        cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"]
        if audio_source:
            cmd += ["-c:a", "pcm_s16le"]
    else:
        raise ExportError(f"Unsupported video format: {video_format}")

    cmd.append(str(output_path))
    return cmd, codec_used


@dataclass(frozen=True)
class RenderResult:
    output_path: str
    codec: str
    frames_rendered: int
    width: int
    height: int
    fps: float


def _nvenc_to_sw_cmd(cmd: list[str], nvenc_codec: str) -> tuple[list[str], str]:
    """Rewrite NVENC encoder flag-value pairs to software x264/x265 without altering path tokens."""
    fallback_codec = "libx264" if nvenc_codec == "h264_nvenc" else "libx265"
    out = list(cmd)
    limit = max(0, len(out) - 1)
    i = 0
    while i < limit:
        flag = out[i]
        if flag == "-i" and i + 1 < limit:
            i += 2
        elif flag == "-c:v" and i + 1 < limit and out[i + 1] == nvenc_codec:
            out[i + 1] = fallback_codec
            i += 2
        elif flag == "-preset" and i + 1 < limit:
            out[i + 1] = "medium"
            i += 2
        elif flag == "-cq" and i + 1 < limit:
            out[i] = "-crf"
            i += 2
        else:
            i += 1
    return out, fallback_codec


def _format_resolve_keyframes(keyframes: list[FocusKeyframe], attr: str, precision: int) -> str:
    """Serialize FocusTrack keyframes as Fusion BezierSpline entries with step-hold flags."""
    lines: list[str] = []
    prev_easing: str | None = None
    for kf in keyframes:
        flags: list[str] = []
        if kf.easing == "linear":
            flags.append("Linear = true")
        elif kf.easing == "hold":
            flags.append("StepOut = true")
        else:
            flags.append("Linear = false")
        if prev_easing == "hold":
            flags.append("StepIn = true")
        value = getattr(kf, attr)
        flag_str = "{ " + ", ".join(flags) + " }"
        lines.append(f"\t\t\t\t[{kf.frame}] = {{ {value:.{precision}f}, Flags = {flag_str} }},")
        prev_easing = kf.easing
    return "\n".join(lines)


def render_bokeh_video(
    cache: DepthCache,
    track: FocusTrack,
    output_path: str | Path,
    *,
    video_format: VideoFormat = "mp4_h264",
    aperture_shape: ApertureShape = "circular",
    sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
    max_blur_px: float = 36.0,
    highlight_gain: float = 1.6,
    highlight_threshold: float | None = None,
    num_layers: int = 9,
    color_space: ColorSpace = "srgb",
    edge_refine: bool = False,
    edge_refine_radius: int = 8,
    device: str | None = None,
    progress_cb: ProgressFn | None = None,
) -> RenderResult:
    """Render a full rack-focus bokeh video by streaming GPU-processed frames into FFmpeg."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = require_tool("ffmpeg")
    sensor_mm = resolve_sensor_width_mm(sensor_width_mm)
    resolved_threshold = (
        default_highlight_threshold(color_space)
        if highlight_threshold is None
        else float(highlight_threshold)
    )

    video_src = Path(cache.meta.working_video_path)
    if not video_src.exists():
        video_src = Path(cache.meta.source_path)
    if not video_src.exists():
        raise ExportError(f"Source video for cache is missing: {video_src}")

    info = probe_video(video_src)
    audio_src = str(video_src) if info.has_audio else None
    cmd, codec_used = _build_ffmpeg_video_cmd(
        ffmpeg,
        width=cache.meta.width,
        height=cache.meta.height,
        fps=cache.meta.fps,
        output_path=out,
        video_format=video_format,
        audio_source=audio_src,
    )

    renderer = BokehRenderer(device=device)
    total = cache.meta.num_frames

    def _run_encode(encode_cmd: list[str]) -> int:
        proc = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        rendered = 0
        try:
            for idx, rgb in enumerate(iter_video_frames(video_src, max_frames=total)):
                if idx >= total:
                    break
                focus_m, fstop = track.evaluate(idx)
                depth_m = cache.get_frame(idx)
                params = BokehParams(
                    focus_m=focus_m,
                    fstop=fstop,
                    focal_length_px=cache.meta.focallength_px,
                    sensor_width_mm=sensor_mm,
                    aperture_shape=aperture_shape,
                    max_blur_px=max_blur_px,
                    highlight_gain=highlight_gain,
                    highlight_threshold=resolved_threshold,
                    num_layers=num_layers,
                    color_space=color_space,
                    edge_refine=edge_refine,
                    edge_refine_radius=edge_refine_radius,
                )
                frame_out = renderer.render_frame(rgb, depth_m, params)
                proc.stdin.write(np.ascontiguousarray(frame_out).tobytes())
                rendered += 1
                if progress_cb:
                    progress_cb(rendered, total, f"Rendered frame {rendered}/{total}")
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            ret = proc.wait()
            if ret != 0:
                raise ExportError(stderr_bytes.decode("utf-8", errors="replace").strip() or f"ffmpeg exit {ret}")
            return rendered
        except Exception:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise

    try:
        count = _run_encode(cmd)
    except ExportError as exc:
        # Retry with software x264/x265 if NVENC driver session limit or unsupported card fails.
        if codec_used in ("h264_nvenc", "hevc_nvenc"):
            sw_cmd, codec_used = _nvenc_to_sw_cmd(cmd, codec_used)
            count = _run_encode(sw_cmd)
        else:
            raise ExportError(f"FFmpeg export failed ({codec_used}): {exc}") from exc

    return RenderResult(
        output_path=str(out.resolve()),
        codec=codec_used,
        frames_rendered=count,
        width=cache.meta.width,
        height=cache.meta.height,
        fps=cache.meta.fps,
    )


def export_resolve_setting(
    output_path: str | Path,
    *,
    exr_first_frame: str | Path,
    track: FocusTrack,
    focal_length_px: float,
    width: int,
    sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
    max_blur_px: float = 28.0,
) -> Path:
    """Write a DaVinci Resolve Free Fusion ``.setting`` VariBlur macro driven by the EXR Z sequence."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    exr_str = str(Path(exr_first_frame).resolve()).replace("\\", "\\\\")
    sensor_mm = resolve_sensor_width_mm(sensor_width_mm)
    f_m = (focal_length_px * sensor_mm / max(1, width)) / 1000.0
    kf0 = track.keyframes[0]

    focus_keys = _format_resolve_keyframes(track.keyframes, "focus_m", 4)
    fstop_keys = _format_resolve_keyframes(track.keyframes, "fstop", 3)

    content = f"""{{
\tTools = ordered() {{
\t\tFocusPull_ResolveFree = MacroOperator {{
\t\t\tInputs = ordered() {{
\t\t\t\tMainInput1 = InstanceInput {{
\t\t\t\t\tSourceOp = "FocusPull_VariBlur",
\t\t\t\t\tSource = "Input",
\t\t\t\t}},
\t\t\t\tFocusDistanceMeters = InstanceInput {{
\t\t\t\t\tSourceOp = "FocusPull_CoC",
\t\t\t\t\tSource = "NumberIn1",
\t\t\t\t\tName = "Focus Distance (m)",
\t\t\t\t\tDefault = {kf0.focus_m:.4f},
\t\t\t\t}},
\t\t\t\tFStop = InstanceInput {{
\t\t\t\t\tSourceOp = "FocusPull_CoC",
\t\t\t\t\tSource = "NumberIn2",
\t\t\t\t\tName = "F-Stop",
\t\t\t\t\tDefault = {kf0.fstop:.3f},
\t\t\t\t}},
\t\t\t\tBlurScale = InstanceInput {{
\t\t\t\t\tSourceOp = "FocusPull_VariBlur",
\t\t\t\t\tSource = "BlurSize",
\t\t\t\t\tName = "Max Blur Size",
\t\t\t\t\tDefault = {max_blur_px:.2f},
\t\t\t\t}},
\t\t\t}},
\t\t\tOutputs = {{
\t\t\t\tMainOutput1 = InstanceOutput {{
\t\t\t\t\tSourceOp = "FocusPull_VariBlur",
\t\t\t\t\tSource = "Output",
\t\t\t\t}},
\t\t\t}},
\t\t\tViewInfo = GroupInfo {{ Pos = {{ 0, 0 }} }},
\t\t\tTools = ordered() {{
\t\t\t\tFocusPull_ZLoader = Loader {{
\t\t\t\t\tClips = {{
\t\t\t\t\t\tClip {{
\t\t\t\t\t\t\tID = "Clip1",
\t\t\t\t\t\t\tFilename = "{exr_str}",
\t\t\t\t\t\t\tFormatID = "OpenEXRFormat",
\t\t\t\t\t\t\tStartFrame = 1,
\t\t\t\t\t\t}},
\t\t\t\t\t}},
\t\t\t\t\tInputs = {{
\t\t\t\t\t\t["Clip1.OpenEXRFormat.RedName"] = Input {{ Value = FuID {{ "Z" }} }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tFocusPull_CoC = Custom {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tImage1 = Input {{ SourceOp = "FocusPull_ZLoader", Source = "Output" }},
\t\t\t\t\t\tNumberIn1 = Input {{ SourceOp = "FocusPull_FocusCurve", Source = "Value" }},
\t\t\t\t\t\tNumberIn2 = Input {{ SourceOp = "FocusPull_FStopCurve", Source = "Value" }},
\t\t\t\t\t\tNumberIn3 = Input {{ Value = {focal_length_px:.4f} }},
\t\t\t\t\t\tNumberIn4 = Input {{ Value = {f_m:.6f} }},
\t\t\t\t\t\tNumberIn5 = Input {{ Expression = "FocusPull_VariBlur.BlurSize" }},
\t\t\t\t\t\tRedExpression = Input {{ Value = "min(1.0, ((n3 * n4) / max(0.01, n2 * max(0.02, n1 - n4))) * abs(max(0.05, r1) - n1) / max(0.05, r1) / max(0.01, n5))" }},
\t\t\t\t\t\tGreenExpression = Input {{ Value = "r" }},
\t\t\t\t\t\tBlueExpression = Input {{ Value = "r" }},
\t\t\t\t\t\tAlphaExpression = Input {{ Value = "1" }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tFocusPull_FocusCurve = BezierSpline {{
\t\t\t\t\tKeyFrames = {{
{focus_keys}
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tFocusPull_FStopCurve = BezierSpline {{
\t\t\t\t\tKeyFrames = {{
{fstop_keys}
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t\tFocusPull_VariBlur = VariBlur {{
\t\t\t\t\tInputs = {{
\t\t\t\t\t\tMethod = Input {{ Value = 2 }},
\t\t\t\t\t\tBlurSize = Input {{ Value = {max_blur_px:.2f} }},
\t\t\t\t\t\tBlurImage = Input {{ SourceOp = "FocusPull_CoC", Source = "Output" }},
\t\t\t\t\t}},
\t\t\t\t}},
\t\t\t}},
\t\t}},
\t}},
}}
"""
    dst.write_text(content, encoding="utf-8")
    return dst


def export_blender_script(
    output_path: str | Path,
    *,
    video_path: str | Path,
    exr_first_frame: str | Path,
    track: FocusTrack,
    focal_length_px: float,
    width: int,
    sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
    aperture_shape: ApertureShape = "circular",
    max_blur_px: float = 36.0,
) -> Path:
    """Write a Blender 4.x / 5.0+ Compositor Python script that wires footage + EXR Z-depth -> Defocus."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    bokeh_map = {
        "circular": "CIRCLE",
        "6-blade": "HEXAGON",
        "8-blade": "OCTAGON",
        "anamorphic": "CIRCLE",
    }
    blender_bokeh = bokeh_map.get(aperture_shape, "CIRCLE")
    sensor_mm = resolve_sensor_width_mm(sensor_width_mm)
    focal_mm = round(focal_length_px * sensor_mm / max(1, width), 2)
    kf_py = pprint.pformat(track.to_list(), indent=4, sort_dicts=False)
    vid_str = str(Path(video_path).resolve())
    exr_str = str(Path(exr_first_frame).resolve())

    script = f'''"""Auto-generated by FocusPull v{__version__} for Blender 4.x / 5.0+ Compositor.

Run from Blender's Scripting workspace or via:
    blender --background --python "{dst.name}"
"""

import bpy

VIDEO_PATH = r"{vid_str}"
EXR_FIRST_FRAME = r"{exr_str}"
FOCAL_MM = {focal_mm}
SENSOR_WIDTH_MM = {sensor_mm:.2f}
MAX_BLUR_PX = {max_blur_px:.2f}
BOKEH_SHAPE = "{blender_bokeh}"
KEYFRAMES = {kf_py}


def build_focuspull_compositor():
    scene = bpy.context.scene
    is_blender_5 = bpy.app.version >= (5, 0, 0)
    if is_blender_5:
        tree = bpy.data.node_groups.new("FocusPullCompositor", "CompositorNodeTree")
        scene.compositing_node_group = tree
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    else:
        scene.use_nodes = True
        tree = scene.node_tree
    tree.nodes.clear()

    cam_data = bpy.data.cameras.new("FocusPullCamera")
    cam_data.lens = FOCAL_MM
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.dof.use_dof = True
    cam_obj = bpy.data.objects.new("FocusPullCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    for kf in KEYFRAMES:
        frame = int(kf["frame"]) + 1
        cam_data.dof.focus_distance = float(kf["focus_m"])
        cam_data.dof.aperture_fstop = float(kf["fstop"])
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=frame)
        cam_data.dof.keyframe_insert(data_path="aperture_fstop", frame=frame)

    movie_node = tree.nodes.new("CompositorNodeMovieClip")
    movie_node.location = (-400, 180)
    movie_node.clip = bpy.data.movieclips.load(VIDEO_PATH, check_existing=True)

    exr_node = tree.nodes.new("CompositorNodeImage")
    exr_node.location = (-400, -140)
    exr_img = bpy.data.images.load(EXR_FIRST_FRAME, check_existing=True)
    exr_img.source = "SEQUENCE"
    exr_node.image = exr_img
    exr_node.use_auto_refresh = True

    defocus = tree.nodes.new("CompositorNodeDefocus")
    defocus.location = (40, 60)
    defocus.use_zbuffer = True
    defocus.scene = scene
    defocus.bokeh = BOKEH_SHAPE
    defocus.blur_max = MAX_BLUR_PX
    defocus.f_stop = float(KEYFRAMES[0]["fstop"])

    if is_blender_5:
        comp = tree.nodes.new("NodeGroupOutput")
        comp_input = comp.inputs[0]
    else:
        comp = tree.nodes.new("CompositorNodeComposite")
        comp_input = comp.inputs["Image"]
    comp.location = (360, 60)

    tree.links.new(movie_node.outputs["Image"], defocus.inputs["Image"])
    z_out = exr_node.outputs.get("Z") or exr_node.outputs["Image"]
    tree.links.new(z_out, defocus.inputs["Z"])
    tree.links.new(defocus.outputs["Image"], comp_input)
    print("FocusPull Blender Compositor graph built successfully.")


if __name__ == "__main__":
    build_focuspull_compositor()
'''
    dst.write_text(script, encoding="utf-8")
    return dst
