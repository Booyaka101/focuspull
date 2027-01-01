"""Typer CLI for FocusPull: ui, depth, render, and doctor commands."""

from __future__ import annotations

import json
import sys
import threading
import time
import warnings
import webbrowser
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", message="Failed to find CUDA.", module=r"triton\.windows_utils")

import typer
import uvicorn

from . import __version__
from .backends import DEFAULT_BACKEND_ID, ConsentError
from .bokeh import SENSOR_PRESETS, VALID_APERTURE_SHAPES, ApertureShape, resolve_sensor_width_mm
from .cache import CacheDType, CacheError
from .color import VALID_COLOR_SPACES, ColorSpace
from .exporter import (
    ExportError,
    VideoFormat,
    export_blender_script,
    export_depth_matte_png16,
    export_exr_sequence,
    export_resolve_setting,
    render_bokeh_video,
)
from .keyframes import FocusKeyframe, FocusTrack, parse_cli_keyframes
from .pipeline import collect_doctor_report, run_depth_pipeline
from .server import create_app
from .tracker import track_subject_focus
from .video import VideoError

app = typer.Typer(
    name="focuspull",
    help="Offline Windows 11 + CUDA studio and CLI for metric video depth, rack-focus bokeh, and OpenEXR Z-depth export.",
    no_args_is_help=True,
    add_completion=False,
)


def _fail(msg: str, code: int = 1) -> None:
    typer.secho(f"Error: {msg}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=code)


def _cli_progress(label: str):
    state = {"last_pct": -1}

    def _cb(cur: int, tot: int, msg: str) -> None:
        pct = int(round(100.0 * cur / max(1, tot)))
        if pct != state["last_pct"] and (pct % 10 == 0 or cur == tot):
            state["last_pct"] = pct
            typer.echo(f"[{label}] {pct:3d}% ({cur}/{tot}) - {msg}")

    return _cb


@app.command()
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Output diagnostics as JSON."),
) -> None:
    """Inspect CUDA GPU, PyTorch SDPA, OpenEXR, FFmpeg/NVENC, and available depth backends."""
    report = collect_doctor_report()
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    typer.echo(f"FocusPull v{__version__} environment check")
    typer.echo(f"  OS / Python : {report['os']} / Python {report['python']}")
    typer.echo(
        f"  PyTorch     : {report['torch']} (CUDA={report['cuda_available']}, "
        f"bf16={report['bf16_supported']}, SDPA={report['sdpa_available']})"
    )
    if report["cuda_available"]:
        typer.echo(f"  GPU         : {report['gpu_name']} ({report['vram_gb']} GB VRAM)")
    else:
        typer.echo("  GPU         : None detected (CPU fallback)")
    typer.echo(f"  OpenEXR     : {report['openexr']} | OpenCV {report['opencv']} | PyAV {report['pyav']}")
    typer.echo(
        f"  FFmpeg      : available={report['ffmpeg']} | NVENC H.264={report['nvenc_h264']} "
        f"| NVENC HEVC={report['nvenc_hevc']} | ProRes={report['prores_ks']}"
    )
    typer.echo(f"  DepthPro2   : opt-in package installed={report['depth_pro_2_installed']}")
    typer.echo("  Backends:")
    for b in report["backends"]:
        gate = "default, no prompt" if b["commercial_ok"] else f"opt-in ({b['cli_consent_flag']})"
        typer.echo(f"    - {b['id']:<18} {b['license']:<28} {gate}")


@app.command()
def depth(
    video: Path = typer.Argument(..., help="Input video file (MP4/MOV/MKV)."),
    backend: str = typer.Option(DEFAULT_BACKEND_ID, "--backend", "-b", help="Depth backend ID."),
    cache_dir: Optional[Path] = typer.Option(None, "--cache-dir", help="Custom local cache directory."),
    dtype: str = typer.Option("float32", "--dtype", help="Depth cache precision: float32 or float16."),
    precision: str = typer.Option("bf16", "--precision", help="CUDA inference precision: bf16, fp16, or fp32."),
    input_size: int = typer.Option(518, "--input-size", help="Model inference resolution."),
    focal_px: Optional[float] = typer.Option(None, "--focal-px", help="Override camera focal length in pixels."),
    normalize_vfr: bool = typer.Option(True, "--normalize-vfr/--no-normalize-vfr", help="Normalize VFR clips to CFR."),
    force: bool = typer.Option(False, "--force", help="Recompute depth even if a matching cache exists."),
    exr_dir: Optional[Path] = typer.Option(None, "--exr-dir", help="Also export 32-bit float OpenEXR Z-depth sequence."),
    edge_refine: bool = typer.Option(False, "--edge-refine/--no-edge-refine", help="Apply RGB-guided depth edge refinement to EXR export."),
    matte_dir: Optional[Path] = typer.Option(None, "--matte-dir", help="Also export 16-bit PNG depth mattes."),
    accept_cc_by_nc: bool = typer.Option(False, "--accept-cc-by-nc", help="Accept CC-BY-NC-4.0 non-commercial terms."),
    accept_apple_amlr: bool = typer.Option(False, "--accept-apple-amlr", help="Accept Apple AMLR non-commercial terms."),
) -> None:
    """Estimate temporally consistent metric depth (meters) and store it in the local disk cache."""
    if dtype not in ("float32", "float16"):
        _fail(f"Invalid --dtype '{dtype}'. Use float32 or float16.")
    cache_dtype: CacheDType = "float32" if dtype == "float32" else "float16"

    try:
        cache = run_depth_pipeline(
            video,
            backend_id=backend,
            cache_dir=cache_dir,
            dtype=cache_dtype,
            precision=precision,
            input_size=input_size,
            focal_length_px=focal_px,
            normalize_vfr=normalize_vfr,
            accept_cc_by_nc=accept_cc_by_nc,
            accept_apple_amlr=accept_apple_amlr,
            force=force,
            progress_cb=_cli_progress("depth"),
        )
    except (ConsentError, VideoError, CacheError, ValueError, FileNotFoundError, RuntimeError) as exc:
        _fail(str(exc))
        return
    except Exception as exc:
        _fail(f"Depth estimation failed: {exc}")
        return

    with cache:
        typer.echo(f"Depth cache ready: {cache.cache_dir}")
        typer.echo(
            f"  Frames: {cache.meta.num_frames} ({cache.meta.width}x{cache.meta.height} @ {cache.meta.fps:.3f} fps)"
        )
        typer.echo(
            f"  Backend: {cache.meta.backend} | Focal: {cache.meta.focallength_px:.2f} px | "
            f"Range: {cache.meta.depth_min_m:.2f} m .. {cache.meta.depth_max_m:.2f} m"
        )
        if exr_dir is not None:
            exr_files = export_exr_sequence(
                cache,
                exr_dir,
                edge_refine=edge_refine,
                progress_cb=_cli_progress("exr"),
            )
            typer.echo(f"  Exported {len(exr_files)} OpenEXR Z-depth files -> {exr_dir.resolve()}")
        if matte_dir is not None:
            matte_files = export_depth_matte_png16(cache, matte_dir, progress_cb=_cli_progress("matte16"))
            typer.echo(f"  Exported {len(matte_files)} 16-bit PNG depth mattes -> {matte_dir.resolve()}")


@app.command()
def render(
    video: Path = typer.Argument(..., help="Input video file."),
    keyframes: Optional[str] = typer.Option(
        None,
        "--keyframes",
        "-k",
        help="Keyframe spec 'frame:focus_m[:fstop],...' or JSON path (default: frame 0 center depth).",
    ),
    track_point: Optional[str] = typer.Option(
        None,
        "--track-point",
        help="Auto-follow subject via bidirectional optical flow: 'frame:x:y' (pixels).",
    ),
    focus_m: Optional[float] = typer.Option(None, "--focus-m", help="Single constant focus distance in meters."),
    fstop: float = typer.Option(2.0, "--fstop", help="Default aperture f-stop (1.2 - 16.0)."),
    aperture: str = typer.Option("circular", "--aperture", help="Aperture blades: circular, 6-blade, 8-blade, anamorphic."),
    sensor_width: str = typer.Option(
        "full_frame",
        "--sensor-width",
        help=f"Sensor width preset ({', '.join(SENSOR_PRESETS)}) or custom mm value.",
    ),
    color_space: str = typer.Option("srgb", "--color-space", help="Transfer curve: srgb, rec709, slog3, vlog, apple_log, acescct."),
    edge_refine: bool = typer.Option(False, "--edge-refine/--no-edge-refine", help="Apply RGB-guided depth edge refinement."),
    max_blur: float = typer.Option(36.0, "--max-blur", help="Maximum bokeh blur radius in pixels."),
    highlight_gain: float = typer.Option(1.6, "--highlight-gain", help="Linear-light specular highlight bloom gain."),
    highlight_threshold: Optional[float] = typer.Option(
        None,
        "--highlight-threshold",
        help="Scene-linear bloom threshold in [0.2, 4.0] (default: color-space preset).",
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Rendered video output path."),
    video_format: str = typer.Option("mp4_h264", "--format", "-f", help="Video format: mp4_h264, mp4_hevc, prores_422_hq."),
    backend: str = typer.Option(DEFAULT_BACKEND_ID, "--backend", "-b", help="Depth backend ID."),
    cache_dir: Optional[Path] = typer.Option(None, "--cache-dir", help="Depth cache directory."),
    exr_dir: Optional[Path] = typer.Option(None, "--exr-dir", help="Export 32-bit float OpenEXR Z-depth sequence."),
    matte_dir: Optional[Path] = typer.Option(None, "--matte-dir", help="Export 16-bit PNG depth mattes."),
    resolve_setting: Optional[Path] = typer.Option(None, "--resolve-setting", help="Export DaVinci Resolve Free .setting macro."),
    blender_script: Optional[Path] = typer.Option(None, "--blender-script", help="Export Blender Compositor Python script."),
    accept_cc_by_nc: bool = typer.Option(False, "--accept-cc-by-nc", help="Accept CC-BY-NC-4.0 non-commercial terms."),
    accept_apple_amlr: bool = typer.Option(False, "--accept-apple-amlr", help="Accept Apple AMLR non-commercial terms."),
) -> None:
    """Render a rack-focus bokeh video and optional OpenEXR / Resolve / Blender VFX exports."""
    if aperture not in VALID_APERTURE_SHAPES:
        _fail(f"Invalid --aperture '{aperture}'. Choose from: {', '.join(VALID_APERTURE_SHAPES)}")
    if color_space not in VALID_COLOR_SPACES:
        _fail(f"Invalid --color-space '{color_space}'. Choose from: {', '.join(VALID_COLOR_SPACES)}")
    if video_format not in ("mp4_h264", "mp4_hevc", "prores_422_hq"):
        _fail(f"Invalid --format '{video_format}'. Choose from: mp4_h264, mp4_hevc, prores_422_hq")
    if highlight_threshold is not None and not (0.2 <= highlight_threshold <= 4.0):
        _fail(f"Invalid --highlight-threshold '{highlight_threshold}'. Expected value in [0.2, 4.0].")
    try:
        sensor_width_mm = resolve_sensor_width_mm(sensor_width)
    except ValueError as exc:
        _fail(str(exc))
        return

    ap_shape: ApertureShape = aperture  # type: ignore[assignment]
    cspace: ColorSpace = color_space  # type: ignore[assignment]
    vfmt: VideoFormat = video_format  # type: ignore[assignment]

    try:
        cache = run_depth_pipeline(
            video,
            backend_id=backend,
            cache_dir=cache_dir,
            accept_cc_by_nc=accept_cc_by_nc,
            accept_apple_amlr=accept_apple_amlr,
            progress_cb=_cli_progress("depth"),
        )
    except (ConsentError, VideoError, CacheError, ValueError, FileNotFoundError, RuntimeError) as exc:
        _fail(str(exc))
        return

    with cache:
        try:
            if track_point:
                parts = track_point.strip().split(":")
                if len(parts) != 3:
                    raise ValueError(f"Invalid --track-point '{track_point}'. Use 'frame:x:y' (example: '0:360:400').")
                t_res = track_subject_focus(
                    cache,
                    seed_frame=int(parts[0]),
                    seed_x=float(parts[1]),
                    seed_y=float(parts[2]),
                    fstop=fstop,
                    progress_cb=_cli_progress("track"),
                )
                track = FocusTrack(t_res.keyframes)
                typer.echo(
                    f"Auto-tracked {len(t_res.points)} frames -> {len(t_res.keyframes)} keyframes "
                    f"(occluded={t_res.lost_frames})"
                )
            elif keyframes:
                track = parse_cli_keyframes(keyframes, default_fstop=fstop)
            elif focus_m is not None:
                track = FocusTrack([FocusKeyframe(0, focus_m, fstop)])
            else:
                center_m = cache.probe_depth(0, cache.meta.width // 2, cache.meta.height // 2)
                track = FocusTrack([FocusKeyframe(0, round(center_m, 2), fstop)])

            ext = ".mov" if vfmt == "prores_422_hq" else ".mp4"
            out_path = output if output else video.resolve().with_name(f"{video.stem}_focuspull{ext}")

            res = render_bokeh_video(
                cache,
                track,
                out_path,
                video_format=vfmt,
                aperture_shape=ap_shape,
                sensor_width_mm=sensor_width_mm,
                max_blur_px=max_blur,
                highlight_gain=highlight_gain,
                highlight_threshold=highlight_threshold,
                color_space=cspace,
                edge_refine=edge_refine,
                progress_cb=_cli_progress("render"),
            )
            typer.echo(
                f"Rendered {res.frames_rendered} frames ({res.codec}, {res.width}x{res.height} @ {res.fps:.3f} fps)"
            )
            typer.echo(f"  Video: {res.output_path}")

            exr_first: Path | None = None
            need_exr = exr_dir is not None or resolve_setting is not None or blender_script is not None
            if need_exr:
                actual_exr_dir = exr_dir if exr_dir else out_path.parent / f"{video.stem}_zdepth"
                exr_paths = export_exr_sequence(
                    cache,
                    actual_exr_dir,
                    edge_refine=edge_refine,
                    progress_cb=_cli_progress("exr"),
                )
                exr_first = exr_paths[0]
                typer.echo(f"  OpenEXR Z-depth: {len(exr_paths)} files in {actual_exr_dir.resolve()}")

            if matte_dir is not None:
                matte_paths = export_depth_matte_png16(cache, matte_dir, progress_cb=_cli_progress("matte16"))
                typer.echo(f"  16-bit PNG mattes: {len(matte_paths)} files in {matte_dir.resolve()}")

            if resolve_setting is not None and exr_first is not None:
                rpath = export_resolve_setting(
                    resolve_setting,
                    exr_first_frame=exr_first,
                    track=track,
                    focal_length_px=cache.meta.focallength_px,
                    width=cache.meta.width,
                    sensor_width_mm=sensor_width_mm,
                    max_blur_px=max_blur,
                )
                typer.echo(f"  Resolve Free macro: {rpath.resolve()}")

            if blender_script is not None and exr_first is not None:
                bpath = export_blender_script(
                    blender_script,
                    video_path=cache.meta.working_video_path,
                    exr_first_frame=exr_first,
                    track=track,
                    focal_length_px=cache.meta.focallength_px,
                    width=cache.meta.width,
                    sensor_width_mm=sensor_width_mm,
                    aperture_shape=ap_shape,
                    max_blur_px=max_blur,
                )
                typer.echo(f"  Blender script: {bpath.resolve()}")
        except (ExportError, VideoError, CacheError, ValueError, FileNotFoundError) as exc:
            _fail(str(exc))
            return


@app.command()
def ui(
    video: Optional[Path] = typer.Option(None, "--video", "-v", help="Optional video to preload in the Studio."),
    cache_dir: Optional[Path] = typer.Option(None, "--cache-dir", help="Optional existing depth cache directory."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (default loopback 127.0.0.1)."),
    port: int = typer.Option(8765, "--port", "-p", help="Local HTTP port."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser window automatically."),
) -> None:
    """Launch the FocusPull local desktop studio UI."""
    try:
        fastapi_app = create_app(initial_video=video, initial_cache_dir=cache_dir)
    except VideoError as exc:
        _fail(str(exc))
        return

    url = f"http://{host}:{port}"
    typer.echo(f"FocusPull Studio v{__version__} listening on {url}")
    if not no_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        typer.echo("Cancelled.", err=True)
        sys.exit(130)


if __name__ == "__main__":
    main()
