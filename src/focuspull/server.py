"""FastAPI local studio server with REST endpoints, live GPU preview, and WebSocket progress."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .backends import BACKEND_REGISTRY, DEFAULT_BACKEND_ID, ConsentError, check_backend_consent
from .bokeh import (
    DEFAULT_SENSOR_WIDTH_MM,
    VALID_APERTURE_SHAPES,
    ApertureShape,
    BokehParams,
    BokehRenderer,
    render_depth_colormap,
    render_focus_peaking,
    render_split_wipe,
)
from .cache import CacheDType, CacheError, DepthCache, default_cache_dir
from .color import VALID_COLOR_SPACES, ColorSpace, default_highlight_threshold
from .exporter import (
    ExportError,
    VideoFormat,
    export_blender_script,
    export_depth_matte_png16,
    export_exr_sequence,
    export_resolve_setting,
    render_bokeh_video,
)
from .keyframes import FocusKeyframe, FocusTrack
from .pipeline import collect_doctor_report, run_depth_pipeline
from .refine import refine_depth_map
from .tracker import track_subject_focus
from .video import VideoError, VideoInfo, probe_video, read_frame_at

OverlayMode = Literal["bokeh", "original", "depth", "peaking", "split"]


class LoadProjectRequest(BaseModel):
    video_path: str
    backend: str = DEFAULT_BACKEND_ID
    cache_dir: str | None = None


class RunDepthRequest(BaseModel):
    backend: str = DEFAULT_BACKEND_ID
    dtype: CacheDType = "float32"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    input_size: int = Field(default=518, ge=224, le=1036)
    focal_length_px: float | None = Field(default=None, gt=0)
    normalize_vfr: bool = True
    force: bool = False
    accept_cc_by_nc: bool = False
    accept_apple_amlr: bool = False


class KeyframePayload(BaseModel):
    frame: int = Field(ge=0)
    focus_m: float = Field(ge=0.05, le=200.0)
    fstop: float = Field(default=2.0, ge=1.2, le=16.0)
    easing: Literal["cubic", "linear", "hold"] = "cubic"
    pick_x: float | None = None
    pick_y: float | None = None


class UpdateKeyframesRequest(BaseModel):
    keyframes: list[KeyframePayload]


class TrackSubjectRequest(BaseModel):
    frame: int = Field(ge=0)
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    fstop: float = Field(default=2.0, ge=1.2, le=16.0)
    tolerance_m: float = Field(default=0.08, ge=0.01, le=5.0)
    max_keyframes: int = Field(default=24, ge=2, le=120)


class ExportRequest(BaseModel):
    output_dir: str | None = None
    video_format: VideoFormat = "mp4_h264"
    render_video: bool = True
    export_exr: bool = True
    export_matte_png16: bool = False
    export_resolve: bool = True
    export_blender: bool = False
    aperture_shape: ApertureShape = "circular"
    sensor_width_mm: float = Field(default=DEFAULT_SENSOR_WIDTH_MM, gt=0.0, le=100.0)
    max_blur_px: float = Field(default=36.0, ge=2.0, le=96.0)
    highlight_gain: float = Field(default=1.6, ge=1.0, le=4.0)
    highlight_threshold: float | None = Field(default=None, ge=0.2, le=4.0)
    color_space: ColorSpace = "srgb"
    edge_refine: bool = False
    edge_refine_radius: int = Field(default=8, ge=1, le=32)


@dataclass
class JobState:
    id: str
    kind: Literal["depth", "export"]
    status: Literal["queued", "running", "done", "error"] = "queued"
    current: int = 0
    total: int = 1
    message: str = "Queued"
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        pct = int(round(100.0 * self.current / max(1, self.total)))
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "current": self.current,
            "total": self.total,
            "percent": min(100, max(0, pct)),
            "message": self.message,
            "result": self.result,
            "error": self.error,
        }


@dataclass
class StudioState:
    upload_dir: Path
    video_info: VideoInfo | None = None
    cache: DepthCache | None = None
    cache_dir: Path | None = None
    backend_id: str = DEFAULT_BACKEND_ID
    track: FocusTrack = field(default_factory=lambda: FocusTrack([FocusKeyframe(0, 2.5, 2.0)]))
    renderer: BokehRenderer | None = None
    jobs: dict[str, JobState] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    frame_cache: dict[tuple[str, int], Any] = field(default_factory=dict)

    def get_renderer(self) -> BokehRenderer:
        if self.renderer is None:
            self.renderer = BokehRenderer()
        return self.renderer

    def get_rgb_frame(self, frame_idx: int):
        if self.video_info is None:
            raise HTTPException(status_code=400, detail="No video project loaded.")
        video_path = (
            self.cache.meta.working_video_path
            if self.cache is not None and Path(self.cache.meta.working_video_path).exists()
            else self.video_info.path
        )
        key = (video_path, frame_idx)
        cached = self.frame_cache.get(key)
        if cached is not None:
            return cached
        rgb = read_frame_at(video_path, frame_idx)
        if len(self.frame_cache) >= 24:
            self.frame_cache.pop(next(iter(self.frame_cache)))
        self.frame_cache[key] = rgb
        return rgb

    def close_cache(self) -> None:
        if self.cache is not None:
            self.cache.close()
            self.cache = None

    def summary(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "loaded": self.video_info is not None,
            "video": self.video_info.to_dict() if self.video_info else None,
            "backend": self.backend_id,
            "depth_ready": self.cache is not None,
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            "cache_meta": self.cache.meta.to_dict() if self.cache else None,
            "keyframes": self.track.to_list(),
        }


def _static_dir() -> Path:
    return Path(__file__).resolve().parent / "static"


def create_app(
    *,
    initial_video: str | Path | None = None,
    initial_cache_dir: str | Path | None = None,
    upload_dir: str | Path | None = None,
) -> FastAPI:
    """Create the local FocusPull FastAPI studio application."""
    uploads = Path(upload_dir).resolve() if upload_dir else Path.cwd() / ".focuspull_cache" / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    state = StudioState(upload_dir=uploads)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            with state.lock:
                state.close_cache()

    app = FastAPI(title="FocusPull Studio", version=__version__, lifespan=_lifespan)
    app.state.studio = state

    def _load_project(video_path: str | Path, backend: str = DEFAULT_BACKEND_ID, cache_dir: str | Path | None = None):
        info = probe_video(video_path)
        cdir = Path(cache_dir).resolve() if cache_dir else default_cache_dir(info.path, backend)
        with state.lock:
            state.close_cache()
            state.frame_cache.clear()
            state.video_info = info
            state.backend_id = backend
            state.cache_dir = cdir
            if (cdir / DepthCache.META_NAME).exists() and (cdir / DepthCache.DATA_NAME).exists():
                try:
                    opened = DepthCache.open(cdir, mode="r")
                    state.cache = opened
                    state.backend_id = opened.meta.backend
                    # Seed initial focus distance from frame 0 center pixel when cache exists.
                    center_m = opened.probe_depth(0, opened.meta.width // 2, opened.meta.height // 2)
                    state.track = FocusTrack([FocusKeyframe(0, round(center_m, 2), 2.0)])
                except CacheError:
                    state.cache = None
            else:
                state.track = FocusTrack([FocusKeyframe(0, 2.5, 2.0)])
            return state.summary()

    if initial_video:
        _load_project(initial_video, cache_dir=initial_cache_dir)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/doctor")
    def doctor() -> dict[str, Any]:
        return collect_doctor_report()

    @app.get("/api/backends")
    def list_backends() -> dict[str, Any]:
        return {"backends": [spec.to_dict() for spec in BACKEND_REGISTRY.values()]}

    @app.get("/api/project")
    def get_project() -> dict[str, Any]:
        with state.lock:
            return state.summary()

    @app.post("/api/project/load")
    def load_project(req: LoadProjectRequest) -> dict[str, Any]:
        try:
            return _load_project(req.video_path, backend=req.backend, cache_dir=req.cache_dir)
        except VideoError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/project/upload")
    async def upload_project(file: UploadFile = File(...), backend: str = DEFAULT_BACKEND_ID) -> dict[str, Any]:
        safe_name = Path(file.filename or "clip.mp4").name
        dst = state.upload_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        try:
            with dst.open("wb") as fh:
                shutil.copyfileobj(file.file, fh)
            return _load_project(dst, backend=backend)
        except VideoError as exc:
            if dst.exists():
                dst.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/depth/run")
    def run_depth(req: RunDepthRequest) -> dict[str, Any]:
        with state.lock:
            if state.video_info is None:
                raise HTTPException(status_code=400, detail="Load a video clip before running depth estimation.")
            video_path = state.video_info.path
            total_frames = state.video_info.frame_count
            cache_dir = (
                state.cache_dir
                if state.cache_dir and state.cache_dir.name.endswith(f"_{req.backend}")
                else default_cache_dir(video_path, req.backend)
            )

        try:
            check_backend_consent(
                req.backend,
                accept_cc_by_nc=req.accept_cc_by_nc,
                accept_apple_amlr=req.accept_apple_amlr,
            )
        except ConsentError as exc:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "consent_required",
                    "backend": exc.backend_id,
                    "consent_kind": exc.consent_kind,
                    "license": exc.license_name,
                    "message": str(exc),
                },
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = JobState(id=uuid.uuid4().hex[:12], kind="depth", total=total_frames, message="Starting depth engine")
        with state.lock:
            state.jobs[job.id] = job

        def _worker() -> None:
            job.status = "running"

            def _cb(cur: int, tot: int, msg: str) -> None:
                job.current = cur
                job.total = max(1, tot)
                job.message = msg

            try:
                opened = run_depth_pipeline(
                    video_path,
                    backend_id=req.backend,
                    cache_dir=cache_dir,
                    dtype=req.dtype,
                    precision=req.precision,
                    input_size=req.input_size,
                    focal_length_px=req.focal_length_px,
                    normalize_vfr=req.normalize_vfr,
                    accept_cc_by_nc=req.accept_cc_by_nc,
                    accept_apple_amlr=req.accept_apple_amlr,
                    force=req.force,
                    progress_cb=_cb,
                )
                with state.lock:
                    state.close_cache()
                    state.cache = opened
                    state.cache_dir = opened.cache_dir
                    state.backend_id = opened.meta.backend
                    state.frame_cache.clear()
                    center_m = opened.probe_depth(0, opened.meta.width // 2, opened.meta.height // 2)
                    if len(state.track.keyframes) == 1 and state.track.keyframes[0].frame == 0:
                        state.track = FocusTrack([FocusKeyframe(0, round(center_m, 2), state.track.keyframes[0].fstop)])
                    job.result = state.summary()
                job.current = job.total
                job.message = "Depth cache ready"
                job.status = "done"
            except Exception as exc:
                job.error = str(exc)
                job.message = f"Failed: {exc}"
                job.status = "error"

        threading.Thread(target=_worker, daemon=True).start()
        return {"job": job.to_dict()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job.to_dict()

    @app.websocket("/ws/jobs/{job_id}")
    async def ws_job_progress(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        try:
            while True:
                job = state.jobs.get(job_id)
                if job is None:
                    await websocket.send_json({"error": f"Job '{job_id}' not found."})
                    break
                await websocket.send_json(job.to_dict())
                if job.status in ("done", "error"):
                    break
                await asyncio.sleep(0.2)
        except WebSocketDisconnect:
            return
        finally:
            try:
                await websocket.close()
            except Exception:
                pass

    @app.get("/api/frame/{frame_idx}/probe")
    def probe_frame(
        frame_idx: int,
        x: int = Query(ge=0),
        y: int = Query(ge=0),
        radius: int = Query(default=3, ge=0, le=20),
    ) -> dict[str, Any]:
        with state.lock:
            if state.cache is None:
                raise HTTPException(status_code=400, detail="Run depth estimation before probing focus distance.")
            depth_m = state.cache.probe_depth(frame_idx, x, y, radius=radius)
            stats = state.cache.frame_percentiles(frame_idx)
            f_px = state.cache.meta.focallength_px
            w, h = state.cache.meta.width, state.cache.meta.height
        return {
            "frame": frame_idx,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "depth_m": round(depth_m, 3),
            "focallength_px": round(f_px, 2),
            "stats": stats,
        }

    @app.get("/api/frame/{frame_idx}/preview")
    def preview_frame(
        frame_idx: int,
        focus_m: float | None = Query(default=None, ge=0.05, le=200.0),
        fstop: float | None = Query(default=None, ge=1.2, le=16.0),
        aperture: ApertureShape = Query(default="circular"),
        sensor_width_mm: float = Query(default=DEFAULT_SENSOR_WIDTH_MM, gt=0.0, le=100.0),
        overlay: OverlayMode = Query(default="bokeh"),
        split: float = Query(default=0.5, ge=0.0, le=1.0),
        max_blur: float = Query(default=36.0, ge=2.0, le=96.0),
        highlight_gain: float = Query(default=1.6, ge=1.0, le=4.0),
        highlight_threshold: float | None = Query(default=None, ge=0.2, le=4.0),
        color_space: ColorSpace = Query(default="srgb"),
        edge_refine: bool = Query(default=False),
        edge_refine_radius: int = Query(default=8, ge=1, le=32),
        max_width: int = Query(default=1280, ge=320, le=3840),
    ) -> Response:
        if aperture not in VALID_APERTURE_SHAPES:
            raise HTTPException(status_code=400, detail=f"Invalid aperture shape '{aperture}'.")
        if color_space not in VALID_COLOR_SPACES:
            raise HTTPException(status_code=400, detail=f"Invalid color space '{color_space}'.")
        with state.lock:
            if state.video_info is None:
                raise HTTPException(status_code=400, detail="No video loaded.")
            rgb = state.get_rgb_frame(frame_idx)
            cache = state.cache
            track_focus, track_fstop = state.track.evaluate(frame_idx)
            use_focus = focus_m if focus_m is not None else track_focus
            use_fstop = fstop if fstop is not None else track_fstop

            if cache is None or overlay == "original":
                out_rgb = rgb
            else:
                depth_m = cache.get_frame(frame_idx)
                f_px = cache.meta.focallength_px
                # Scale down very large 4K frames for responsive live scrubbing while keeping exact optics.
                h, w = rgb.shape[:2]
                if w > max_width:
                    scale = max_width / float(w)
                    nh = max(2, int(round(h * scale)))
                    rgb_work = cv2.resize(rgb, (max_width, nh), interpolation=cv2.INTER_AREA)
                    depth_work = cv2.resize(depth_m, (max_width, nh), interpolation=cv2.INTER_NEAREST)
                    f_work = f_px * scale
                    blur_work = max_blur * scale
                else:
                    rgb_work = rgb
                    depth_work = depth_m
                    f_work = f_px
                    blur_work = max_blur

                if overlay == "depth":
                    d_vis = (
                        refine_depth_map(rgb_work, depth_work, radius=edge_refine_radius)
                        if edge_refine
                        else depth_work
                    )
                    out_rgb = render_depth_colormap(d_vis)
                elif overlay == "peaking":
                    d_pk = (
                        refine_depth_map(rgb_work, depth_work, radius=edge_refine_radius)
                        if edge_refine
                        else depth_work
                    )
                    out_rgb = render_focus_peaking(
                        rgb_work,
                        d_pk,
                        focus_m=use_focus,
                        fstop=use_fstop,
                        focal_length_px=f_work,
                        sensor_width_mm=sensor_width_mm,
                    )
                else:
                    use_threshold = (
                        default_highlight_threshold(color_space)
                        if highlight_threshold is None
                        else highlight_threshold
                    )
                    params = BokehParams(
                        focus_m=use_focus,
                        fstop=use_fstop,
                        focal_length_px=f_work,
                        sensor_width_mm=sensor_width_mm,
                        aperture_shape=aperture,
                        max_blur_px=blur_work,
                        highlight_gain=highlight_gain,
                        highlight_threshold=use_threshold,
                        color_space=color_space,
                        edge_refine=edge_refine,
                        edge_refine_radius=edge_refine_radius,
                    )
                    bokeh_rgb = state.get_renderer().render_frame(rgb_work, depth_work, params)
                    out_rgb = render_split_wipe(rgb_work, bokeh_rgb, split) if overlay == "split" else bokeh_rgb

        bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed encoding preview JPEG.")
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/keyframes")
    def get_keyframes() -> dict[str, Any]:
        with state.lock:
            total = state.video_info.frame_count if state.video_info else 1
            focus_curve, fstop_curve = state.track.sample_range(total)
            return {
                "keyframes": state.track.to_list(),
                "curve": {
                    "focus_m": [round(float(v), 3) for v in focus_curve],
                    "fstop": [round(float(v), 2) for v in fstop_curve],
                },
            }

    @app.put("/api/keyframes")
    def put_keyframes(req: UpdateKeyframesRequest) -> dict[str, Any]:
        if not req.keyframes:
            raise HTTPException(status_code=400, detail="At least one keyframe is required.")
        try:
            track = FocusTrack([FocusKeyframe(**k.model_dump()) for k in req.keyframes])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with state.lock:
            state.track = track
            total = state.video_info.frame_count if state.video_info else 1
            focus_curve, fstop_curve = track.sample_range(total)
            return {
                "keyframes": track.to_list(),
                "curve": {
                    "focus_m": [round(float(v), 3) for v in focus_curve],
                    "fstop": [round(float(v), 2) for v in fstop_curve],
                },
            }

    @app.post("/api/track")
    def track_subject(req: TrackSubjectRequest) -> dict[str, Any]:
        with state.lock:
            if state.cache is None or state.video_info is None:
                raise HTTPException(status_code=400, detail="Run depth estimation before auto-tracking a subject.")
            cache_dir = state.cache.cache_dir
            total = state.video_info.frame_count
        try:
            with DepthCache.open(cache_dir, mode="r") as cache:
                result = track_subject_focus(
                    cache,
                    seed_frame=req.frame,
                    seed_x=req.x,
                    seed_y=req.y,
                    fstop=req.fstop,
                    tolerance_m=req.tolerance_m,
                    max_keyframes=req.max_keyframes,
                )
            track = FocusTrack(result.keyframes)
            with state.lock:
                state.track = track
                focus_curve, fstop_curve = track.sample_range(total)
            return {
                "keyframes": track.to_list(),
                "curve": {
                    "focus_m": [round(float(v), 3) for v in focus_curve],
                    "fstop": [round(float(v), 2) for v in fstop_curve],
                },
                "points": [p.to_dict() for p in result.points],
                "lost_frames": result.lost_frames,
            }
        except (CacheError, VideoError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/export")
    def start_export(req: ExportRequest) -> dict[str, Any]:
        with state.lock:
            if state.cache is None or state.video_info is None:
                raise HTTPException(status_code=400, detail="Run depth estimation before exporting.")
            cache_dir = state.cache.cache_dir
            stem = Path(state.video_info.path).stem
            out_root = Path(req.output_dir).resolve() if req.output_dir else Path(state.video_info.path).parent / f"{stem}_focuspull_out"
            track = FocusTrack(list(state.track.keyframes))
            total_frames = state.cache.meta.num_frames

        job = JobState(id=uuid.uuid4().hex[:12], kind="export", total=total_frames, message="Preparing export")
        with state.lock:
            state.jobs[job.id] = job

        def _worker() -> None:
            job.status = "running"
            artifacts: dict[str, Any] = {"output_dir": str(out_root)}
            out_root.mkdir(parents=True, exist_ok=True)
            try:
                with DepthCache.open(cache_dir, mode="r") as cache:
                    if req.render_video:
                        ext = ".mov" if req.video_format == "prores_422_hq" else ".mp4"
                        vid_out = out_root / f"{stem}_focuspull{ext}"
                        use_threshold = (
                            default_highlight_threshold(req.color_space)
                            if req.highlight_threshold is None
                            else req.highlight_threshold
                        )
                        res = render_bokeh_video(
                            cache,
                            track,
                            vid_out,
                            video_format=req.video_format,
                            aperture_shape=req.aperture_shape,
                            sensor_width_mm=req.sensor_width_mm,
                            max_blur_px=req.max_blur_px,
                            highlight_gain=req.highlight_gain,
                            highlight_threshold=use_threshold,
                            color_space=req.color_space,
                            edge_refine=req.edge_refine,
                            edge_refine_radius=req.edge_refine_radius,
                            progress_cb=lambda c, t, m: _update_job(job, c, t, m),
                        )
                        artifacts["video"] = res.output_path
                        artifacts["codec"] = res.codec

                    exr_first: Path | None = None
                    if req.export_exr or req.export_resolve or req.export_blender:
                        exr_dir = out_root / f"{stem}_zdepth"
                        exr_paths = export_exr_sequence(
                            cache,
                            exr_dir,
                            edge_refine=req.edge_refine,
                            edge_refine_radius=req.edge_refine_radius,
                            progress_cb=lambda c, t, m: _update_job(job, c, t, m),
                        )
                        exr_first = exr_paths[0]
                        artifacts["exr_dir"] = str(exr_dir)
                        artifacts["exr_count"] = len(exr_paths)

                    if req.export_matte_png16:
                        matte_dir = out_root / f"{stem}_matte16"
                        matte_paths = export_depth_matte_png16(
                            cache,
                            matte_dir,
                            progress_cb=lambda c, t, m: _update_job(job, c, t, m),
                        )
                        artifacts["matte_dir"] = str(matte_dir)
                        artifacts["matte_count"] = len(matte_paths)

                    if req.export_resolve and exr_first is not None:
                        setting_path = out_root / "FocusPull_ResolveFree.setting"
                        export_resolve_setting(
                            setting_path,
                            exr_first_frame=exr_first,
                            track=track,
                            focal_length_px=cache.meta.focallength_px,
                            width=cache.meta.width,
                            sensor_width_mm=req.sensor_width_mm,
                            max_blur_px=req.max_blur_px,
                        )
                        artifacts["resolve_setting"] = str(setting_path)

                    if req.export_blender and exr_first is not None:
                        blender_path = out_root / "focuspull_blender_comp.py"
                        export_blender_script(
                            blender_path,
                            video_path=cache.meta.working_video_path,
                            exr_first_frame=exr_first,
                            track=track,
                            focal_length_px=cache.meta.focallength_px,
                            width=cache.meta.width,
                            sensor_width_mm=req.sensor_width_mm,
                            aperture_shape=req.aperture_shape,
                            max_blur_px=req.max_blur_px,
                        )
                        artifacts["blender_script"] = str(blender_path)

                    (out_root / "keyframes.json").write_text(track.to_json(), encoding="utf-8")
                    artifacts["keyframes_json"] = str(out_root / "keyframes.json")

                job.result = artifacts
                job.current = job.total
                job.message = "Export complete"
                job.status = "done"
            except (ExportError, CacheError, VideoError, Exception) as exc:
                job.error = str(exc)
                job.message = f"Export failed: {exc}"
                job.status = "error"

        threading.Thread(target=_worker, daemon=True).start()
        return {"job": job.to_dict()}

    static_root = _static_dir()
    assets_dir = static_root / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        idx = static_root / "index.html"
        if not idx.exists():
            raise HTTPException(
                status_code=503,
                detail="Studio UI bundle not found. Build web/ with 'npm run build' inside web/.",
            )
        return FileResponse(str(idx))

    return app


def _update_job(job: JobState, cur: int, tot: int, msg: str) -> None:
    job.current = cur
    job.total = max(1, tot)
    job.message = msg
