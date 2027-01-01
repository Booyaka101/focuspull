"""Unit tests for keyframe spline easing, float32 OpenEXR round-trip, VFR detection, and VFX exporters."""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import subprocess
import sys
import types

import av
import cv2
import numpy as np
import pytest

from focuspull import __version__
from focuspull.cache import DepthCache
from focuspull.exporter import (
    _nvenc_to_sw_cmd,
    export_blender_script,
    export_depth_matte_png16,
    export_resolve_setting,
    read_zdepth_exr,
    write_zdepth_exr,
)
from focuspull.keyframes import FocusKeyframe, FocusTrack, parse_cli_keyframes
from focuspull.video import normalize_to_cfr, probe_video, read_frame_at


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


def _make_fake_bpy(version: tuple[int, int, int]):
    """Build a minimal strict bpy stub modeling Blender 4.x vs 5.0+ Compositor APIs."""
    is_v5 = version >= (5, 0, 0)
    links: list[tuple] = []
    created_nodes: dict[str, object] = {}
    keyframes_inserted: list[tuple[str, int, float, float]] = []
    interface_sockets: list[dict] = []

    class FakeSocket:
        def __init__(self, name: str):
            self.name = name

    class FakeSockets(dict):
        def __init__(self, names: list[str]):
            super().__init__({n: FakeSocket(n) for n in names})
            self._list = [self[n] for n in names]

        def __getitem__(self, key):
            if isinstance(key, int):
                return self._list[key]
            return super().__getitem__(key)

    class FakeNode:
        def __init__(self, node_type: str):
            self.node_type = node_type
            self.location = (0, 0)
            if node_type == "CompositorNodeMovieClip":
                self.outputs = FakeSockets(["Image"])
                self.inputs = FakeSockets([])
            elif node_type == "CompositorNodeImage":
                self.outputs = FakeSockets(["Image", "Z"])
                self.inputs = FakeSockets([])
            elif node_type == "CompositorNodeDefocus":
                self.outputs = FakeSockets(["Image"])
                self.inputs = FakeSockets(["Image", "Z"])
            elif node_type == "NodeGroupOutput":
                self.outputs = FakeSockets([])
                self.inputs = FakeSockets(["Image"])
            elif node_type == "CompositorNodeComposite":
                self.outputs = FakeSockets([])
                self.inputs = FakeSockets(["Image"])
            else:
                raise AssertionError(f"Unexpected node type: {node_type}")

    class FakeNodes:
        def clear(self):
            created_nodes.clear()

        def new(self, node_type: str):
            if is_v5 and node_type == "CompositorNodeComposite":
                raise RuntimeError("CompositorNodeComposite was removed in Blender 5.0")
            if not is_v5 and node_type == "NodeGroupOutput":
                raise RuntimeError("Expected CompositorNodeComposite on Blender 4.x")
            node = FakeNode(node_type)
            created_nodes[node_type] = node
            return node

    class FakeLinks:
        def new(self, src, dst):
            links.append((src, dst))

    class FakeInterface:
        def new_socket(self, *, name: str, in_out: str, socket_type: str):
            interface_sockets.append({"name": name, "in_out": in_out, "socket_type": socket_type})

    class FakeTree:
        def __init__(self, name: str = "SceneTree", tree_type: str = "CompositorNodeTree"):
            self.name = name
            self.tree_type = tree_type
            self.nodes = FakeNodes()
            self.links = FakeLinks()
            if is_v5:
                self.interface = FakeInterface()

    class FakeDOF:
        def __init__(self):
            self.use_dof = False
            self.focus_distance = 0.0
            self.aperture_fstop = 0.0

        def keyframe_insert(self, *, data_path: str, frame: int):
            keyframes_inserted.append((data_path, frame, self.focus_distance, self.aperture_fstop))

    class FakeCameraData:
        def __init__(self, name: str):
            self.name = name
            self.lens = 0.0
            self.sensor_width = 0.0
            self.dof = FakeDOF()

    class FakeCameraObj:
        def __init__(self, name: str, data: FakeCameraData):
            self.name = name
            self.data = data

    class FakeScene:
        def __init__(self):
            self.collection = types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda _o: None))
            self.camera = None
            if is_v5:
                self.compositing_node_group = None
            else:
                self.use_nodes = False
                self.node_tree = FakeTree()

        def __getattr__(self, name: str):
            if is_v5 and name in ("use_nodes", "node_tree"):
                raise AttributeError(f"Blender 5.0 scene has no attribute '{name}'")
            raise AttributeError(name)

    scene = FakeScene()
    node_groups: list[FakeTree] = []
    cameras: list[FakeCameraData] = []

    def _new_node_group(name: str, tree_type: str):
        assert tree_type == "CompositorNodeTree"
        tree = FakeTree(name, tree_type)
        node_groups.append(tree)
        return tree

    def _new_camera(name: str):
        cam = FakeCameraData(name)
        cameras.append(cam)
        return cam

    mod = types.ModuleType("bpy")
    mod.app = types.SimpleNamespace(version=version)
    mod.context = types.SimpleNamespace(scene=scene)
    mod.data = types.SimpleNamespace(
        node_groups=types.SimpleNamespace(new=_new_node_group),
        cameras=types.SimpleNamespace(new=_new_camera),
        objects=types.SimpleNamespace(new=lambda n, d: FakeCameraObj(n, d)),
        movieclips=types.SimpleNamespace(load=lambda p, check_existing=True: {"path": p}),
        images=types.SimpleNamespace(
            load=lambda p, check_existing=True: types.SimpleNamespace(path=p, source="FILE")
        ),
    )
    state = {
        "scene": scene,
        "node_groups": node_groups,
        "cameras": cameras,
        "nodes": created_nodes,
        "links": links,
        "interface_sockets": interface_sockets,
        "keyframes": keyframes_inserted,
    }
    return mod, state


@pytest.mark.parametrize("blender_version", [(4, 2, 0), (4, 3, 0), (5, 0, 1)])
def test_blender_script_executes_under_fake_bpy_4x_and_5x(tmp_path, monkeypatch, blender_version):
    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"video")
    exr_first = tmp_path / "zdepth" / "frame_0001.exr"
    exr_first.parent.mkdir(parents=True, exist_ok=True)
    exr_first.write_bytes(b"exr")

    track = FocusTrack(
        [
            FocusKeyframe(0, 1.8, 1.4, easing="hold"),
            FocusKeyframe(48, 8.5, 2.8, easing="cubic"),
        ]
    )
    script_path = export_blender_script(
        tmp_path / "focuspull_blender_comp.py",
        video_path=dummy_vid,
        exr_first_frame=exr_first,
        track=track,
        focal_length_px=1200.0,
        width=1920,
        sensor_width_mm=24.89,
        aperture_shape="6-blade",
        max_blur_px=30.0,
    )
    src = script_path.read_text(encoding="utf-8")
    assert f"FocusPull v{__version__}" in src
    assert "v1.0.0" not in src

    fake_bpy, state = _make_fake_bpy(blender_version)
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    ns: dict = {"__name__": "__main__"}
    exec(compile(src, str(script_path), "exec"), ns)

    cam = state["cameras"][0]
    assert cam.sensor_width == pytest.approx(24.89)
    assert cam.lens == pytest.approx(round(1200.0 * 24.89 / 1920, 2))
    assert cam.dof.use_dof is True
    assert len(state["keyframes"]) == 4
    assert state["nodes"]["CompositorNodeDefocus"].bokeh == "HEXAGON"

    if blender_version >= (5, 0, 0):
        assert state["scene"].compositing_node_group is state["node_groups"][0]
        assert state["interface_sockets"] == [
            {"name": "Image", "in_out": "OUTPUT", "socket_type": "NodeSocketColor"}
        ]
        assert "NodeGroupOutput" in state["nodes"]
        assert "CompositorNodeComposite" not in state["nodes"]
    else:
        assert state["scene"].use_nodes is True
        assert "CompositorNodeComposite" in state["nodes"]
        assert "NodeGroupOutput" not in state["nodes"]
    assert len(state["links"]) == 3


def test_resolve_setting_hold_easing_sensor_width_and_blur_scale(tmp_path):
    exr_first = tmp_path / "zdepth" / "frame_0001.exr"
    exr_first.parent.mkdir(parents=True, exist_ok=True)
    exr_first.write_bytes(b"exr")

    track = FocusTrack(
        [
            FocusKeyframe(0, 1.5, 1.4, easing="hold"),
            FocusKeyframe(48, 6.0, 2.8, easing="cubic"),
            FocusKeyframe(72, 12.0, 4.0, easing="linear"),
        ]
    )
    out = export_resolve_setting(
        tmp_path / "FocusPull_ResolveFree.setting",
        exr_first_frame=exr_first,
        track=track,
        focal_length_px=1200.0,
        width=1920,
        sensor_width_mm=24.89,
        max_blur_px=28.0,
    )
    txt = out.read_text(encoding="utf-8")
    expected_f_m = (1200.0 * 24.89 / 1920) / 1000.0
    assert f"NumberIn4 = Input {{ Value = {expected_f_m:.6f} }}" in txt
    assert 'NumberIn5 = Input { Expression = "FocusPull_VariBlur.BlurSize" }' in txt
    assert "max(0.01, n5)" in txt
    assert "/ 28.00)" not in txt
    assert "[0] = { 1.5000, Flags = { StepOut = true } }" in txt
    assert "[48] = { 6.0000, Flags = { Linear = false, StepIn = true } }" in txt
    assert "[72] = { 12.0000, Flags = { Linear = true } }" in txt
    assert "[0] = { 1.400, Flags = { StepOut = true } }" in txt
    assert "[48] = { 2.800, Flags = { Linear = false, StepIn = true } }" in txt


def test_nvenc_to_sw_cmd_preserves_path_tokens():
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        "pipe:0",
        "-i",
        r"D:\clips\p5\h264_nvenc\-cq.mp4",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-cq",
        "18",
        "-pix_fmt",
        "yuv420p",
        r"D:\out\p5\h264_nvenc.mp4",
    ]
    sw_cmd, codec = _nvenc_to_sw_cmd(cmd, "h264_nvenc")
    assert codec == "libx264"
    assert sw_cmd[5] == r"D:\clips\p5\h264_nvenc\-cq.mp4"
    assert sw_cmd[-1] == r"D:\out\p5\h264_nvenc.mp4"
    assert sw_cmd[6:12] == ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]


def test_read_frame_at_with_nonzero_start_time(tmp_path):
    """Seeking past frame 30 on a stream with non-zero start_time must land on the requested frame."""
    ts_path = tmp_path / "offset.ts"
    n_frames = 54
    with av.open(str(ts_path), mode="w", format="mpegts") as container:
        stream = container.add_stream("mpeg2video", rate=24)
        stream.width = 160
        stream.height = 96
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            val = i * 4
            rgb = np.full((96, 160, 3), val, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.time_base = Fraction(1, 24)
            frame.pts = 24 * 5 + i
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    with av.open(str(ts_path)) as check_c:
        vs = check_c.streams.video[0]
        assert (vs.start_time or 0) > 0
        # Confirm muxed PTS spacing is 1/24s (not scaled by encoder/muxer mismatch).
        decoded = [f.pts for _, f in zip(range(2), check_c.decode(vs))]
        assert round((decoded[1] - decoded[0]) * float(vs.time_base) * 24.0) == 1

    target_idx = 42
    frame_rgb = read_frame_at(ts_path, target_idx)
    expected_val = target_idx * 4
    actual_val = float(np.median(frame_rgb))
    assert abs(actual_val - expected_val) <= 8.0, f"Expected ~{expected_val}, got {actual_val}"


def test_read_frame_at_handles_none_start_time(tmp_path, monkeypatch):
    """Ensure read_frame_at handles streams where start_time is None."""
    mp4_path = tmp_path / "normal.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = 160
        stream.height = 96
        stream.pix_fmt = "yuv420p"
        for i in range(42):
            rgb = np.full((96, 160, 3), i * 5, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    real_open = av.open

    class _NullStartStream:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "start_time":
                return None
            return getattr(self._inner, name)

    class _WrappedContainer:
        def __init__(self, inner):
            self._inner = inner
            self.streams = types.SimpleNamespace(video=[_NullStartStream(inner.streams.video[0])])

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def seek(self, offset, stream=None, **kwargs):
            raw = getattr(stream, "_inner", stream)
            return self._inner.seek(offset, stream=raw, **kwargs)

        def decode(self, stream):
            raw = getattr(stream, "_inner", stream)
            return self._inner.decode(raw)

    monkeypatch.setattr(av, "open", lambda *a, **kw: _WrappedContainer(real_open(*a, **kw)))
    rgb40 = read_frame_at(mp4_path, 38)
    assert abs(float(np.median(rgb40)) - 38 * 5) <= 8.0
