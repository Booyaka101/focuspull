"""Focus-distance and f-stop keyframe track with smooth cubic easing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.interpolate import PchipInterpolator

EasingMode = Literal["cubic", "linear", "hold"]

MIN_FOCUS_M = 0.05
MAX_FOCUS_M = 200.0
MIN_FSTOP = 1.2
MAX_FSTOP = 16.0


@dataclass(frozen=True)
class FocusKeyframe:
    frame: int
    focus_m: float
    fstop: float = 2.0
    easing: EasingMode = "cubic"
    pick_x: float | None = None
    pick_y: float | None = None

    def __post_init__(self) -> None:
        if self.frame < 0:
            raise ValueError(f"Keyframe frame must be >= 0, got {self.frame}")
        if self.easing not in ("cubic", "linear", "hold"):
            raise ValueError(f"Invalid easing '{self.easing}'; expected cubic, linear, or hold.")

    def clamped(self) -> FocusKeyframe:
        return FocusKeyframe(
            frame=int(self.frame),
            focus_m=float(np.clip(self.focus_m, MIN_FOCUS_M, MAX_FOCUS_M)),
            fstop=float(np.clip(self.fstop, MIN_FSTOP, MAX_FSTOP)),
            easing=self.easing,
            pick_x=self.pick_x,
            pick_y=self.pick_y,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> FocusKeyframe:
        return cls(
            frame=int(data["frame"]),
            focus_m=float(data["focus_m"]),
            fstop=float(data.get("fstop", 2.0)),
            easing=data.get("easing", "cubic"),
            pick_x=data.get("pick_x"),
            pick_y=data.get("pick_y"),
        ).clamped()


class FocusTrack:
    """Evaluates focus distance (meters) and aperture (f-stop) at any frame index."""

    def __init__(self, keyframes: list[FocusKeyframe]) -> None:
        if not keyframes:
            raise ValueError("FocusTrack requires at least one keyframe.")
        # Deduplicate by frame (last write wins) and keep strictly sorted.
        by_frame: dict[int, FocusKeyframe] = {}
        for kf in keyframes:
            clean = kf.clamped()
            by_frame[clean.frame] = clean
        self.keyframes: list[FocusKeyframe] = [by_frame[k] for k in sorted(by_frame)]
        self._frames = np.array([k.frame for k in self.keyframes], dtype=np.float64)
        self._focus = np.array([k.focus_m for k in self.keyframes], dtype=np.float64)
        self._fstop = np.array([k.fstop for k in self.keyframes], dtype=np.float64)

        self._pchip_focus = (
            PchipInterpolator(self._frames, self._focus) if len(self.keyframes) >= 3 else None
        )
        self._pchip_fstop = (
            PchipInterpolator(self._frames, self._fstop) if len(self.keyframes) >= 3 else None
        )

    def evaluate(self, frame: float) -> tuple[float, float]:
        """Return ``(focus_m, fstop)`` at ``frame`` using cubic easing without overshoot."""
        if len(self.keyframes) == 1 or frame <= self._frames[0]:
            k0 = self.keyframes[0]
            return k0.focus_m, k0.fstop
        if frame >= self._frames[-1]:
            kn = self.keyframes[-1]
            return kn.focus_m, kn.fstop

        idx = int(np.searchsorted(self._frames, frame, side="right")) - 1
        k0 = self.keyframes[idx]
        k1 = self.keyframes[idx + 1]
        if k0.easing == "hold":
            return k0.focus_m, k0.fstop

        span = float(k1.frame - k0.frame)
        t = (float(frame) - k0.frame) / span if span > 0 else 0.0
        if k0.easing == "linear":
            focus_m = k0.focus_m + (k1.focus_m - k0.focus_m) * t
            fstop = k0.fstop + (k1.fstop - k0.fstop) * t
        elif self._pchip_focus is not None and self._pchip_fstop is not None:
            focus_m = float(self._pchip_focus(frame))
            fstop = float(self._pchip_fstop(frame))
        else:
            # Smoothstep cubic Hermite ease-in/ease-out for 2-keyframe rack pulls.
            s = t * t * (3.0 - 2.0 * t)
            focus_m = k0.focus_m + (k1.focus_m - k0.focus_m) * s
            fstop = k0.fstop + (k1.fstop - k0.fstop) * s

        return (
            float(np.clip(focus_m, MIN_FOCUS_M, MAX_FOCUS_M)),
            float(np.clip(fstop, MIN_FSTOP, MAX_FSTOP)),
        )

    def sample_range(self, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``(focus_m[N], fstop[N])`` arrays for ``0..num_frames-1``."""
        focus_arr = np.empty(num_frames, dtype=np.float32)
        fstop_arr = np.empty(num_frames, dtype=np.float32)
        for i in range(num_frames):
            fm, fs = self.evaluate(i)
            focus_arr[i] = fm
            fstop_arr[i] = fs
        return focus_arr, fstop_arr

    def to_list(self) -> list[dict]:
        return [k.to_dict() for k in self.keyframes]

    def to_json(self) -> str:
        return json.dumps(self.to_list(), indent=2)

    @classmethod
    def from_list(cls, items: list[dict]) -> FocusTrack:
        return cls([FocusKeyframe.from_dict(x) for x in items])

    @classmethod
    def from_json_file(cls, path: str | Path) -> FocusTrack:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "keyframes" in raw:
            raw = raw["keyframes"]
        if not isinstance(raw, list):
            raise ValueError(f"Expected JSON list of keyframes in '{path}'.")
        return cls.from_list(raw)


def parse_cli_keyframes(spec: str, default_fstop: float = 2.0) -> FocusTrack:
    """Parse CLI keyframe specs: JSON path or 'frame:focus_m[:fstop[:easing]],...'."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Keyframe specification cannot be empty.")
    maybe_path = Path(cleaned)
    if cleaned.endswith(".json") or maybe_path.is_file():
        if not maybe_path.exists():
            raise FileNotFoundError(f"Keyframes file not found: {maybe_path}")
        return FocusTrack.from_json_file(maybe_path)

    keyframes: list[FocusKeyframe] = []
    for token in cleaned.split(","):
        part = token.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) < 2 or len(fields) > 4:
            raise ValueError(
                f"Invalid keyframe '{part}'. Use 'frame:focus_m[:fstop[:easing]]' "
                f"(example: '0:1.45:1.4,72:11.80:1.4')."
            )
        frame = int(fields[0])
        focus_m = float(fields[1])
        fstop = float(fields[2]) if len(fields) >= 3 and fields[2] else default_fstop
        easing = fields[3] if len(fields) == 4 and fields[3] else "cubic"
        keyframes.append(FocusKeyframe(frame=frame, focus_m=focus_m, fstop=fstop, easing=easing))
    return FocusTrack(keyframes)
