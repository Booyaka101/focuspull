import React, { useMemo, useRef, useState } from "react";
import type { FocusKeyframe } from "../api";

interface TimelineProps {
  totalFrames: number;
  fps: number;
  currentFrame: number;
  playing: boolean;
  keyframes: FocusKeyframe[];
  curveFocus: number[];
  canTrack: boolean;
  tracking: boolean;
  onSeek: (frame: number) => void;
  onTogglePlay: () => void;
  onStep: (delta: number) => void;
  onAddKeyframe: () => void;
  onMoveKeyframe: (origFrame: number, nextFrame: number, nextFocusM: number) => void;
  onAutoTrack: () => void;
}

interface DragState {
  origFrame: number;
  frame: number;
  focusM: number;
}

export const Timeline: React.FC<TimelineProps> = ({
  totalFrames,
  fps,
  currentFrame,
  playing,
  keyframes,
  curveFocus,
  canTrack,
  tracking,
  onSeek,
  onTogglePlay,
  onStep,
  onAddKeyframe,
  onMoveKeyframe,
  onAutoTrack,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [panStart, setPanStart] = useState(0); // normalized [0, 1 - 1/zoom]
  const [drag, setDrag] = useState<DragState | null>(null);

  const maxIdx = Math.max(1, totalFrames - 1);
  const visibleSpan = 1 / zoom;
  const clampedPan = Math.max(0, Math.min(1 - visibleSpan, panStart));
  const viewStartFrame = clampedPan * maxIdx;
  const viewEndFrame = (clampedPan + visibleSpan) * maxIdx;
  const viewFrameSpan = Math.max(1, viewEndFrame - viewStartFrame);

  const { minD, maxD } = useMemo(() => {
    const vals = [...curveFocus, ...keyframes.map((k) => k.focus_m)];
    const lo = Math.max(0.05, Math.min(...(vals.length ? vals : [0.5])) * 0.75);
    const hi = Math.max(lo + 1.5, Math.max(...(vals.length ? vals : [12.0])) * 1.25);
    return { minD: lo, maxD: hi };
  }, [curveFocus, keyframes]);

  const frameToX = (frame: number) => ((frame - viewStartFrame) / viewFrameSpan) * 1000;
  const depthToY = (dist: number) => {
    const t =
      (Math.log(Math.max(0.05, dist)) - Math.log(minD)) / Math.max(1e-4, Math.log(maxD) - Math.log(minD));
    return 88 - Math.max(0, Math.min(1, t)) * 74;
  };
  const yToDepth = (ySvg: number) => {
    const t = Math.max(0, Math.min(1, (88 - ySvg) / 74));
    const logVal = Math.log(minD) + t * (Math.log(maxD) - Math.log(minD));
    return Math.max(0.05, Math.min(200, Math.exp(logVal)));
  };

  const pointerToCoords = (clientX: number, clientY: number) => {
    const el = wrapRef.current;
    if (!el) return { frame: currentFrame, focusM: 2.0 };
    const rect = el.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    const frame = Math.max(0, Math.min(maxIdx, Math.round(viewStartFrame + rx * viewFrameSpan)));
    const focusM = Number(yToDepth(ry * 100).toFixed(2));
    return { frame, focusM };
  };

  const applyZoom = (nextZoom: number, anchorRatio = 0.5) => {
    const z = Math.max(1, Math.min(16, Number(nextZoom.toFixed(2))));
    const oldSpan = 1 / zoom;
    const newSpan = 1 / z;
    const anchorGlobal = clampedPan + anchorRatio * oldSpan;
    const nextPan = Math.max(0, Math.min(1 - newSpan, anchorGlobal - anchorRatio * newSpan));
    setZoom(z);
    setPanStart(nextPan);
  };

  const pathD = useMemo(() => {
    if (!curveFocus.length) return "";
    const first = Math.max(0, Math.floor(viewStartFrame));
    const last = Math.min(curveFocus.length - 1, Math.ceil(viewEndFrame));
    const step = Math.max(1, Math.floor((last - first) / 400));
    const segs: string[] = [];
    for (let i = first; i <= last; i += step) {
      segs.push(`${segs.length === 0 ? "M" : "L"} ${frameToX(i).toFixed(1)} ${depthToY(curveFocus[i]).toFixed(1)}`);
    }
    if (last > first && (last - first) % step !== 0) {
      segs.push(`L ${frameToX(last).toFixed(1)} ${depthToY(curveFocus[last]).toFixed(1)}`);
    }
    return segs.join(" ");
  }, [curveFocus, viewStartFrame, viewEndFrame, minD, maxD]);

  const tcSec = currentFrame / Math.max(1, fps);
  const mm = String(Math.floor(tcSec / 60)).padStart(2, "0");
  const ss = String(Math.floor(tcSec % 60)).padStart(2, "0");
  const ff = String(Math.floor(currentFrame % Math.max(1, Math.round(fps)))).padStart(2, "0");

  return (
    <div className="timeline-dock" aria-label="Focus keyframe timeline">
      <div className="timeline-controls">
        <div className="transport-group">
          <button type="button" className="bar-btn" onClick={() => onStep(-1)} title="Previous frame (Left Arrow)">
            -1f
          </button>
          <button type="button" className="bar-btn bar-btn-primary" onClick={onTogglePlay} title="Play / Pause (Space)">
            {playing ? "Pause" : "Play"}
          </button>
          <button type="button" className="bar-btn" onClick={() => onStep(1)} title="Next frame (Right Arrow)">
            +1f
          </button>
          <span className="mono" style={{ fontSize: "11.5px", color: "var(--ink-2)", marginLeft: "6px" }}>
            F{String(currentFrame).padStart(4, "0")} / {totalFrames - 1} · {mm}:{ss}:{ff}
          </span>
        </div>

        <div className="transport-group">
          <div className="seg-bar seg-bar-compact" role="group" aria-label="Timeline zoom">
            <button
              type="button"
              className="seg-opt"
              data-testid="timeline-zoom-out"
              disabled={zoom <= 1}
              onClick={() => applyZoom(zoom / 2)}
            >
              -
            </button>
            <button
              type="button"
              className="seg-opt"
              data-testid="timeline-zoom-label"
              onClick={() => applyZoom(1)}
              title="Reset zoom to fit clip"
            >
              {zoom.toFixed(0)}x
            </button>
            <button
              type="button"
              className="seg-opt"
              data-testid="timeline-zoom-in"
              disabled={zoom >= 16}
              onClick={() => applyZoom(zoom * 2)}
            >
              +
            </button>
          </div>
          <button
            type="button"
            className="bar-btn"
            data-testid="auto-track-btn"
            disabled={!canTrack || tracking}
            title="Auto-track the clicked subject across all frames via bidirectional optical flow"
            onClick={onAutoTrack}
          >
            {tracking ? "Tracking..." : "Auto-Track Subject"}
          </button>
          <button type="button" className="bar-btn" onClick={onAddKeyframe} data-testid="add-keyframe-btn">
            + Keyframe at F{currentFrame}
          </button>
        </div>
      </div>

      <div
        ref={wrapRef}
        className="timeline-svg-wrap"
        data-testid="timeline-scrubber"
        onWheel={(e) => {
          e.preventDefault();
          const rect = wrapRef.current?.getBoundingClientRect();
          const ratio = rect ? (e.clientX - rect.left) / Math.max(1, rect.width) : 0.5;
          applyZoom(e.deltaY < 0 ? zoom * 1.5 : zoom / 1.5, ratio);
        }}
        onPointerDown={(e) => {
          if ((e.target as HTMLElement).dataset.kfHandle) return;
          const { frame } = pointerToCoords(e.clientX, e.clientY);
          onSeek(frame);
        }}
        onPointerMove={(e) => {
          if (!drag) return;
          const { frame, focusM } = pointerToCoords(e.clientX, e.clientY);
          setDrag({ ...drag, frame, focusM });
          onSeek(frame);
        }}
        onPointerUp={() => {
          if (!drag) return;
          const finalDrag = drag;
          setDrag(null);
          onMoveKeyframe(finalDrag.origFrame, finalDrag.frame, finalDrag.focusM);
        }}
      >
        <svg className="timeline-svg" viewBox="0 0 1000 100" preserveAspectRatio="none">
          <line x1="0" y1="25" x2="1000" y2="25" stroke="var(--border)" strokeWidth="1" />
          <line x1="0" y1="50" x2="1000" y2="50" stroke="var(--border)" strokeWidth="1" />
          <line x1="0" y1="75" x2="1000" y2="75" stroke="var(--border)" strokeWidth="1" />
          {pathD && (
            <path d={pathD} fill="none" stroke="var(--accent)" strokeWidth="2.2" vectorEffect="non-scaling-stroke" />
          )}
          <line
            x1={frameToX(currentFrame).toFixed(1)}
            y1="0"
            x2={frameToX(currentFrame).toFixed(1)}
            y2="100"
            stroke="var(--ink)"
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
          />
          {keyframes.map((kf) => {
            const isDragging = drag?.origFrame === kf.frame;
            const drawFrame = isDragging ? drag.frame : kf.frame;
            const drawFocus = isDragging ? drag.focusM : kf.focus_m;
            if (drawFrame < viewStartFrame - viewFrameSpan * 0.05 || drawFrame > viewEndFrame + viewFrameSpan * 0.05) {
              return null;
            }
            const cx = frameToX(drawFrame);
            const cy = depthToY(drawFocus);
            const active = drawFrame === currentFrame || isDragging;
            return (
              <g key={kf.frame}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={12}
                  fill="transparent"
                  style={{ cursor: "grab" }}
                  data-kf-handle="1"
                  data-testid={`kf-handle-${kf.frame}`}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    (e.currentTarget as SVGCircleElement).setPointerCapture(e.pointerId);
                    setDrag({ origFrame: kf.frame, frame: kf.frame, focusM: kf.focus_m });
                  }}
                />
                <circle
                  cx={cx}
                  cy={cy}
                  r={active ? 6.5 : 4.8}
                  fill={active ? "var(--accent)" : "var(--surface)"}
                  stroke="var(--accent)"
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                  style={{ pointerEvents: "none" }}
                />
              </g>
            );
          })}
        </svg>

        {drag && (
          <div className="timeline-drag-hud" data-testid="timeline-drag-hud">
            F{drag.frame} · {drag.focusM.toFixed(2)} m
          </div>
        )}
      </div>

      {zoom > 1 && (
        <div className="timeline-pan-row">
          <span className="mono" style={{ fontSize: "10.5px", color: "var(--ink-3)" }}>
            F{Math.round(viewStartFrame)}..F{Math.round(viewEndFrame)}
          </span>
          <input
            type="range"
            className="studio-range"
            aria-label="Pan zoomed timeline"
            min={0}
            max={Math.max(0.001, 1 - visibleSpan)}
            step={0.005}
            value={clampedPan}
            onChange={(e) => setPanStart(Number(e.target.value))}
          />
        </div>
      )}
    </div>
  );
};
