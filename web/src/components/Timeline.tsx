import React, { useEffect, useMemo, useRef, useState } from "react";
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
  const [size, setSize] = useState({ width: 960, height: 80 });
  const [zoom, setZoom] = useState(1);
  const [panStart, setPanStart] = useState(0); // normalized [0, 1 - 1/zoom]
  const [drag, setDrag] = useState<DragState | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      const w = Math.max(120, Math.round(el.clientWidth));
      const h = Math.max(60, Math.round(el.clientHeight));
      setSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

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

  const padTop = 10;
  const padBottom = 14;
  const padX = 12;
  const plotW = Math.max(10, size.width - padX * 2);
  const plotH = Math.max(10, size.height - padTop - padBottom);

  const frameToX = (frame: number) => padX + ((frame - viewStartFrame) / viewFrameSpan) * plotW;
  const depthToY = (dist: number) => {
    const t =
      (Math.log(Math.max(0.05, dist)) - Math.log(minD)) / Math.max(1e-4, Math.log(maxD) - Math.log(minD));
    return padTop + (1 - Math.max(0, Math.min(1, t))) * plotH;
  };
  const yToDepth = (yPx: number) => {
    const t = Math.max(0, Math.min(1, 1 - (yPx - padTop) / plotH));
    const logVal = Math.log(minD) + t * (Math.log(maxD) - Math.log(minD));
    return Math.max(0.05, Math.min(200, Math.exp(logVal)));
  };

  const pointerToCoords = (clientX: number, clientY: number) => {
    const el = wrapRef.current;
    if (!el) return { frame: currentFrame, focusM: 2.0 };
    const rect = el.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (clientX - rect.left - padX) / Math.max(1, rect.width - padX * 2)));
    const frame = Math.max(0, Math.min(maxIdx, Math.round(viewStartFrame + rx * viewFrameSpan)));
    const focusM = Number(yToDepth(clientY - rect.top).toFixed(2));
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

  const { pathD, areaD } = useMemo(() => {
    if (!curveFocus.length) return { pathD: "", areaD: "" };
    const first = Math.max(0, Math.floor(viewStartFrame));
    const last = Math.min(curveFocus.length - 1, Math.ceil(viewEndFrame));
    const step = Math.max(1, Math.floor((last - first) / 400));
    const pts: Array<[number, number]> = [];
    for (let i = first; i <= last; i += step) {
      pts.push([frameToX(i), depthToY(curveFocus[i])]);
    }
    if (last > first && (last - first) % step !== 0) {
      pts.push([frameToX(last), depthToY(curveFocus[last])]);
    }
    if (!pts.length) return { pathD: "", areaD: "" };
    const line = pts
      .map(([x, y], idx) => `${idx === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`)
      .join(" ");
    const firstX = pts[0][0].toFixed(1);
    const lastX = pts[pts.length - 1][0].toFixed(1);
    const baseY = size.height.toFixed(1);
    return {
      pathD: line,
      areaD: `${line} L ${lastX} ${baseY} L ${firstX} ${baseY} Z`,
    };
  }, [curveFocus, viewStartFrame, viewEndFrame, minD, maxD, size.width, size.height]);

  const tickFrames = useMemo(() => {
    const count = Math.max(2, Math.min(10, Math.floor(size.width / 110)));
    const rawStep = viewFrameSpan / count;
    const nice = [1, 2, 5, 10, 15, 24, 30, 50, 60, 100, 120, 240, 500].find((s) => s >= rawStep) ?? Math.ceil(rawStep);
    const start = Math.ceil(viewStartFrame / nice) * nice;
    const ticks: number[] = [];
    for (let f = start; f <= viewEndFrame; f += nice) {
      ticks.push(f);
    }
    return ticks;
  }, [viewStartFrame, viewEndFrame, viewFrameSpan, size.width]);

  const tcSec = currentFrame / Math.max(1, fps);
  const mm = String(Math.floor(tcSec / 60)).padStart(2, "0");
  const ss = String(Math.floor(tcSec % 60)).padStart(2, "0");
  const ff = String(Math.floor(currentFrame % Math.max(1, Math.round(fps)))).padStart(2, "0");
  const playheadX = frameToX(currentFrame);

  return (
    <div className="timeline-dock" aria-label="Focus keyframe timeline">
      <div className="timeline-controls">
        <div className="transport-group">
          <button type="button" className="bar-btn bar-btn-icon-text" onClick={() => onStep(-1)} title="Previous frame (Left Arrow)">
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path d="M4 3.5v9M12.25 3.75L6.5 8l5.75 4.25V3.75z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
            </svg>
            -1f
          </button>
          <button
            type="button"
            className="bar-btn bar-btn-primary bar-btn-icon-text"
            onClick={onTogglePlay}
            title="Play / Pause (Space)"
          >
            {playing ? (
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <rect x="4" y="3" width="3" height="10" rx="0.75" fill="currentColor" />
                <rect x="9" y="3" width="3" height="10" rx="0.75" fill="currentColor" />
              </svg>
            ) : (
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M4.5 3.25L12.5 8l-8 4.75V3.25z" fill="currentColor" />
              </svg>
            )}
            {playing ? "Pause" : "Play"}
          </button>
          <button type="button" className="bar-btn bar-btn-icon-text" onClick={() => onStep(1)} title="Next frame (Right Arrow)">
            +1f
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path d="M12 3.5v9M3.75 3.75L9.5 8l-5.75 4.25V3.75z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
            </svg>
          </button>
          <span className="timeline-tc mono">
            <strong>F{String(currentFrame).padStart(4, "0")}</strong>
            <span className="timeline-tc-sep">/</span>
            <span>{totalFrames - 1}</span>
            <span className="timeline-tc-dot">·</span>
            <span>
              {mm}:{ss}:{ff}
            </span>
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
              aria-label="Zoom out timeline"
            >
              -
            </button>
            <button
              type="button"
              className="seg-opt mono"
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
              aria-label="Zoom in timeline"
            >
              +
            </button>
          </div>
          <button
            type="button"
            className="bar-btn bar-btn-icon-text"
            data-testid="auto-track-btn"
            disabled={!canTrack || tracking}
            title="Auto-track the clicked subject across all frames via bidirectional optical flow"
            onClick={onAutoTrack}
          >
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <circle cx="8" cy="8" r="4.5" stroke="currentColor" strokeWidth="1.5" />
              <path d="M8 1.5v2.25M8 12.25v2.25M1.5 8h2.25M12.25 8h2.25" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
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
        onPointerCancel={() => setDrag(null)}
      >
        <svg className="timeline-svg" viewBox={`0 0 ${size.width} ${size.height}`} aria-hidden="true">
          <defs>
            <linearGradient id="fp-curve-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.20" />
              <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {[0.25, 0.5, 0.75].map((t) => (
            <line
              key={t}
              x1={0}
              y1={(t * size.height).toFixed(1)}
              x2={size.width}
              y2={(t * size.height).toFixed(1)}
              stroke="var(--border)"
              strokeWidth="1"
            />
          ))}

          {tickFrames.map((f) => {
            const tx = frameToX(f);
            const showLabel = tx < size.width - 56;
            return (
              <g key={f}>
                <line x1={tx.toFixed(1)} y1={0} x2={tx.toFixed(1)} y2={size.height} stroke="var(--border)" strokeWidth="1" />
                {showLabel && (
                  <text
                    x={(tx + 4).toFixed(1)}
                    y={size.height - 4}
                    fill="var(--ink-3)"
                    fontSize="9.5"
                    fontFamily="var(--font-mono)"
                  >
                    F{f}
                  </text>
                )}
              </g>
            );
          })}

          <text
            x={size.width - 6}
            y={12}
            textAnchor="end"
            fill="var(--ink-3)"
            fontSize="9.5"
            fontFamily="var(--font-mono)"
          >
            {maxD.toFixed(1)} m
          </text>
          <text
            x={size.width - 6}
            y={size.height - 4}
            textAnchor="end"
            fill="var(--ink-3)"
            fontSize="9.5"
            fontFamily="var(--font-mono)"
          >
            {minD.toFixed(1)} m
          </text>

          {areaD && <path d={areaD} fill="url(#fp-curve-fill)" />}
          {pathD && <path d={pathD} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />}

          <line
            x1={playheadX.toFixed(1)}
            y1="0"
            x2={playheadX.toFixed(1)}
            y2={size.height}
            stroke="var(--ink)"
            strokeWidth="1.5"
          />
          <polygon
            points={`${(playheadX - 4.5).toFixed(1)},0 ${(playheadX + 4.5).toFixed(1)},0 ${playheadX.toFixed(1)},6`}
            fill="var(--ink)"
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
            const r = active ? 6 : 4.5;
            const fill = active ? "var(--accent)" : "var(--surface)";
            const stroke = "var(--accent)";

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
                {kf.easing === "hold" ? (
                  <polygon
                    points={`${cx},${cy - r - 1} ${cx + r + 1},${cy} ${cx},${cy + r + 1} ${cx - r - 1},${cy}`}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth="1.8"
                    style={{ pointerEvents: "none" }}
                  />
                ) : kf.easing === "linear" ? (
                  <rect
                    x={cx - r + 0.5}
                    y={cy - r + 0.5}
                    width={(r - 0.5) * 2}
                    height={(r - 0.5) * 2}
                    rx="1"
                    fill={fill}
                    stroke={stroke}
                    strokeWidth="1.8"
                    style={{ pointerEvents: "none" }}
                  />
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth="2"
                    style={{ pointerEvents: "none" }}
                  />
                )}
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
