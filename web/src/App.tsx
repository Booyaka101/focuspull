import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  SENSOR_PRESETS,
  watchJob,
  type ApertureShape,
  type BackendSpec,
  type ColorSpace,
  type DoctorReport,
  type FocusKeyframe,
  type JobStatus,
  type OverlayMode,
  type ProjectSummary,
} from "./api";
import { ConsentModal, ExportModal } from "./components/Modals";
import { Timeline } from "./components/Timeline";

function readStoredTheme(): "light" | "dark" {
  try {
    const saved = window.localStorage.getItem("booyaka:theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage errors.
  }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

const CloseIcon: React.FC<{ size?: number }> = ({ size = 12 }) => (
  <svg width={size} height={size} viewBox="0 0 12 12" fill="none" aria-hidden="true">
    <path d="M2.25 2.25L9.75 9.75M9.75 2.25L2.25 9.75" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
  </svg>
);

const OVERLAY_MODES: OverlayMode[] = ["bokeh", "original", "depth", "peaking", "split"];

export const App: React.FC = () => {
  const [theme, setTheme] = useState<"light" | "dark">(readStoredTheme);
  const [doctor, setDoctor] = useState<DoctorReport | null>(null);
  const [project, setProject] = useState<ProjectSummary | null>(null);
  const [inputMode, setInputMode] = useState<"drop" | "path">("path");
  const [pathInput, setPathInput] = useState("");
  const [selectedBackend, setSelectedBackend] = useState("vda-metric-small");
  const [precision, setPrecision] = useState<"bf16" | "fp16" | "fp32">("bf16");
  const [normalizeVfr, setNormalizeVfr] = useState(true);

  const [currentFrame, setCurrentFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [keyframes, setKeyframes] = useState<FocusKeyframe[]>([{ frame: 0, focus_m: 2.5, fstop: 2.0, easing: "cubic" }]);
  const [curveFocus, setCurveFocus] = useState<number[]>([2.5]);
  const [curveFstop, setCurveFstop] = useState<number[]>([2.0]);

  const [focusM, setFocusM] = useState(2.5);
  const [fstop, setFstop] = useState(2.0);
  const [aperture, setAperture] = useState<ApertureShape>("circular");
  const [sensorWidthMm, setSensorWidthMm] = useState(36.0);
  const [colorSpace, setColorSpace] = useState<ColorSpace>("srgb");
  const [edgeRefine, setEdgeRefine] = useState(false);
  const [maxBlur, setMaxBlur] = useState(36);
  const [highlightGain, setHighlightGain] = useState(1.6);
  const [overlay, setOverlay] = useState<OverlayMode>("bokeh");
  const [split, setSplit] = useState(0.5);
  const [previewNonce, setPreviewNonce] = useState(0);

  const [reticle, setReticle] = useState<{
    xPct: number;
    yPct: number;
    px: number;
    py: number;
    depthM: number;
    frame: number;
  } | null>(null);
  const [tracking, setTracking] = useState(false);
  const [trackNotice, setTrackNotice] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [exportResult, setExportResult] = useState<Record<string, unknown> | null>(null);

  const [envOpen, setEnvOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [consentBackend, setConsentBackend] = useState<BackendSpec | null>(null);
  const [engineOpen, setEngineOpen] = useState(true);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const jobCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    const onScheme = (ev: MediaQueryListEvent) => {
      try {
        if (window.localStorage.getItem("booyaka:theme")) return;
      } catch {
        // Ignore storage errors.
      }
      setTheme(ev.matches ? "dark" : "light");
    };
    mq?.addEventListener?.("change", onScheme);

    const onMessage = (ev: MessageEvent) => {
      if (ev.origin !== window.location.origin) return;
      const data = ev.data as { type?: string; theme?: string } | null;
      if (data?.type === "booyaka:theme" && (data.theme === "light" || data.theme === "dark")) {
        setTheme(data.theme);
      }
    };
    window.addEventListener("message", onMessage);
    return () => {
      mq?.removeEventListener?.("change", onScheme);
      window.removeEventListener("message", onMessage);
    };
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next = prev === "dark" ? "light" : "dark";
      try {
        window.localStorage.setItem("booyaka:theme", next);
      } catch {
        // Ignore storage errors.
      }
      return next;
    });
  }, []);

  const refreshKeyframes = useCallback(async () => {
    const res = await api.getKeyframes();
    setKeyframes(res.keyframes);
    setCurveFocus(res.curve.focus_m);
    setCurveFstop(res.curve.fstop);
    if (res.curve.focus_m.length > 0) {
      const idx = Math.min(currentFrame, res.curve.focus_m.length - 1);
      setFocusM(res.curve.focus_m[idx]);
      setFstop(res.curve.fstop[idx]);
    }
  }, [currentFrame]);

  useEffect(() => {
    void (async () => {
      try {
        const [doc, proj] = await Promise.all([api.doctor(), api.project()]);
        setDoctor(doc);
        setProject(proj);
        if (proj.loaded && proj.video) {
          setPathInput(proj.video.path);
          setSelectedBackend(proj.backend);
          setEngineOpen(!proj.depth_ready);
          const kf = await api.getKeyframes();
          setKeyframes(kf.keyframes);
          setCurveFocus(kf.curve.focus_m);
          setCurveFstop(kf.curve.fstop);
          if (kf.curve.focus_m.length > 0) {
            setFocusM(kf.curve.focus_m[0]);
            setFstop(kf.curve.fstop[0]);
          }
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      jobCleanupRef.current?.();
    };
  }, []);

  const selectedBackendSpec = useMemo(
    () => doctor?.backends.find((b) => b.id === selectedBackend) ?? null,
    [doctor, selectedBackend],
  );

  // Sync live focus/fstop slider readouts when scrubbing along the interpolated spline.
  const handleSeek = useCallback(
    (frame: number) => {
      const total = project?.video?.frame_count ?? 1;
      const clamped = Math.max(0, Math.min(total - 1, frame));
      setCurrentFrame(clamped);
      if (curveFocus[clamped] !== undefined) {
        setFocusM(curveFocus[clamped]);
      }
      if (curveFstop[clamped] !== undefined) {
        setFstop(curveFstop[clamped]);
      }
    },
    [project, curveFocus, curveFstop],
  );

  useEffect(() => {
    if (!playing || !project?.video) return;
    const total = project.video.frame_count;
    const intervalMs = Math.max(80, Math.round(1000 / Math.min(12, project.video.fps || 24)));
    const timer = window.setInterval(() => {
      setCurrentFrame((prev) => {
        const next = prev + 1 >= total ? 0 : prev + 1;
        if (curveFocus[next] !== undefined) setFocusM(curveFocus[next]);
        if (curveFstop[next] !== undefined) setFstop(curveFstop[next]);
        return next;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [playing, project, curveFocus, curveFstop]);

  const handleLoadPath = async () => {
    if (!pathInput.trim()) return;
    setErrorMsg(null);
    setExportResult(null);
    setReticle(null);
    try {
      const proj = await api.loadProject(pathInput.trim(), selectedBackend);
      setProject(proj);
      setCurrentFrame(0);
      await refreshKeyframes();
      setPreviewNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleFileUpload = async (file: File) => {
    setErrorMsg(null);
    setExportResult(null);
    setReticle(null);
    try {
      const proj = await api.uploadProject(file, selectedBackend);
      setProject(proj);
      if (proj.video) setPathInput(proj.video.path);
      setCurrentFrame(0);
      await refreshKeyframes();
      setPreviewNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const launchDepthJob = useCallback(
    async (acceptCcByNc = false, acceptAppleAmlr = false, force = false) => {
      if (!project?.loaded) return;
      if (selectedBackendSpec?.requires_consent === "cc-by-nc" && !acceptCcByNc) {
        setConsentBackend(selectedBackendSpec);
        return;
      }
      if (selectedBackendSpec?.requires_consent === "apple-amlr" && !acceptAppleAmlr) {
        setConsentBackend(selectedBackendSpec);
        return;
      }
      setErrorMsg(null);
      try {
        const { job } = await api.runDepth({
          backend: selectedBackend,
          dtype: "float32",
          precision,
          normalize_vfr: normalizeVfr,
          force,
          accept_cc_by_nc: acceptCcByNc,
          accept_apple_amlr: acceptAppleAmlr,
        });
        setActiveJob(job);
        jobCleanupRef.current?.();
        jobCleanupRef.current = watchJob(job.id, async (updated) => {
          setActiveJob(updated);
          if (updated.status === "done") {
            const proj = await api.project();
            setProject(proj);
            setEngineOpen(!proj.depth_ready);
            const kf = await api.getKeyframes();
            setKeyframes(kf.keyframes);
            setCurveFocus(kf.curve.focus_m);
            setCurveFstop(kf.curve.fstop);
            if (kf.curve.focus_m[currentFrame] !== undefined) {
              setFocusM(kf.curve.focus_m[currentFrame]);
              setFstop(kf.curve.fstop[currentFrame]);
            }
            setPreviewNonce((n) => n + 1);
          } else if (updated.status === "error") {
            setErrorMsg(updated.error || updated.message);
          }
        });
      } catch (err) {
        const e = err as Error & { status?: number; detail?: { code?: string } };
        if (e.status === 403 && e.detail?.code === "consent_required" && selectedBackendSpec) {
          setConsentBackend(selectedBackendSpec);
          return;
        }
        setErrorMsg(e.message);
      }
    },
    [project, selectedBackend, precision, normalizeVfr, selectedBackendSpec, currentFrame],
  );

  const upsertKeyframe = useCallback(
    async (frame: number, nextFocusM: number, nextFstop: number, pickX?: number, pickY?: number) => {
      const existing = keyframes.find((k) => k.frame === frame);
      const filtered = keyframes.filter((k) => k.frame !== frame);
      const nextList: FocusKeyframe[] = [
        ...filtered,
        {
          frame,
          focus_m: Number(nextFocusM.toFixed(3)),
          fstop: Number(nextFstop.toFixed(2)),
          easing: existing?.easing ?? "cubic",
          pick_x: pickX ?? existing?.pick_x ?? null,
          pick_y: pickY ?? existing?.pick_y ?? null,
        },
      ].sort((a, b) => a.frame - b.frame);
      const res = await api.putKeyframes(nextList);
      setKeyframes(res.keyframes);
      setCurveFocus(res.curve.focus_m);
      setCurveFstop(res.curve.fstop);
      setFocusM(nextFocusM);
      setFstop(nextFstop);
      setPreviewNonce((n) => n + 1);
    },
    [keyframes],
  );

  const handleCycleEasing = async (frame: number) => {
    const order = ["cubic", "linear", "hold"] as const;
    const nextList = keyframes.map((k) => {
      if (k.frame !== frame) return k;
      const nextEase = order[(order.indexOf(k.easing) + 1) % order.length];
      return { ...k, easing: nextEase };
    });
    const res = await api.putKeyframes(nextList);
    setKeyframes(res.keyframes);
    setCurveFocus(res.curve.focus_m);
    setCurveFstop(res.curve.fstop);
    setPreviewNonce((n) => n + 1);
  };

  const handleDeleteKeyframe = async (frame: number) => {
    if (keyframes.length <= 1) return;
    const nextList = keyframes.filter((k) => k.frame !== frame);
    const res = await api.putKeyframes(nextList);
    setKeyframes(res.keyframes);
    setCurveFocus(res.curve.focus_m);
    setCurveFstop(res.curve.fstop);
    if (res.curve.focus_m[currentFrame] !== undefined) {
      setFocusM(res.curve.focus_m[currentFrame]);
      setFstop(res.curve.fstop[currentFrame]);
    }
    setPreviewNonce((n) => n + 1);
  };

  const handleCanvasClick = async (e: React.MouseEvent<HTMLImageElement>) => {
    if (!project?.depth_ready || !project.video || !imgRef.current) return;
    const rect = imgRef.current.getBoundingClientRect();
    const normX = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const normY = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const px = Math.round(normX * (project.video.width - 1));
    const py = Math.round(normY * (project.video.height - 1));
    setErrorMsg(null);
    try {
      const probe = await api.probeFrame(currentFrame, px, py);
      setReticle({ xPct: normX * 100, yPct: normY * 100, px, py, depthM: probe.depth_m, frame: currentFrame });
      setTrackNotice(null);
      await upsertKeyframe(currentFrame, probe.depth_m, fstop, normX, normY);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleMoveKeyframe = useCallback(
    async (origFrame: number, nextFrame: number, nextFocusM: number) => {
      const existing = keyframes.find((k) => k.frame === origFrame);
      if (!existing) return;
      const filtered = keyframes.filter((k) => k.frame !== origFrame && k.frame !== nextFrame);
      const nextList: FocusKeyframe[] = [
        ...filtered,
        {
          ...existing,
          frame: nextFrame,
          focus_m: Number(nextFocusM.toFixed(3)),
        },
      ].sort((a, b) => a.frame - b.frame);
      const res = await api.putKeyframes(nextList);
      setKeyframes(res.keyframes);
      setCurveFocus(res.curve.focus_m);
      setCurveFstop(res.curve.fstop);
      setCurrentFrame(nextFrame);
      setFocusM(nextFocusM);
      setPreviewNonce((n) => n + 1);
    },
    [keyframes],
  );

  const handleAutoTrack = async () => {
    if (!project?.depth_ready || !reticle) return;
    setTracking(true);
    setErrorMsg(null);
    setTrackNotice(null);
    try {
      const res = await api.trackSubject({
        frame: reticle.frame,
        x: reticle.px,
        y: reticle.py,
        fstop,
      });
      setKeyframes(res.keyframes);
      setCurveFocus(res.curve.focus_m);
      setCurveFstop(res.curve.fstop);
      if (res.curve.focus_m[currentFrame] !== undefined) {
        setFocusM(res.curve.focus_m[currentFrame]);
      }
      setTrackNotice(
        `Auto-tracked ${res.points.length} frames -> ${res.keyframes.length} cubic keyframes (occluded: ${res.lost_frames})`,
      );
      setPreviewNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setTracking(false);
    }
  };

  const handleStartExport = async (opts: {
    output_dir: string | null;
    video_format: "mp4_h264" | "mp4_hevc" | "prores_422_hq";
    render_video: boolean;
    export_exr: boolean;
    export_matte_png16: boolean;
    export_resolve: boolean;
    export_blender: boolean;
  }) => {
    setExportOpen(false);
    setErrorMsg(null);
    setExportResult(null);
    try {
      const { job } = await api.startExport({
        ...opts,
        aperture_shape: aperture,
        sensor_width_mm: sensorWidthMm,
        max_blur_px: maxBlur,
        highlight_gain: highlightGain,
        color_space: colorSpace,
        edge_refine: edgeRefine,
      });
      setActiveJob(job);
      jobCleanupRef.current?.();
      jobCleanupRef.current = watchJob(job.id, (updated) => {
        setActiveJob(updated);
        if (updated.status === "done") {
          setExportResult(updated.result);
        } else if (updated.status === "error") {
          setErrorMsg(updated.error || updated.message);
        }
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const tag = (ev.target as HTMLElement | null)?.tagName || "";
      const editing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if (ev.key === "Escape") {
        setEnvOpen(false);
        setShortcutsOpen(false);
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        ev.preventDefault();
        if (project?.depth_ready) {
          setExportOpen(true);
        } else if (project?.loaded) {
          void launchDepthJob(false, false, false);
        }
        return;
      }
      if (editing) return;
      if (ev.key === "?") {
        ev.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (ev.key === " " && project?.loaded) {
        ev.preventDefault();
        setPlaying((p) => !p);
      } else if (ev.key === "ArrowLeft" && project?.loaded) {
        ev.preventDefault();
        handleSeek(currentFrame - 1);
      } else if (ev.key === "ArrowRight" && project?.loaded) {
        ev.preventDefault();
        handleSeek(currentFrame + 1);
      } else if (/^[1-5]$/.test(ev.key) && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        ev.preventDefault();
        setOverlay(OVERLAY_MODES[Number(ev.key) - 1]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [project, currentFrame, handleSeek, launchDepthJob]);

  const activeKeyframe = useMemo(
    () => keyframes.find((k) => k.frame === currentFrame) ?? null,
    [keyframes, currentFrame],
  );

  const slidersDiverged = useMemo(() => {
    if (!project?.depth_ready) return false;
    const refFocus = activeKeyframe ? activeKeyframe.focus_m : curveFocus[currentFrame];
    const refFstop = activeKeyframe ? activeKeyframe.fstop : curveFstop[currentFrame];
    if (refFocus === undefined || refFstop === undefined) return false;
    return Math.abs(focusM - refFocus) > 0.01 || Math.abs(fstop - refFstop) > 0.05;
  }, [project?.depth_ready, activeKeyframe, curveFocus, curveFstop, currentFrame, focusM, fstop]);

  const previewSrc = project?.loaded
    ? api.previewUrl(currentFrame, {
        focus_m: focusM,
        fstop,
        aperture,
        sensor_width_mm: sensorWidthMm,
        overlay,
        split,
        max_blur: maxBlur,
        highlight_gain: highlightGain,
        color_space: colorSpace,
        edge_refine: edgeRefine,
        nonce: previewNonce,
      })
    : "";

  const isRunning = activeJob?.status === "running" || activeJob?.status === "queued";

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="topbar-left">
          <svg className="brand-mark" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <rect x="0.75" y="0.75" width="14.5" height="14.5" rx="2" stroke="currentColor" strokeWidth="1.25" />
            <rect x="3" y="3" width="5.5" height="5.5" rx="0.75" fill="var(--accent)" />
            <line x1="10.25" y1="3.5" x2="13" y2="3.5" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
            <line x1="10.25" y1="6.5" x2="13" y2="6.5" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
            <line x1="3" y1="11.5" x2="13" y2="11.5" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
          </svg>
          <span className="brand-name">FocusPull</span>
          <span className="brand-sep" aria-hidden="true">/</span>
          <span className="brand-sub">STUDIO</span>
          <span className="brand-ver">v{project?.version ?? "1.2.0"}</span>
        </div>

        <nav className="topbar-tabs" role="tablist" aria-label="Preview overlay mode">
          {(["bokeh", "original", "depth", "peaking", "split"] as OverlayMode[]).map((mode) => (
            <button
              key={mode}
              type="button"
              role="tab"
              aria-selected={overlay === mode}
              className={`mode-tab${overlay === mode ? " active" : ""}`}
              onClick={() => setOverlay(mode)}
            >
              {mode === "bokeh"
                ? "Bokeh"
                : mode === "original"
                  ? "Source"
                  : mode === "depth"
                    ? "Depth Z"
                    : mode === "peaking"
                      ? "Peaking"
                      : "Split Wipe"}
            </button>
          ))}
        </nav>

        <div className="topbar-right">
          <button
            type="button"
            className="telemetry-btn"
            onClick={() => setEnvOpen(true)}
            title="Open environment diagnostics"
          >
            <span className={`telem-seg ${doctor?.cuda_available ? "telem-ok" : "telem-warn"}`}>
              <span className="telem-dot" />
              {doctor?.cuda_available ? `${doctor.vram_gb}GB CUDA` : "CPU MODE"}
            </span>
            <span className="telem-seg">127.0.0.1</span>
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setShortcutsOpen((v) => !v)}
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (?)"
          >
            ?
          </button>
          <button
            type="button"
            className="icon-btn"
            data-testid="theme-toggle"
            onClick={toggleTheme}
            aria-label="Switch light or dark theme"
            title={theme === "dark" ? "Switch to Pure Paper (light)" : "Switch to Crisp Obsidian (dark)"}
          >
            {theme === "dark" ? (
              <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <circle cx="8" cy="8" r="3" stroke="currentColor" strokeWidth="1.5" />
                <path
                  d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.6 3.6l1.05 1.05M11.35 11.35l1.05 1.05M12.4 3.6l-1.05 1.05M4.65 11.35L3.6 12.4"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                />
              </svg>
            ) : (
              <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path
                  d="M12.75 9.9A5.25 5.25 0 0 1 6.1 3.25a5.5 5.5 0 1 0 6.65 6.65z"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </button>
        </div>
      </header>

      <div className="studio-body">
        <aside className="control-rail" aria-label="Studio controls">
          <div className="rail-scroll">
            <section className="rail-sec">
              <div className="sec-head">
                <h2 className="sec-title">01 / SOURCE CLIP</h2>
                <div className="seg-bar seg-bar-compact" role="group" aria-label="Source input mode">
                  <button
                    type="button"
                    className={`seg-opt${inputMode === "path" ? " active" : ""}`}
                    onClick={() => setInputMode("path")}
                  >
                    Path
                  </button>
                  <button
                    type="button"
                    className={`seg-opt${inputMode === "drop" ? " active" : ""}`}
                    onClick={() => setInputMode("drop")}
                  >
                    Upload
                  </button>
                </div>
              </div>

              {inputMode === "path" ? (
                <div className="field-stack">
                  <div className="path-row">
                    <input
                      type="text"
                      className="text-input text-input-mono"
                      data-testid="video-path-input"
                      title={pathInput}
                      value={pathInput}
                      onChange={(e) => setPathInput(e.target.value)}
                      placeholder="D:\footage\street_walk.mp4"
                    />
                    <button
                      type="button"
                      className="bar-btn"
                      data-testid="load-video-btn"
                      onClick={() => void handleLoadPath()}
                    >
                      Load
                    </button>
                  </div>
                </div>
              ) : (
                <div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="video/*,.mp4,.mov,.mkv"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleFileUpload(f);
                    }}
                  />
                  <div
                    className={`drop-zone${project?.loaded ? " has-files" : ""}`}
                    tabIndex={0}
                    role="button"
                    onClick={() => fileInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        fileInputRef.current?.click();
                      }
                    }}
                  >
                    <span className="drop-tag">VIDEO</span>
                    <span className="drop-label">
                      {project?.video ? project.video.path.split(/[\\/]/).pop() : "Drop MP4/MOV or click to browse"}
                    </span>
                    <span className="drop-hint">100% local · zero cloud upload</span>
                  </div>
                </div>
              )}
            </section>

            <section className="rail-sec">
              <details
                className="engine-drawer"
                open={engineOpen}
                onToggle={(e) => setEngineOpen((e.currentTarget as HTMLDetailsElement).open)}
              >
                <summary data-testid="engine-drawer-summary">
                  <h2 className="sec-title">02 / DEPTH ENGINE</h2>
                  <span className="engine-summary-right">
                    {selectedBackendSpec && (
                      <span
                        className={`license-tag ${selectedBackendSpec.commercial_ok ? "license-ok" : "license-nc"}`}
                      >
                        {selectedBackendSpec.license}
                      </span>
                    )}
                    <svg className="engine-chevron" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                      <path
                        d="M4.25 6.25L8 10l3.75-3.75"
                        stroke="currentColor"
                        strokeWidth="1.4"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </span>
                </summary>

                <div className="field-stack engine-drawer-body">
                  <div className="field">
                    <label className="field-label" htmlFor="backend-select">
                      Metric depth model
                    </label>
                    <div className="select-wrap">
                      <select
                        id="backend-select"
                        data-testid="backend-select"
                        className="custom-select"
                        value={selectedBackend}
                        onChange={(e) => setSelectedBackend(e.target.value)}
                      >
                        {(doctor?.backends ?? []).map((b) => (
                          <option key={b.id} value={b.id}>
                            {b.label} ({b.params_m}M)
                          </option>
                        ))}
                      </select>
                      <svg className="select-chevron" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <path
                          d="M4.25 6.25L8 10l3.75-3.75"
                          stroke="currentColor"
                          strokeWidth="1.4"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </div>
                  </div>

                  <div className="field">
                    <span className="field-label">CUDA precision</span>
                    <div className="seg-bar" role="group" aria-label="CUDA precision">
                      {(["bf16", "fp16", "fp32"] as const).map((p) => (
                        <button
                          key={p}
                          type="button"
                          className={`seg-opt${precision === p ? " active" : ""}`}
                          onClick={() => setPrecision(p)}
                        >
                          {p.toUpperCase()}
                        </button>
                      ))}
                    </div>
                  </div>

                  <label className="switch-row">
                    <span className="switch-copy">
                      <span className="switch-title">Normalize VFR to CFR</span>
                      <span className="switch-sub">Keep EXR sequences frame-locked</span>
                    </span>
                    <span className="sw-control">
                      <input
                        type="checkbox"
                        className="sw-input"
                        checked={normalizeVfr}
                        onChange={(e) => setNormalizeVfr(e.target.checked)}
                      />
                      <span className="sw-track" aria-hidden="true">
                        <span className="sw-thumb" />
                      </span>
                    </span>
                  </label>

                  <button
                    type="button"
                    className="bar-btn bar-btn-primary"
                    data-testid="run-depth-btn"
                    disabled={!project?.loaded || isRunning}
                    onClick={() => void launchDepthJob(false, false, false)}
                  >
                    {project?.depth_ready ? "Re-run / Switch Depth Cache" : "Run Metric Depth Estimation"}
                  </button>
                </div>
              </details>
            </section>

            <section className="rail-sec">
              <div className="sec-head">
                <h2 className="sec-title">03 / OPTICS &amp; BOKEH</h2>
                {slidersDiverged ? (
                  <button
                    type="button"
                    className="kf-dirty-pill"
                    data-testid="slider-dirty-indicator"
                    title={`Slider values differ from F${currentFrame}; click to commit keyframe`}
                    onClick={() => void upsertKeyframe(currentFrame, focusM, fstop)}
                  >
                    {activeKeyframe ? `Update F${currentFrame}` : `Unkeyed · +F${currentFrame}`}
                  </button>
                ) : (
                  <span className="field-hint">Linear Light</span>
                )}
              </div>

              <div className="field-stack">
                <div className="field">
                  <div className="range-head">
                    <label className="field-label" htmlFor="focus-range">
                      Focus distance
                    </label>
                    <span className="range-val" data-testid="focus-meter-readout">
                      {focusM.toFixed(2)} m
                    </span>
                  </div>
                  <input
                    id="focus-range"
                    type="range"
                    className="studio-range"
                    min={0.1}
                    max={40}
                    step={0.05}
                    value={Math.min(40, focusM)}
                    disabled={!project?.depth_ready}
                    onChange={(e) => setFocusM(Number(e.target.value))}
                  />
                </div>

                <div className="field">
                  <div className="range-head">
                    <label className="field-label" htmlFor="fstop-range">
                      Aperture
                    </label>
                    <span className="range-val">f/{fstop.toFixed(1)}</span>
                  </div>
                  <input
                    id="fstop-range"
                    type="range"
                    className="studio-range"
                    min={1.2}
                    max={16.0}
                    step={0.1}
                    value={fstop}
                    disabled={!project?.depth_ready}
                    onChange={(e) => setFstop(Number(e.target.value))}
                  />
                </div>

                <div className="field">
                  <span className="field-label">Aperture blades</span>
                  <div className="seg-bar" role="group" aria-label="Aperture blade shape">
                    {(["circular", "6-blade", "8-blade", "anamorphic"] as ApertureShape[]).map((sh) => (
                      <button
                        key={sh}
                        type="button"
                        className={`seg-opt${aperture === sh ? " active" : ""}`}
                        onClick={() => setAperture(sh)}
                      >
                        {sh === "circular" ? "Circle" : sh === "6-blade" ? "6-Hex" : sh === "8-blade" ? "8-Oct" : "Anam"}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field-grid-2">
                  <div className="field">
                    <div className="range-head">
                      <label className="field-label" htmlFor="bloom-range">
                        Bloom
                      </label>
                      <span className="range-val">{highlightGain.toFixed(1)}x</span>
                    </div>
                    <input
                      id="bloom-range"
                      type="range"
                      className="studio-range"
                      min={1.0}
                      max={3.5}
                      step={0.1}
                      value={highlightGain}
                      disabled={!project?.depth_ready}
                      onChange={(e) => setHighlightGain(Number(e.target.value))}
                    />
                  </div>

                  <div className="field">
                    <div className="range-head">
                      <label className="field-label" htmlFor="blur-range">
                        Max CoC
                      </label>
                      <span className="range-val">{maxBlur} px</span>
                    </div>
                    <input
                      id="blur-range"
                      type="range"
                      className="studio-range"
                      min={6}
                      max={72}
                      step={2}
                      value={maxBlur}
                      disabled={!project?.depth_ready}
                      onChange={(e) => setMaxBlur(Number(e.target.value))}
                    />
                  </div>
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="sensor-width-select">
                    Camera sensor
                  </label>
                  <div className="select-wrap">
                    <select
                      id="sensor-width-select"
                      data-testid="sensor-width-select"
                      className="custom-select"
                      value={String(sensorWidthMm)}
                      onChange={(e) => setSensorWidthMm(Number(e.target.value))}
                    >
                      {SENSOR_PRESETS.map((preset) => (
                        <option key={preset.id} value={String(preset.widthMm)}>
                          {preset.label}
                        </option>
                      ))}
                    </select>
                    <svg className="select-chevron" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                      <path
                        d="M4.25 6.25L8 10l3.75-3.75"
                        stroke="currentColor"
                        strokeWidth="1.4"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </div>
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="color-space-select">
                    Transfer curve (Log / ACES)
                  </label>
                  <div className="select-wrap">
                    <select
                      id="color-space-select"
                      data-testid="color-space-select"
                      className="custom-select"
                      value={colorSpace}
                      onChange={(e) => setColorSpace(e.target.value as ColorSpace)}
                    >
                      <option value="srgb">sRGB (IEC 61966-2-1)</option>
                      <option value="rec709">Rec.709 (BT.709)</option>
                      <option value="slog3">Sony S-Log3</option>
                      <option value="vlog">Panasonic V-Log</option>
                      <option value="apple_log">Apple Log</option>
                      <option value="acescct">ACEScct (v1.0.3)</option>
                    </select>
                    <svg className="select-chevron" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                      <path
                        d="M4.25 6.25L8 10l3.75-3.75"
                        stroke="currentColor"
                        strokeWidth="1.4"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </div>
                </div>

                <label className="switch-row">
                  <span className="switch-copy">
                    <span className="switch-title">RGB-guided edge refinement</span>
                    <span className="switch-sub">Tighten hair &amp; foliage depth silhouettes</span>
                  </span>
                  <span className="sw-control">
                    <input
                      type="checkbox"
                      className="sw-input"
                      data-testid="edge-refine-toggle"
                      checked={edgeRefine}
                      onChange={(e) => setEdgeRefine(e.target.checked)}
                    />
                    <span className="sw-track" aria-hidden="true">
                      <span className="sw-thumb" />
                    </span>
                  </span>
                </label>
              </div>
            </section>

            <section className="rail-sec">
              <div className="sec-head">
                <h2 className="sec-title">04 / FOCUS KEYFRAMES</h2>
                <span className="field-hint" data-testid="keyframe-count">
                  {keyframes.length} keys
                </span>
              </div>
              <div className="kf-list" data-testid="keyframe-list">
                {keyframes.map((kf) => (
                  <div
                    key={kf.frame}
                    className={`kf-row${kf.frame === currentFrame ? " active" : ""}${kf.frame === currentFrame && slidersDiverged ? " dirty" : ""}`}
                    onClick={() => handleSeek(kf.frame)}
                  >
                    <span className="kf-frame">F{kf.frame}</span>
                    <span className="kf-dist">{kf.focus_m.toFixed(2)} m</span>
                    <span className="kf-fstop">f/{kf.fstop.toFixed(1)}</span>
                    <button
                      type="button"
                      className={`kf-ease kf-ease-${kf.easing}`}
                      title="Cycle segment easing (cubic / linear / hold)"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleCycleEasing(kf.frame);
                      }}
                    >
                      {kf.easing}
                    </button>
                    <button
                      type="button"
                      className="kf-del"
                      disabled={keyframes.length <= 1}
                      aria-label={`Delete keyframe at frame ${kf.frame}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeleteKeyframe(kf.frame);
                      }}
                    >
                      <CloseIcon size={10} />
                    </button>
                  </div>
                ))}
              </div>
            </section>
          </div>

          <div className="rail-footer">
            <button
              type="button"
              className="cta-btn"
              data-testid="open-export-btn"
              disabled={!project?.depth_ready || isRunning}
              onClick={() => setExportOpen(true)}
            >
              Render &amp; Export Deliverables
            </button>
            <div className="rail-caption">
              <span>Booyaka101 · 100% offline</span>
              <span>{project?.depth_ready ? "Ctrl+Enter to export" : "Run depth to unlock"}</span>
            </div>
          </div>
        </aside>

        <main className="studio-stage" aria-label="Studio stage">
          {project?.loaded && project.video ? (
            <>
              <div className="metric-bar" aria-label="Clip telemetry">
                <div className="metric-ledger">
                  <span className="metric-seg">
                    <span className="metric-k">RES</span>
                    <span className="metric-v">
                      {project.video.width}x{project.video.height}
                    </span>
                  </span>
                  <span className="metric-seg">
                    <span className="metric-k">FPS</span>
                    <span className="metric-v">{project.video.fps.toFixed(2)}</span>
                    {project.video.is_vfr && <span className="metric-ochre">VFR</span>}
                  </span>
                  <span className="metric-seg">
                    <span className="metric-k">FOCAL</span>
                    <span className="metric-v">
                      {project.cache_meta ? `${project.cache_meta.focallength_px.toFixed(1)} px` : "Pending"}
                    </span>
                  </span>
                  <span className="metric-seg">
                    <span className="metric-k">DEPTH</span>
                    <span className={`metric-v ${project.depth_ready ? "metric-ok" : "metric-ochre"}`}>
                      {project.depth_ready && project.cache_meta
                        ? `${project.cache_meta.depth_min_m.toFixed(2)}-${project.cache_meta.depth_max_m.toFixed(1)} m`
                        : "Not cached"}
                    </span>
                  </span>
                  <span className="metric-seg">
                    <span className="metric-k">FOCUS</span>
                    <span className="metric-v" data-testid="ledger-focus-value">
                      {focusM.toFixed(2)} m @ f/{fstop.toFixed(1)}
                    </span>
                  </span>
                </div>
              </div>

              {activeJob && (
                <div className="job-banner" role="status">
                  <span
                    className={`status-pill ${
                      activeJob.status === "done"
                        ? "status-ok"
                        : activeJob.status === "error"
                          ? "status-err"
                          : "status-info"
                    }`}
                  >
                    <span className="pill-dot" />
                    {activeJob.status}
                  </span>
                  <span>{activeJob.message}</span>
                  <div className="job-progress-track">
                    <div className="job-progress-fill" style={{ width: `${activeJob.percent}%` }} />
                  </div>
                  <span className="mono job-pct">{activeJob.percent}%</span>
                </div>
              )}

              {errorMsg && (
                <div style={{ padding: "8px 14px 0" }}>
                  <div className="inline-alert">{errorMsg}</div>
                </div>
              )}

              {trackNotice && (
                <div style={{ padding: "8px 14px 0" }}>
                  <div className="inline-alert alert-info" data-testid="track-notice">
                    {trackNotice}
                  </div>
                </div>
              )}

              {exportResult && (
                <div style={{ padding: "8px 14px 0" }}>
                  <div className="inline-alert alert-ok">
                    Export finished: <code>{String(exportResult.output_dir ?? "")}</code>
                    {exportResult.video ? ` · video (${String(exportResult.codec ?? "")})` : ""}
                    {exportResult.exr_count ? ` · ${String(exportResult.exr_count)} EXR Z frames` : ""}
                    {exportResult.resolve_setting ? " · Resolve .setting" : ""}
                  </div>
                </div>
              )}

              {overlay === "split" && (
                <div className="stage-toolbar">
                  <div className="stage-toolbar-left">
                    <span className="field-label">Split wipe position</span>
                    <input
                      type="range"
                      className="studio-range"
                      style={{ width: "180px" }}
                      min={0.05}
                      max={0.95}
                      step={0.01}
                      value={split}
                      onChange={(e) => setSplit(Number(e.target.value))}
                    />
                    <span className="mono" style={{ fontSize: "11px" }}>
                      {Math.round(split * 100)}%
                    </span>
                  </div>
                  <div className="stage-toolbar-right">
                    <span className="field-hint">Left: Source · Right: Bokeh</span>
                  </div>
                </div>
              )}

              <div className="viewport-wrap stage-dots">
                <div className="frame-canvas-box">
                  <img
                    ref={imgRef}
                    src={previewSrc}
                    alt={`Video frame ${currentFrame}`}
                    className="frame-canvas-img"
                    data-testid="preview-canvas"
                    onClick={(e) => void handleCanvasClick(e)}
                  />
                  {overlay === "split" && (
                    <>
                      <span className="split-tag split-tag-left">Source</span>
                      <span className="split-tag split-tag-right">Bokeh</span>
                    </>
                  )}
                  {reticle && (
                    <div
                      className="focus-reticle"
                      data-testid="focus-reticle"
                      style={{ left: `${reticle.xPct}%`, top: `${reticle.yPct}%` }}
                      title={`Probed on frame F${reticle.frame}`}
                    >
                      <span className="reticle-badge" data-testid="reticle-meter-badge">
                        {reticle.depthM.toFixed(2)} m
                      </span>
                    </div>
                  )}
                </div>
              </div>

              <Timeline
                totalFrames={project.video.frame_count}
                fps={project.video.fps}
                currentFrame={currentFrame}
                playing={playing}
                keyframes={keyframes}
                curveFocus={curveFocus}
                canTrack={Boolean(project.depth_ready && reticle)}
                tracking={tracking}
                onSeek={handleSeek}
                onTogglePlay={() => setPlaying((p) => !p)}
                onStep={(d) => handleSeek(currentFrame + d)}
                onAddKeyframe={() => void upsertKeyframe(currentFrame, focusM, fstop)}
                onMoveKeyframe={(orig, next, dist) => void handleMoveKeyframe(orig, next, dist)}
                onAutoTrack={() => void handleAutoTrack()}
              />
            </>
          ) : (
            <section className="stage-idle stage-dots">
              <div className="idle-wrap">
                <div className="idle-hero">
                  <div className="idle-eyebrow">Offline Metric Depth &amp; Cinema Bokeh Instrument</div>
                  <h1>Load a clip on the left to estimate metric Z-depth and pull focus in real time.</h1>
                  <p>
                    Click any subject in the frame to lock focus in meters, animate smooth rack-focus curves across
                    time, and export NVENC MP4, ProRes 422 HQ, 32-bit float OpenEXR Z-depth, and DaVinci Resolve Free
                    macros completely offline.
                  </p>
                </div>

                {errorMsg && <div className="inline-alert">{errorMsg}</div>}

                <div className="pipe-strip">
                  <div className="pipe-node">
                    <div className="pipe-node-top">
                      <span className="pipe-num">01</span>
                      <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <path d="M8 2L14 5.5 8 9 2 5.5 8 2z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
                        <path d="M2 8.75L8 12.25l6-3.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </div>
                    <span className="pipe-name">Metric depth</span>
                    <span className="pipe-desc">Apache-2.0 VDA / DP2</span>
                  </div>
                  <div className="pipe-node">
                    <div className="pipe-node-top">
                      <span className="pipe-num">02</span>
                      <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <circle cx="8" cy="8" r="4.5" stroke="currentColor" strokeWidth="1.5" />
                        <path d="M8 1.5v2.25M8 12.25v2.25M1.5 8h2.25M12.25 8h2.25" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                      </svg>
                    </div>
                    <span className="pipe-name">Click focus</span>
                    <span className="pipe-desc">Probe Z in meters</span>
                  </div>
                  <div className="pipe-node">
                    <div className="pipe-node-top">
                      <span className="pipe-num">03</span>
                      <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <circle cx="8" cy="8" r="6" stroke="currentColor" strokeWidth="1.5" />
                        <circle cx="8" cy="8" r="2.25" stroke="currentColor" strokeWidth="1.5" />
                        <path d="M8 2l2.1 4.2M13.2 5L9.5 6.8M13.2 11l-3.4-1.6M8 14L5.9 9.8M2.8 11l3.7-1.8M2.8 5l3.4 1.6" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" />
                      </svg>
                    </div>
                    <span className="pipe-name">CUDA bokeh</span>
                    <span className="pipe-desc">Thin-lens linear CoC</span>
                  </div>
                  <div className="pipe-node">
                    <div className="pipe-node-top">
                      <span className="pipe-num">04</span>
                      <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <path d="M3 10.5v2A1.5 1.5 0 0 0 4.5 14h7a1.5 1.5 0 0 0 1.5-1.5v-2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                        <path d="M8 2.25v7.5M5.25 7L8 9.75 10.75 7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </div>
                    <span className="pipe-name">VFX export</span>
                    <span className="pipe-desc">EXR32 / Resolve / MP4</span>
                  </div>
                </div>

                <div className="spec-table">
                  <div className="spec-cell">
                    <span className="spec-k">Default Backend</span>
                    <span className="spec-v">Metric-VDA-Small (Apache-2.0)</span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">Optics Engine</span>
                    <span className="spec-v">PyTorch CUDA FFT + Occlusion</span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">Zero Cloud Upload</span>
                    <span className="spec-v">Christo Bosch / Booyaka101</span>
                  </div>
                </div>
              </div>
            </section>
          )}
        </main>
      </div>

      {envOpen && <div className="drawer-scrim" onClick={() => setEnvOpen(false)} />}
      <aside className={`slide-drawer${envOpen ? " open" : ""}`} aria-hidden={!envOpen}>
        <div className="drawer-head">
          <h2>Environment diagnostics</h2>
          <button type="button" className="icon-btn" onClick={() => setEnvOpen(false)} aria-label="Close diagnostics">
            <CloseIcon />
          </button>
        </div>
        <div className="drawer-summary">
          <div className="drawer-stat">
            <span className="drawer-stat-k">Accelerator</span>
            <span className="drawer-stat-v">{doctor?.gpu_name ?? "CPU"}</span>
          </div>
          <div className="drawer-stat">
            <span className="drawer-stat-k">OpenEXR / FFmpeg</span>
            <span className="drawer-stat-v">
              {doctor?.openexr ?? "?"} · {doctor?.nvenc_h264 ? "NVENC" : "SW"}
            </span>
          </div>
        </div>
        <div className="drawer-body">
          <pre className="code-pre">{doctor ? JSON.stringify(doctor, null, 2) : "Loading diagnostics..."}</pre>
        </div>
      </aside>

      {shortcutsOpen && (
        <div className="shortcuts-popover" role="region" aria-label="Keyboard shortcuts">
          <h2>
            <span>Shortcuts</span>
            <button type="button" className="icon-btn" onClick={() => setShortcutsOpen(false)} aria-label="Close">
              <CloseIcon />
            </button>
          </h2>
          <div className="shortcut-row">
            <span>Run depth / open export</span>
            <kbd>Ctrl+Enter</kbd>
          </div>
          <div className="shortcut-row">
            <span>Play / pause preview</span>
            <kbd>Space</kbd>
          </div>
          <div className="shortcut-row">
            <span>Step frame</span>
            <kbd>Left / Right</kbd>
          </div>
          <div className="shortcut-row">
            <span>Switch overlay mode</span>
            <kbd>1 - 5</kbd>
          </div>
          <div className="shortcut-row">
            <span>Toggle shortcuts</span>
            <kbd>?</kbd>
          </div>
          <div className="shortcut-row">
            <span>Close drawers</span>
            <kbd>Esc</kbd>
          </div>
        </div>
      )}

      <ConsentModal
        backend={consentBackend}
        onCancel={() => setConsentBackend(null)}
        onAccept={(b) => {
          setConsentBackend(null);
          void launchDepthJob(b.requires_consent === "cc-by-nc", b.requires_consent === "apple-amlr", false);
        }}
      />

      <ExportModal
        open={exportOpen}
        defaultDir={
          project?.video
            ? `${project.video.path.replace(/\.[^.]+$/, "")}_focuspull_out`
            : ""
        }
        apertureShape={aperture}
        sensorWidthMm={sensorWidthMm}
        maxBlurPx={maxBlur}
        highlightGain={highlightGain}
        colorSpace={colorSpace}
        edgeRefine={edgeRefine}
        onClose={() => setExportOpen(false)}
        onConfirm={(opts) => void handleStartExport(opts)}
      />
    </div>
  );
};
