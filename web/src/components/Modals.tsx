import React, { useEffect, useRef, useState } from "react";
import type { ApertureShape, BackendSpec, ColorSpace, VideoFormat } from "../api";

const CloseIcon: React.FC = () => (
  <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">
    <path d="M2.25 2.25L9.75 9.75M9.75 2.25L2.25 9.75" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
  </svg>
);

function useDialogSync(open: boolean, onClose: () => void) {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    const handleClose = () => {
      dlg.returnValue = "";
      onClose();
    };
    dlg.addEventListener("close", handleClose);

    // Fallback click-outside light dismiss when browser lacks <dialog closedby="any">.
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e) && dlg.open) {
        dlg.close();
      }
    };
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      dlg.addEventListener("pointerdown", onDown);
      dlg.addEventListener("pointerup", onUp);
    }
    return () => {
      dlg.removeEventListener("close", handleClose);
      dlg.removeEventListener("pointerdown", onDown);
      dlg.removeEventListener("pointerup", onUp);
    };
  }, [onClose]);

  return ref;
}

interface ConsentModalProps {
  backend: BackendSpec | null;
  onCancel: () => void;
  onAccept: (backend: BackendSpec) => void;
}

export const ConsentModal: React.FC<ConsentModalProps> = ({ backend, onCancel, onAccept }) => {
  const ref = useDialogSync(backend !== null, onCancel);

  return (
    <dialog
      ref={ref}
      className="fp-dialog"
      aria-labelledby="consent-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="dialog-head">
        <h1 id="consent-dialog-title">Non-commercial model license consent</h1>
        <button type="button" className="icon-btn" onClick={onCancel} aria-label="Close consent dialog">
          <CloseIcon />
        </button>
      </div>
      <div className="dialog-body">
        {backend && (
          <>
            <div className="inline-alert alert-warn">
              <strong>{backend.label}</strong> (<span className="mono">{backend.repo_id}</span>) is licensed under{" "}
              <strong>{backend.license}</strong> and is restricted to non-commercial use.
            </div>
            <p style={{ margin: 0, fontSize: "13px", color: "var(--ink-2)" }}>
              FocusPull does not bundle or redistribute these weights. Confirming below downloads the checkpoint
              directly from Hugging Face to your local cache for non-commercial use.
            </p>
            <p style={{ margin: 0, fontSize: "12px", color: "var(--ink-3)" }}>
              For commercially permissive projects with zero prompts, use the default Apache-2.0 backend{" "}
              <code className="mono">vda-metric-small</code>.
            </p>
          </>
        )}
      </div>
      <div className="dialog-foot">
        <button type="button" className="bar-btn" onClick={onCancel} autoFocus>
          Cancel
        </button>
        <button
          type="button"
          className="bar-btn bar-btn-primary"
          data-testid="accept-consent-btn"
          onClick={() => backend && onAccept(backend)}
        >
          Accept non-commercial terms &amp; run
        </button>
      </div>
    </dialog>
  );
};

interface ExportModalProps {
  open: boolean;
  defaultDir: string;
  apertureShape: ApertureShape;
  sensorWidthMm: number;
  maxBlurPx: number;
  highlightGain: number;
  colorSpace: ColorSpace;
  edgeRefine: boolean;
  onClose: () => void;
  onConfirm: (opts: {
    output_dir: string | null;
    video_format: VideoFormat;
    render_video: boolean;
    export_exr: boolean;
    export_matte_png16: boolean;
    export_resolve: boolean;
    export_blender: boolean;
  }) => void;
}

export const ExportModal: React.FC<ExportModalProps> = ({
  open,
  defaultDir,
  apertureShape,
  sensorWidthMm,
  maxBlurPx,
  highlightGain,
  colorSpace,
  edgeRefine,
  onClose,
  onConfirm,
}) => {
  const ref = useDialogSync(open, onClose);
  const [outputDir, setOutputDir] = useState(defaultDir);
  const [videoFormat, setVideoFormat] = useState<VideoFormat>("mp4_h264");
  const [renderVideo, setRenderVideo] = useState(true);
  const [exportExr, setExportExr] = useState(true);
  const [exportMatte, setExportMatte] = useState(false);
  const [exportResolve, setExportResolve] = useState(true);
  const [exportBlender, setExportBlender] = useState(true);

  useEffect(() => {
    if (open) setOutputDir(defaultDir);
  }, [open, defaultDir]);

  const selectedCount = [renderVideo, exportExr, exportMatte, exportResolve, exportBlender].filter(Boolean).length;

  return (
    <dialog
      ref={ref}
      className="fp-dialog"
      aria-labelledby="export-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="dialog-head">
        <h1 id="export-dialog-title">Export rack-focus &amp; VFX deliverables</h1>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close export dialog">
          <CloseIcon />
        </button>
      </div>
      <div className="dialog-body">
        <div className="field">
          <label className="field-label" htmlFor="export-dir-input">
            Output directory
          </label>
          <input
            id="export-dir-input"
            type="text"
            className="text-input text-input-mono"
            value={outputDir}
            onChange={(e) => setOutputDir(e.target.value)}
            placeholder="Leave empty for default folder next to source video"
          />
        </div>

        <div className="field">
          <label className="field-label" htmlFor="export-format-select">
            Video delivery codec
          </label>
          <div className="select-wrap">
            <select
              id="export-format-select"
              className="custom-select"
              value={videoFormat}
              onChange={(e) => setVideoFormat(e.target.value as VideoFormat)}
            >
              <option value="mp4_h264">MP4 H.264 (NVENC / x264)</option>
              <option value="mp4_hevc">MP4 HEVC H.265 (NVENC / x265)</option>
              <option value="prores_422_hq">Apple ProRes 422 HQ (.mov 10-bit)</option>
            </select>
            <svg className="select-chevron" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path
                d="M4.25 6.25L8 10l3.75-3.75"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>

        <div className="dialog-deliverables">
          <label className="switch-row">
            <span className="switch-copy">
              <span className="switch-title">Rendered rack-focus video</span>
              <span className="switch-sub mono">
                {apertureShape} · {sensorWidthMm}mm · {colorSpace.toUpperCase()} · max {maxBlurPx}px · bloom{" "}
                {highlightGain.toFixed(1)}x{edgeRefine ? " · edge refine" : ""}
              </span>
            </span>
            <span className="sw-control">
              <input
                type="checkbox"
                className="sw-input"
                checked={renderVideo}
                onChange={(e) => setRenderVideo(e.target.checked)}
              />
              <span className="sw-track" aria-hidden="true">
                <span className="sw-thumb" />
              </span>
            </span>
          </label>

          <label className="switch-row">
            <span className="switch-copy">
              <span className="switch-title">32-bit float OpenEXR Z-depth sequence</span>
              <span className="switch-sub">Linear meters in Z channel (ZIP scanline)</span>
            </span>
            <span className="sw-control">
              <input
                type="checkbox"
                className="sw-input"
                checked={exportExr}
                onChange={(e) => setExportExr(e.target.checked)}
              />
              <span className="sw-track" aria-hidden="true">
                <span className="sw-thumb" />
              </span>
            </span>
          </label>

          <label className="switch-row">
            <span className="switch-copy">
              <span className="switch-title">16-bit grayscale PNG depth mattes</span>
              <span className="switch-sub">Inverse depth uint16 + matte_range.json</span>
            </span>
            <span className="sw-control">
              <input
                type="checkbox"
                className="sw-input"
                checked={exportMatte}
                onChange={(e) => setExportMatte(e.target.checked)}
              />
              <span className="sw-track" aria-hidden="true">
                <span className="sw-thumb" />
              </span>
            </span>
          </label>

          <label className="switch-row">
            <span className="switch-copy">
              <span className="switch-title">DaVinci Resolve Free Fusion .setting macro</span>
              <span className="switch-sub">Keyframed VariBlur macro driven by EXR Z channel</span>
            </span>
            <span className="sw-control">
              <input
                type="checkbox"
                className="sw-input"
                checked={exportResolve}
                onChange={(e) => setExportResolve(e.target.checked)}
              />
              <span className="sw-track" aria-hidden="true">
                <span className="sw-thumb" />
              </span>
            </span>
          </label>

          <label className="switch-row">
            <span className="switch-copy">
              <span className="switch-title">Blender 4.x / 5.0+ Compositor Python script</span>
              <span className="switch-sub">Defocus Z-buffer graph with animated camera DOF</span>
            </span>
            <span className="sw-control">
              <input
                type="checkbox"
                className="sw-input"
                checked={exportBlender}
                onChange={(e) => setExportBlender(e.target.checked)}
              />
              <span className="sw-track" aria-hidden="true">
                <span className="sw-thumb" />
              </span>
            </span>
          </label>
        </div>
      </div>
      <div className="dialog-foot dialog-foot-spread">
        <span className="mono dialog-count">
          {selectedCount} deliverable{selectedCount === 1 ? "" : "s"} selected
        </span>
        <div className="dialog-foot-actions">
          <button type="button" className="bar-btn" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="bar-btn bar-btn-primary"
            data-testid="confirm-export-btn"
            disabled={selectedCount === 0}
            onClick={() =>
              onConfirm({
                output_dir: outputDir.trim() || null,
                video_format: videoFormat,
                render_video: renderVideo,
                export_exr: exportExr,
                export_matte_png16: exportMatte,
                export_resolve: exportResolve,
                export_blender: exportBlender,
              })
            }
          >
            Start local export
          </button>
        </div>
      </div>
    </dialog>
  );
};
