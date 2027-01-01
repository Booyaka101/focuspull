export type ApertureShape = "circular" | "6-blade" | "8-blade" | "anamorphic";
export type ColorSpace = "srgb" | "rec709" | "slog3" | "vlog" | "apple_log" | "acescct";
export type OverlayMode = "bokeh" | "original" | "depth" | "peaking" | "split";
export type VideoFormat = "mp4_h264" | "mp4_hevc" | "prores_422_hq";
export type EasingMode = "cubic" | "linear" | "hold";

export const SENSOR_PRESETS = [
  { id: "full_frame", label: "Full Frame (36 mm)", widthMm: 36.0 },
  { id: "super35", label: "Super35 (24.89 mm)", widthMm: 24.89 },
  { id: "apsc", label: "APS-C (23.5 mm)", widthMm: 23.5 },
  { id: "mft", label: "MFT (17.3 mm)", widthMm: 17.3 },
  { id: "phone", label: "Smartphone (6.4 mm)", widthMm: 6.4 },
] as const;

export interface BackendSpec {
  id: string;
  label: string;
  repo_id: string;
  checkpoint_file: string | null;
  license: string;
  commercial_ok: boolean;
  requires_consent: "cc-by-nc" | "apple-amlr" | null;
  cli_consent_flag: string | null;
  params_m: number;
  default_window: number;
  default_overlap: number;
  description: string;
}

export interface VideoInfo {
  path: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_s: number;
  is_vfr: boolean;
  r_frame_rate: string;
  avg_frame_rate: string;
  codec: string;
  pix_fmt: string;
  has_audio: boolean;
  pts_jitter_ratio: number;
}

export interface CacheMeta {
  version: number;
  backend: string;
  source_path: string;
  working_video_path: string;
  width: number;
  height: number;
  fps: number;
  num_frames: number;
  focallength_px: number;
  dtype: "float32" | "float16";
  cfr_normalized: boolean;
  depth_min_m: number;
  depth_max_m: number;
  created_at: string;
}

export interface FocusKeyframe {
  frame: number;
  focus_m: number;
  fstop: number;
  easing: EasingMode;
  pick_x?: number | null;
  pick_y?: number | null;
}

export interface ProjectSummary {
  version: string;
  loaded: boolean;
  video: VideoInfo | null;
  backend: string;
  depth_ready: boolean;
  cache_dir: string | null;
  cache_meta: CacheMeta | null;
  keyframes: FocusKeyframe[];
}

export interface DoctorReport {
  os: string;
  python: string;
  torch: string;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_gb: number;
  bf16_supported: boolean;
  sdpa_available: boolean;
  openexr: string;
  opencv: string;
  pyav: string;
  ffmpeg: boolean;
  ffprobe: boolean;
  nvenc_h264: boolean;
  nvenc_hevc: boolean;
  prores_ks: boolean;
  depth_pro_2_installed: boolean;
  backends: BackendSpec[];
}

export interface JobStatus {
  id: string;
  kind: "depth" | "export";
  status: "queued" | "running" | "done" | "error";
  current: number;
  total: number;
  percent: number;
  message: string;
  result: Record<string, unknown> | null;
  error: string | null;
}

export interface ProbeResult {
  frame: number;
  x: number;
  y: number;
  width: number;
  height: number;
  depth_m: number;
  focallength_px: number;
  stats: { p5_m: number; median_m: number; p95_m: number };
}

export interface KeyframesResponse {
  keyframes: FocusKeyframe[];
  curve: { focus_m: number[]; fstop: number[] };
}

export interface TrackPoint {
  frame: number;
  x: number;
  y: number;
  depth_m: number;
  confidence: number;
  occluded: boolean;
}

export interface TrackResponse extends KeyframesResponse {
  points: TrackPoint[];
  lost_frames: number;
}

export interface ConsentRequiredError {
  code: "consent_required";
  backend: string;
  consent_kind: "cc-by-nc" | "apple-amlr";
  license: string;
  message: string;
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let payload: unknown = null;
    try {
      payload = await res.json();
    } catch {
      payload = await res.text();
    }
    const detail = (payload as { detail?: unknown })?.detail ?? payload ?? `HTTP ${res.status}`;
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail)) as Error & {
      status?: number;
      detail?: unknown;
    };
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return (await res.json()) as T;
}

export const api = {
  doctor: () => apiJson<DoctorReport>("/api/doctor"),
  project: () => apiJson<ProjectSummary>("/api/project"),
  loadProject: (videoPath: string, backend: string) =>
    apiJson<ProjectSummary>("/api/project/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_path: videoPath, backend }),
    }),
  uploadProject: async (file: File, backend: string) => {
    const form = new FormData();
    form.append("file", file);
    return apiJson<ProjectSummary>(`/api/project/upload?backend=${encodeURIComponent(backend)}`, {
      method: "POST",
      body: form,
    });
  },
  runDepth: (body: {
    backend: string;
    dtype: "float32" | "float16";
    precision: "bf16" | "fp16" | "fp32";
    normalize_vfr: boolean;
    force: boolean;
    accept_cc_by_nc: boolean;
    accept_apple_amlr: boolean;
  }) =>
    apiJson<{ job: JobStatus }>("/api/depth/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  getJob: (jobId: string) => apiJson<JobStatus>(`/api/jobs/${jobId}`),
  probeFrame: (frameIdx: number, x: number, y: number) =>
    apiJson<ProbeResult>(`/api/frame/${frameIdx}/probe?x=${x}&y=${y}`),
  getKeyframes: () => apiJson<KeyframesResponse>("/api/keyframes"),
  putKeyframes: (keyframes: FocusKeyframe[]) =>
    apiJson<KeyframesResponse>("/api/keyframes", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keyframes }),
    }),
  trackSubject: (body: {
    frame: number;
    x: number;
    y: number;
    fstop: number;
    tolerance_m?: number;
    max_keyframes?: number;
  }) =>
    apiJson<TrackResponse>("/api/track", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  startExport: (body: {
    output_dir: string | null;
    video_format: VideoFormat;
    render_video: boolean;
    export_exr: boolean;
    export_matte_png16: boolean;
    export_resolve: boolean;
    export_blender: boolean;
    aperture_shape: ApertureShape;
    sensor_width_mm: number;
    max_blur_px: number;
    highlight_gain: number;
    highlight_threshold?: number | null;
    color_space: ColorSpace;
    edge_refine: boolean;
  }) =>
    apiJson<{ job: JobStatus }>("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  previewUrl: (
    frameIdx: number,
    opts: {
      focus_m: number;
      fstop: number;
      aperture: ApertureShape;
      sensor_width_mm: number;
      overlay: OverlayMode;
      split: number;
      max_blur: number;
      highlight_gain: number;
      highlight_threshold?: number;
      color_space: ColorSpace;
      edge_refine: boolean;
      nonce?: number;
    },
  ) => {
    const q = new URLSearchParams({
      focus_m: opts.focus_m.toFixed(3),
      fstop: opts.fstop.toFixed(2),
      aperture: opts.aperture,
      sensor_width_mm: opts.sensor_width_mm.toFixed(2),
      overlay: opts.overlay,
      split: opts.split.toFixed(2),
      max_blur: opts.max_blur.toFixed(1),
      highlight_gain: opts.highlight_gain.toFixed(2),
      color_space: opts.color_space,
      edge_refine: String(opts.edge_refine),
    });
    if (opts.highlight_threshold !== undefined) {
      q.set("highlight_threshold", opts.highlight_threshold.toFixed(2));
    }
    if (opts.nonce !== undefined) {
      q.set("_v", String(opts.nonce));
    }
    return `/api/frame/${frameIdx}/preview?${q.toString()}`;
  },
};

export function watchJob(jobId: string, onUpdate: (job: JobStatus) => void): () => void {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const wsUrl = `${proto}://${window.location.host}/ws/jobs/${jobId}`;
  let closed = false;
  let ws: WebSocket | null = null;
  let pollTimer: number | null = null;

  const startPollFallback = () => {
    if (closed || pollTimer !== null) return;
    pollTimer = window.setInterval(async () => {
      if (closed) return;
      try {
        const j = await api.getJob(jobId);
        onUpdate(j);
        if (j.status === "done" || j.status === "error") {
          cleanup();
        }
      } catch {
        // Keep polling briefly if server is busy.
      }
    }, 350);
  };

  try {
    ws = new WebSocket(wsUrl);
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data) as JobStatus;
        if (data && data.id) {
          onUpdate(data);
        }
      } catch {
        // Ignore malformed messages.
      }
    };
    ws.onerror = () => {
      startPollFallback();
    };
  } catch {
    startPollFallback();
  }

  const cleanup = () => {
    closed = true;
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
    if (ws && ws.readyState < WebSocket.CLOSING) {
      ws.close();
    }
  };
  return cleanup;
}
