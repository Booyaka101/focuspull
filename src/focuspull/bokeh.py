"""Linear-light thin-lens Circle-of-Confusion (CoC) optics and GPU bokeh renderer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .backends.base import sanitize_depth_meters
from .color import ColorSpace, VALID_COLOR_SPACES, from_linear, to_linear
from .refine import guided_depth_refine_tensor

ApertureShape = Literal["circular", "6-blade", "8-blade", "anamorphic"]
VALID_APERTURE_SHAPES: tuple[ApertureShape, ...] = ("circular", "6-blade", "8-blade", "anamorphic")
DEFAULT_SENSOR_WIDTH_MM = 36.0
SENSOR_PRESETS: dict[str, float] = {
    "full_frame": 36.0,
    "super35": 24.89,
    "apsc": 23.5,
    "mft": 17.3,
    "phone": 6.4,
}


def resolve_sensor_width_mm(value: str | float | None) -> float:
    """Resolve a named sensor preset or positive millimeter width in (0, 100]."""
    if value is None:
        return DEFAULT_SENSOR_WIDTH_MM
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if not key:
            return DEFAULT_SENSOR_WIDTH_MM
        if key in SENSOR_PRESETS:
            return SENSOR_PRESETS[key]
        try:
            width = float(key)
        except ValueError as exc:
            valid = ", ".join(SENSOR_PRESETS)
            raise ValueError(
                f"Invalid sensor width '{value}'. Pass a preset ({valid}) or positive mm value."
            ) from exc
    else:
        width = float(value)
    if not math.isfinite(width) or width <= 0.0 or width > 100.0:
        raise ValueError(f"sensor_width_mm must be finite and in (0, 100], got {width}.")
    return width


@dataclass(frozen=True)
class BokehParams:
    focus_m: float = 2.0
    fstop: float = 2.0
    focal_length_px: float = 1000.0
    sensor_width_mm: float = 36.0
    aperture_shape: ApertureShape = "circular"
    max_blur_px: float = 36.0
    highlight_threshold: float = 0.85
    highlight_gain: float = 1.6
    num_layers: int = 9
    color_space: ColorSpace = "srgb"
    edge_refine: bool = False
    edge_refine_radius: int = 8
    edge_refine_eps: float = 1e-3


def compute_thin_lens_coc_px(
    depth_m: np.ndarray | torch.Tensor,
    *,
    focus_m: float,
    fstop: float,
    focal_length_px: float,
    image_width: int,
    sensor_width_mm: float = 36.0,
    max_coc_px: float = 48.0,
    signed: bool = False,
) -> np.ndarray | torch.Tensor:
    """Compute physical thin-lens Circle of Confusion diameter in pixels.

    Uses the standard thin-lens optics relation on a full-frame equivalent sensor:
        f_m = (focal_length_px * sensor_width_mm / image_width) / 1000
        CoC_px = (focal_length_px * f_m) / (fstop * (focus_m - f_m)) * |z - focus_m| / z

    Guarantees CoC == 0 at z == focus_m, strict monotonicity away from the focus
    plane, and safe finite outputs for sky/infinity pixels.
    """
    n_stop = max(1.0, float(fstop))
    f_px = max(1.0, float(focal_length_px))
    w = max(1, int(image_width))
    f_m = (f_px * float(sensor_width_mm) / float(w)) / 1000.0
    z_f = max(f_m + 0.02, min(200.0, float(focus_m)))
    scale = (f_px * f_m) / (n_stop * (z_f - f_m))

    if isinstance(depth_m, torch.Tensor):
        z = torch.where(torch.isfinite(depth_m), depth_m.float(), torch.full_like(depth_m.float(), 200.0))
        z = z.clamp(0.05, 200.0)
        diff = (z - z_f) if signed else torch.abs(z - z_f)
        coc = scale * (diff / z)
        return coc.clamp(-max_coc_px, max_coc_px) if signed else coc.clamp(0.0, max_coc_px)

    z_np = sanitize_depth_meters(np.asarray(depth_m, dtype=np.float32))
    diff_np = (z_np - z_f) if signed else np.abs(z_np - z_f)
    coc_np = (scale * (diff_np / z_np)).astype(np.float32)
    if signed:
        return np.clip(coc_np, -max_coc_px, max_coc_px)
    return np.clip(coc_np, 0.0, max_coc_px)


def srgb_to_linear(img: torch.Tensor) -> torch.Tensor:
    """Exact IEC 61966-2-1 sRGB [0, 1] -> linear light."""
    return to_linear(img, "srgb")


def linear_to_srgb(img: torch.Tensor) -> torch.Tensor:
    """Exact linear light -> IEC 61966-2-1 sRGB [0, 1]."""
    return from_linear(img, "srgb")


def make_aperture_kernel(
    radius_px: float,
    shape: ApertureShape = "circular",
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate a normalized 2D PSF kernel ``(K, K)`` for the chosen aperture shape."""
    r = float(max(0.0, radius_px))
    if r < 0.75:
        return torch.ones((1, 1), dtype=torch.float32, device=device)

    half = max(1, int(math.ceil(r + 1.5)))
    coords = torch.arange(-half, half + 1, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    if shape == "circular":
        dist = torch.sqrt(xx * xx + yy * yy) / r
    elif shape == "anamorphic":
        # Classic 2x anamorphic squeeze creates taller, narrow vertical oval bokeh.
        dist = torch.sqrt((xx * 1.9) ** 2 + (yy * 0.95) ** 2) / r
    elif shape in ("6-blade", "8-blade"):
        n_sides = 6 if shape == "6-blade" else 8
        angle = torch.atan2(yy, xx)
        sector = 2.0 * math.pi / n_sides
        # Distance to inscribed regular polygon boundary with slight blade rounding.
        theta = torch.remainder(angle + sector * 0.5, sector) - sector * 0.5
        poly_r = (r * math.cos(math.pi / n_sides)) / torch.cos(theta).clamp(min=1e-4)
        dist = torch.sqrt(xx * xx + yy * yy) / poly_r
    else:
        raise ValueError(f"Unsupported aperture shape '{shape}'. Expected one of {VALID_APERTURE_SHAPES}.")

    # Smooth anti-aliased edge plus subtle cinema optical edge brightening.
    aa = max(0.08, 1.2 / r)
    mask = torch.clamp((1.0 - dist) / aa + 0.5, 0.0, 1.0)
    # Mild spherical-aberration ring weight keeps specular bokeh discs crisp.
    ring = 1.0 + 0.12 * torch.clamp(dist, 0.0, 1.0) ** 3
    kernel = mask * ring
    total = kernel.sum()
    if float(total) <= 1e-6:
        return torch.ones((1, 1), dtype=torch.float32, device=device)
    return kernel / total


def _fft_convolve_batch(images: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Convolve ``(1, C, H, W)`` with 2D kernel ``(Kh, Kw)`` via zero-phase FFT on CUDA/CPU."""
    kh, kw = kernel.shape
    if kh <= 1 and kw <= 1:
        return images
    _, _, h, w = images.shape
    pad_h = kh // 2
    pad_w = kw // 2
    # Pad with reflect mode so frame edges never darken into black vignettes.
    pad_h_eff = min(pad_h, max(0, h - 1))
    pad_w_eff = min(pad_w, max(0, w - 1))
    padded = F.pad(images, (pad_w_eff, pad_w_eff, pad_h_eff, pad_h_eff), mode="reflect")
    ph, pw = padded.shape[-2], padded.shape[-1]
    fft_h = ph + kh - 1
    fft_w = pw + kw - 1
    # Next even size improves cuFFT throughput.
    fft_h = fft_h + (fft_h % 2)
    fft_w = fft_w + (fft_w % 2)

    # Place kernel center at (0, 0) using circular roll for zero spatial shift.
    k_pad = torch.zeros((fft_h, fft_w), dtype=images.dtype, device=images.device)
    k_pad[:kh, :kw] = kernel
    k_pad = torch.roll(k_pad, shifts=(-(kh // 2), -(kw // 2)), dims=(0, 1))

    img_f = torch.fft.rfft2(padded, s=(fft_h, fft_w))
    ker_f = torch.fft.rfft2(k_pad, s=(fft_h, fft_w)).unsqueeze(0).unsqueeze(0)
    conv = torch.fft.irfft2(img_f * ker_f, s=(fft_h, fft_w))
    return conv[:, :, pad_h_eff : pad_h_eff + h, pad_w_eff : pad_w_eff + w]


class BokehRenderer:
    """Occlusion-aware linear-light PyTorch CUDA bokeh renderer."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._kernel_cache: dict[tuple[int, ApertureShape], torch.Tensor] = {}

    def _get_kernel(self, radius_px: float, shape: ApertureShape) -> torch.Tensor:
        key = (int(round(radius_px * 2.0)), shape)
        cached = self._kernel_cache.get(key)
        if cached is not None:
            return cached
        ker = make_aperture_kernel(key[0] / 2.0, shape, device=self.device)
        if len(self._kernel_cache) > 128:
            self._kernel_cache.clear()
        self._kernel_cache[key] = ker
        return ker

    @torch.inference_mode()
    def render_frame(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        params: BokehParams,
    ) -> np.ndarray:
        """Render one RGB uint8 frame with depth-ordered thin-lens linear-light bokeh."""
        h, w = rgb_u8.shape[:2]
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(self.device, dtype=torch.float32) / 255.0
        rgb_t = rgb_t.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        linear = to_linear(rgb_t, params.color_space)

        depth_t = torch.from_numpy(sanitize_depth_meters(depth_m)).to(self.device)
        if params.edge_refine:
            depth_t = guided_depth_refine_tensor(
                rgb_t,
                depth_t,
                radius=params.edge_refine_radius,
                eps=params.edge_refine_eps,
            )
        signed_coc = compute_thin_lens_coc_px(
            depth_t,
            focus_m=params.focus_m,
            fstop=params.fstop,
            focal_length_px=params.focal_length_px,
            image_width=w,
            sensor_width_mm=params.sensor_width_mm,
            max_coc_px=params.max_blur_px * 2.0,
            signed=True,
        )
        # Convert CoC diameter to PSF radius in pixels.
        signed_radius = signed_coc * 0.5
        max_abs = float(signed_radius.abs().max().item())
        if max_abs < 0.75:
            return rgb_u8.copy()

        # Specular highlight bloom in linear light before optical scatter.
        if params.highlight_gain > 1.0:
            lum = 0.2126 * linear[:, 0:1] + 0.7152 * linear[:, 1:2] + 0.0722 * linear[:, 2:3]
            excess = torch.clamp(lum - params.highlight_threshold, min=0.0)
            blur_weight = torch.clamp((signed_radius.abs() - 1.5) / 6.0, 0.0, 1.0).unsqueeze(0).unsqueeze(0)
            boost = 1.0 + excess * (params.highlight_gain - 1.0) * 3.5 * blur_weight
            linear_bloom = linear * boost
        else:
            linear_bloom = linear

        # Partition signed radius into back-to-front depth bands (far background -> focal -> near foreground).
        n_layers = max(5, int(params.num_layers))
        if n_layers % 2 == 0:
            n_layers += 1
        half_n = n_layers // 2
        bg_max = max(1.0, float(signed_radius.max().item()))
        fg_max = max(1.0, float((-signed_radius).max().item()))

        # Centers strictly ordered from farthest (+bg_max) down to 0 and then nearest (-fg_max).
        bg_centers = np.linspace(bg_max, 0.0, half_n + 1)[:-1]
        fg_centers = np.linspace(0.0, -fg_max, half_n + 1)[1:]
        centers = np.concatenate([bg_centers, np.array([0.0]), fg_centers]).astype(np.float32)

        accum_rgb = torch.zeros_like(linear)
        accum_alpha = torch.zeros((1, 1, h, w), dtype=torch.float32, device=self.device)

        sr_4d = signed_radius.unsqueeze(0).unsqueeze(0)
        for i, c_val in enumerate(centers):
            # Soft triangular membership between adjacent layer centers for artifact-free depth ramps.
            if i == 0:
                hi_mask = torch.ones_like(sr_4d)
            else:
                prev_c = float(centers[i - 1])
                span = max(1e-4, prev_c - float(c_val))
                hi_mask = torch.clamp((prev_c - sr_4d) / span, 0.0, 1.0)

            if i == len(centers) - 1:
                lo_mask = torch.ones_like(sr_4d)
            else:
                next_c = float(centers[i + 1])
                span = max(1e-4, float(c_val) - next_c)
                lo_mask = torch.clamp((sr_4d - next_c) / span, 0.0, 1.0)

            layer_mask = hi_mask * lo_mask
            if float(layer_mask.max().item()) < 1e-4:
                continue

            radius = abs(float(c_val))
            # Use raw linear color near the sharp focus plane; boosted highlights on defocused layers.
            src_color = linear if radius < 1.0 else linear_bloom
            premult = torch.cat([src_color * layer_mask, layer_mask], dim=1)  # (1, 4, H, W)
            if radius >= 0.75:
                kernel = self._get_kernel(radius, params.aperture_shape)
                blurred = _fft_convolve_batch(premult, kernel)
            else:
                blurred = premult

            layer_rgb = blurred[:, :3]
            layer_a = blurred[:, 3:4].clamp(0.0, 1.0)
            # Back-to-front Porter-Duff Over composite preserves foreground occlusion.
            if i == 0:
                accum_rgb = layer_rgb
                accum_alpha = layer_a
            else:
                inv_a = 1.0 - layer_a
                accum_rgb = layer_rgb + accum_rgb * inv_a
                accum_alpha = layer_a + accum_alpha * inv_a

        # Normalize accumulated alpha so energy is conserved across depth transitions.
        final_linear = accum_rgb / accum_alpha.clamp(min=1e-4)
        # Soft shoulder roll-off applies only to display-referred spaces; log/ACES keep full highlight headroom.
        if params.color_space in ("srgb", "rec709"):
            final_linear = final_linear / (1.0 + 0.12 * torch.clamp(final_linear - 1.0, min=0.0))
        out_encoded = from_linear(final_linear, params.color_space).squeeze(0).permute(1, 2, 0)
        return (out_encoded * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


def render_depth_colormap(depth_m: np.ndarray) -> np.ndarray:
    """Visualize metric depth (meters) as an inverse-depth Turbo RGB image."""
    z = sanitize_depth_meters(depth_m)
    inv_z = 1.0 / z
    lo, hi = np.percentile(inv_z, [2, 98])
    norm = np.clip((inv_z - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_focus_peaking(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    *,
    focus_m: float,
    fstop: float,
    focal_length_px: float,
    sensor_width_mm: float = DEFAULT_SENSOR_WIDTH_MM,
) -> np.ndarray:
    """Highlight crisp in-focus edges (|CoC| < 1.5 px) in Signal Terracotta."""
    h, w = rgb_u8.shape[:2]
    coc = compute_thin_lens_coc_px(
        depth_m,
        focus_m=focus_m,
        fstop=fstop,
        focal_length_px=focal_length_px,
        image_width=w,
        sensor_width_mm=sensor_width_mm,
        signed=False,
    )
    in_focus = coc <= 1.5
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_thresh = max(18.0, float(np.percentile(mag, 82)))
    peak_mask = in_focus & (mag >= edge_thresh)

    out = rgb_u8.copy()
    # Soft tint for the in-focus depth band + bright Signal Terracotta peaking lines.
    tint = np.array([224, 108, 71], dtype=np.float32)
    out[in_focus] = np.clip(out[in_focus].astype(np.float32) * 0.88 + tint * 0.12, 0, 255).astype(np.uint8)
    out[peak_mask] = np.array([224, 108, 71], dtype=np.uint8)
    return out


def render_split_wipe(orig_rgb: np.ndarray, bokeh_rgb: np.ndarray, split: float = 0.5) -> np.ndarray:
    """Side-by-side split wipe (original left, rendered bokeh right) with 2px divider."""
    h, w = orig_rgb.shape[:2]
    x = int(np.clip(split, 0.0, 1.0) * w)
    out = bokeh_rgb.copy()
    out[:, :x] = orig_rgb[:, :x]
    if 1 <= x < w - 1:
        out[:, x - 1 : x + 1] = np.array([224, 108, 71], dtype=np.uint8)
    return out
