"""RGB-guided edge-preserving depth refinement for crisp hair and foliage silhouettes."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .backends.base import sanitize_depth_meters


def _box_mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Fast O(1)-complexity mean filter via reflect-padded average pooling."""
    if radius <= 0:
        return x
    k = 2 * radius + 1
    r_h = min(radius, max(0, x.shape[-2] - 1))
    r_w = min(radius, max(0, x.shape[-1] - 1))
    if r_h != radius or r_w != radius:
        padded = F.pad(x, (r_w, r_w, r_h, r_h), mode="reflect")
        return F.avg_pool2d(padded, kernel_size=(2 * r_h + 1, 2 * r_w + 1), stride=1)
    padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=k, stride=1)


@torch.inference_mode()
def guided_depth_refine_tensor(
    rgb_01: torch.Tensor,
    depth_m: torch.Tensor,
    *,
    radius: int = 8,
    eps: float = 1e-3,
    iterations: int = 2,
) -> torch.Tensor:
    """3-channel RGB Guided Filter (He et al., TPAMI 2013) in inverse-depth space.

    Operating in inverse depth (disparity) aligns linear regression weighting with
    foreground/midground silhouettes (hair, leaves, poles) instead of letting distant
    sky values dominate the local variance.
    """
    if radius <= 0:
        return depth_m

    # Accept (1, 3, H, W) RGB in [0, 1] and (H, W) or (1, 1, H, W) metric depth.
    squeeze_out = depth_m.ndim == 2
    d4 = depth_m.unsqueeze(0).unsqueeze(0) if squeeze_out else depth_m
    d4 = d4.float().clamp(0.05, 200.0)
    p = 1.0 / d4  # inverse depth

    r = rgb_01[:, 0:1].float()
    g = rgb_01[:, 1:2].float()
    b = rgb_01[:, 2:3].float()

    mean_r = _box_mean(r, radius)
    mean_g = _box_mean(g, radius)
    mean_b = _box_mean(b, radius)

    var_rr = _box_mean(r * r, radius) - mean_r * mean_r + eps
    var_rg = _box_mean(r * g, radius) - mean_r * mean_g
    var_rb = _box_mean(r * b, radius) - mean_r * mean_b
    var_gg = _box_mean(g * g, radius) - mean_g * mean_g + eps
    var_gb = _box_mean(g * b, radius) - mean_g * mean_b
    var_bb = _box_mean(b * b, radius) - mean_b * mean_b + eps

    # Analytic symmetric 3x3 cofactor inverse computed once and reused across iterations.
    inv_rr = var_gg * var_bb - var_gb * var_gb
    inv_rg = var_gb * var_rb - var_rg * var_bb
    inv_rb = var_rg * var_gb - var_gg * var_rb
    inv_gg = var_rr * var_bb - var_rb * var_rb
    inv_gb = var_rb * var_rg - var_rr * var_gb
    inv_bb = var_rr * var_gg - var_rg * var_rg

    det = (var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb).clamp(min=1e-12)

    q_inv = p
    for _ in range(max(1, int(iterations))):
        mean_p = _box_mean(q_inv, radius)
        cov_rp = _box_mean(r * q_inv, radius) - mean_r * mean_p
        cov_gp = _box_mean(g * q_inv, radius) - mean_g * mean_p
        cov_bp = _box_mean(b * q_inv, radius) - mean_b * mean_p

        a_r = (inv_rr * cov_rp + inv_rg * cov_gp + inv_rb * cov_bp) / det
        a_g = (inv_rg * cov_rp + inv_gg * cov_gp + inv_gb * cov_bp) / det
        a_b = (inv_rb * cov_rp + inv_gb * cov_gp + inv_bb * cov_bp) / det
        b_term = mean_p - (a_r * mean_r + a_g * mean_g + a_b * mean_b)

        mean_ar = _box_mean(a_r, radius)
        mean_ag = _box_mean(a_g, radius)
        mean_ab = _box_mean(a_b, radius)
        mean_bt = _box_mean(b_term, radius)
        q_inv = (mean_ar * r + mean_ag * g + mean_ab * b + mean_bt).clamp(min=1.0 / 200.0, max=1.0 / 0.05)

    refined = (1.0 / q_inv).clamp(0.05, 200.0)
    return refined.squeeze(0).squeeze(0) if squeeze_out else refined


def refine_depth_map(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    *,
    radius: int = 8,
    eps: float = 1e-3,
    device: str | None = None,
) -> np.ndarray:
    """Refine a numpy metric depth map (meters) using the matching uint8 RGB frame."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(dev, dtype=torch.float32) / 255.0
    rgb_t = rgb_t.permute(2, 0, 1).unsqueeze(0)
    depth_t = torch.from_numpy(sanitize_depth_meters(depth_m)).to(dev)
    out = guided_depth_refine_tensor(rgb_t, depth_t, radius=radius, eps=eps)
    return out.cpu().numpy().astype(np.float32, copy=False)
