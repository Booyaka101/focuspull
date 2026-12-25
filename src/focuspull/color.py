"""Scene-referred linear light and cinema log / ACES transfer curves."""

from __future__ import annotations

from typing import Literal

import torch

ColorSpace = Literal["srgb", "rec709", "slog3", "vlog", "apple_log", "acescct"]
VALID_COLOR_SPACES: tuple[ColorSpace, ...] = (
    "srgb",
    "rec709",
    "slog3",
    "vlog",
    "apple_log",
    "acescct",
)

# Official Apple Log white-paper constants (Apple Inc., 2023).
_APPLE_R0 = -0.05641088
_APPLE_RT = 0.01
_APPLE_C = 47.28711236
_APPLE_BETA = 0.00964052
_APPLE_GAMMA = 0.08550479
_APPLE_DELTA = 0.69336945
_APPLE_PT = _APPLE_C * (_APPLE_RT - _APPLE_R0) ** 2

# Official Panasonic V-Log constants.
_VLOG_CUT1 = 0.01
_VLOG_CUT2 = 0.181
_VLOG_B = 0.00873
_VLOG_C = 0.241514
_VLOG_D = 0.598206

# Official AMPAS ACEScct v1.0.3 constants.
_ACESCCT_CUT_LIN = 0.0078125
_ACESCCT_CUT_LOG = 0.155251141552511
_ACESCCT_A = 10.5402377416545
_ACESCCT_B = 0.0729055341958355


def to_linear(signal: torch.Tensor, color_space: ColorSpace = "srgb") -> torch.Tensor:
    """Convert normalized [0, 1] encoded video values into scene-referred linear light."""
    x = signal.float()
    if color_space == "srgb":
        return torch.where(x <= 0.04045, x / 12.92, torch.pow(((x + 0.055) / 1.055).clamp(min=0.0), 2.4))

    if color_space == "rec709":
        return torch.where(
            x < 0.081,
            x / 4.5,
            torch.pow(((x + 0.099) / 1.099).clamp(min=0.0), 1.0 / 0.45),
        )

    if color_space == "slog3":
        # Sony S-Log3 Technical Summary: 10-bit code cut at 171.2102946929 / 1023.
        cut = 171.2102946929 / 1023.0
        lin_lo = (x * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0)
        lin_hi = torch.pow(10.0, ((x * 1023.0 - 420.0) / 261.5)) * (0.18 + 0.01) - 0.01
        return torch.where(x >= cut, lin_hi, lin_lo)

    if color_space == "vlog":
        lin_lo = (x - 0.125) / 5.6
        lin_hi = torch.pow(10.0, (x - _VLOG_D) / _VLOG_C) - _VLOG_B
        return torch.where(x >= _VLOG_CUT2, lin_hi, lin_lo)

    if color_space == "apple_log":
        lin_lo = torch.sqrt((x / _APPLE_C).clamp(min=0.0)) + _APPLE_R0
        lin_hi = torch.pow(2.0, (x - _APPLE_DELTA) / _APPLE_GAMMA) - _APPLE_BETA
        return torch.where(x >= _APPLE_PT, lin_hi, lin_lo)

    if color_space == "acescct":
        lin_lo = (x - _ACESCCT_B) / _ACESCCT_A
        lin_hi = torch.pow(2.0, x * 17.52 - 9.72)
        return torch.where(x > _ACESCCT_CUT_LOG, lin_hi, lin_lo)

    raise ValueError(f"Unsupported color_space '{color_space}'. Expected one of {VALID_COLOR_SPACES}.")


def from_linear(linear: torch.Tensor, color_space: ColorSpace = "srgb") -> torch.Tensor:
    """Convert scene-referred linear light back into normalized [0, 1] encoded video values."""
    y = linear.float()
    if color_space == "srgb":
        c = y.clamp(min=0.0)
        out = torch.where(
            c <= 0.0031308,
            c * 12.92,
            1.055 * torch.pow(c.clamp(min=1e-8), 1.0 / 2.4) - 0.055,
        )
        return out.clamp(0.0, 1.0)

    if color_space == "rec709":
        c = y.clamp(min=0.0)
        out = torch.where(
            c < 0.018,
            c * 4.5,
            1.099 * torch.pow(c.clamp(min=1e-8), 0.45) - 0.099,
        )
        return out.clamp(0.0, 1.0)

    if color_space == "slog3":
        lo = (y * (171.2102946929 - 95.0) / 0.01125000 + 95.0) / 1023.0
        hi = (420.0 + torch.log10(((y + 0.01) / (0.18 + 0.01)).clamp(min=1e-6)) * 261.5) / 1023.0
        return torch.where(y >= 0.01125000, hi, lo).clamp(0.0, 1.0)

    if color_space == "vlog":
        lo = 5.6 * y + 0.125
        hi = _VLOG_C * torch.log10((y + _VLOG_B).clamp(min=1e-6)) + _VLOG_D
        return torch.where(y >= _VLOG_CUT1, hi, lo).clamp(0.0, 1.0)

    if color_space == "apple_log":
        lo = torch.where(y < _APPLE_R0, torch.zeros_like(y), _APPLE_C * (y - _APPLE_R0) ** 2)
        hi = _APPLE_GAMMA * torch.log2((y + _APPLE_BETA).clamp(min=1e-6)) + _APPLE_DELTA
        return torch.where(y >= _APPLE_RT, hi, lo).clamp(0.0, 1.0)

    if color_space == "acescct":
        lo = _ACESCCT_A * y + _ACESCCT_B
        hi = (torch.log2(y.clamp(min=1e-8)) + 9.72) / 17.52
        return torch.where(y > _ACESCCT_CUT_LIN, hi, lo).clamp(0.0, 1.0)

    raise ValueError(f"Unsupported color_space '{color_space}'. Expected one of {VALID_COLOR_SPACES}.")


def default_highlight_threshold(color_space: ColorSpace) -> float:
    """Scene-linear specular bloom threshold tuned for display-referred vs log spaces."""
    if color_space in ("slog3", "vlog", "apple_log", "acescct"):
        # Cinema log spaces preserve >1.0 scene-referred highlights (18% gray ~ 0.18).
        return 0.95
    return 0.85
