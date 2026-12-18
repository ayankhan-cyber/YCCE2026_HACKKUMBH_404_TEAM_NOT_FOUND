"""Experimental illumination normalization and micro-shadow feature pipelines for Step 1.6."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


VALID_FEATURE_MODES = (
    "raw_grayscale",      # A: Original baseline preprocessing (1 channel)
    "illumination_norm",  # B: Illumination & local contrast normalization (1 channel)
    "micro_shadow",       # C: Multi-scale micro-shadow features without ill. norm (10 channels)
    "combined",           # D: Illumination normalization + micro-shadow features (10 channels)
)


@dataclass(frozen=True)
class ExpFeatureConfig:
    """Configuration for experimental illumination normalization and micro-shadow features."""

    mode: str = "combined"
    pre_smooth_sigma: float = 0.75
    bg_sigma: float = 9.0
    lcn_sigma: float = 8.0
    lcn_min_std: float = 0.02
    clahe_enabled: bool = True
    clahe_clip_limit: float = 1.5
    clahe_tile_grid_size: tuple[int, int] = (4, 4)
    grad_sigma_fine: float = 1.0
    grad_sigma_mid: float = 1.5
    grad_sigma_coarse: float = 2.0
    dog_sigmas: tuple[float, float] = (1.1, 3.2)
    texture_sigma: float = 3.0
    clip_value: float = 5.0
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.mode not in VALID_FEATURE_MODES:
            raise ValueError(
                f"Invalid mode '{self.mode}'. Expected one of {VALID_FEATURE_MODES}."
            )
        if self.pre_smooth_sigma < 0.0:
            raise ValueError("pre_smooth_sigma must be >= 0.")
        if self.bg_sigma <= 0.0 or self.lcn_sigma <= 0.0 or self.texture_sigma <= 0.0:
            raise ValueError("Gaussian sigmas must be positive.")
        if self.lcn_min_std <= 0.0 or self.eps <= 0.0:
            raise ValueError("lcn_min_std and eps must be positive.")
        if self.dog_sigmas[0] <= 0.0 or self.dog_sigmas[1] <= self.dog_sigmas[0]:
            raise ValueError("dog_sigmas must satisfy 0 < inner < outer.")

    @property
    def num_channels(self) -> int:
        if self.mode in ("raw_grayscale", "illumination_norm"):
            return 1
        return 10

    @property
    def channel_names(self) -> tuple[str, ...]:
        if self.mode == "raw_grayscale":
            return ("raw_grayscale",)
        if self.mode == "illumination_norm":
            return ("illumination_norm",)
        return (
            "base_intensity",
            "grad_x_fine",
            "grad_y_fine",
            "grad_mag_fine",
            "grad_x_coarse",
            "grad_y_coarse",
            "dir_45_mid",
            "dir_135_mid",
            "dog_relief",
            "local_texture_std",
        )


def _normalize_illumination_patch(patch_u8: np.ndarray, cfg: ExpFeatureConfig) -> np.ndarray:
    """Apply noise-stabilized background estimation, adaptive CLAHE, and LCN."""
    img = patch_u8.astype(np.float32) / 255.0

    # Gentle pre-smoothing suppresses high-frequency sensor/Gaussian noise without erasing 8-14 px dots
    if cfg.pre_smooth_sigma > 0.0:
        img_s = gaussian_filter(img, sigma=cfg.pre_smooth_sigma, mode="reflect").astype(np.float32)
    else:
        img_s = img

    # Background illumination estimation & safe division (centered around 0.5)
    bg = gaussian_filter(img_s, sigma=cfg.bg_sigma, mode="reflect").astype(np.float32)
    bg_norm = np.clip(0.5 * (img_s / np.maximum(bg, cfg.eps)), 0.0, 1.0)

    if cfg.clahe_enabled:
        u8 = np.clip(np.round(bg_norm * 255.0), 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=float(cfg.clahe_clip_limit),
            tileGridSize=tuple(int(v) for v in cfg.clahe_tile_grid_size),
        )
        work = clahe.apply(u8).astype(np.float32) / 255.0
    else:
        work = bg_norm

    # Local contrast normalization (LCN) for brightness & contrast invariance
    local_mean = gaussian_filter(work, sigma=cfg.lcn_sigma, mode="reflect").astype(np.float32)
    diff = work - local_mean
    local_var = gaussian_filter(np.square(diff), sigma=cfg.lcn_sigma, mode="reflect").astype(np.float32)
    local_std = np.sqrt(np.maximum(local_var, 0.0))
    lcn = diff / np.maximum(local_std, cfg.lcn_min_std)

    # Stable patch-level standardization
    p_mean = float(lcn.mean())
    p_std = float(lcn.std())
    z = (lcn - p_mean) / max(p_std, 1e-4)
    return np.clip(z, -cfg.clip_value, cfg.clip_value).astype(np.float32)


def _extract_multiscale_micro_shadow(
    base_img: np.ndarray,
    cfg: ExpFeatureConfig,
    *,
    scale_by_contrast: bool,
) -> np.ndarray:
    """Extract 10-channel multi-scale Gaussian derivative, directional shadow, and relief features."""
    # Multi-scale Gaussian derivatives (order=(y_order, x_order))
    gx_f = gaussian_filter(base_img, sigma=cfg.grad_sigma_fine, order=(0, 1), mode="reflect").astype(np.float32)
    gy_f = gaussian_filter(base_img, sigma=cfg.grad_sigma_fine, order=(1, 0), mode="reflect").astype(np.float32)
    gmag_f = np.sqrt(np.square(gx_f) + np.square(gy_f)).astype(np.float32)

    gx_c = gaussian_filter(base_img, sigma=cfg.grad_sigma_coarse, order=(0, 1), mode="reflect").astype(np.float32)
    gy_c = gaussian_filter(base_img, sigma=cfg.grad_sigma_coarse, order=(1, 0), mode="reflect").astype(np.float32)

    gx_m = gaussian_filter(base_img, sigma=cfg.grad_sigma_mid, order=(0, 1), mode="reflect").astype(np.float32)
    gy_m = gaussian_filter(base_img, sigma=cfg.grad_sigma_mid, order=(1, 0), mode="reflect").astype(np.float32)
    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    dir_45 = (gx_m + gy_m) * inv_sqrt2
    dir_135 = (-gx_m + gy_m) * inv_sqrt2

    s_in, s_out = cfg.dog_sigmas
    dog_relief = (
        gaussian_filter(base_img, sigma=s_in, mode="reflect")
        - gaussian_filter(base_img, sigma=s_out, mode="reflect")
    ).astype(np.float32)

    t_mean = gaussian_filter(base_img, sigma=cfg.texture_sigma, mode="reflect").astype(np.float32)
    t_var = np.maximum(
        gaussian_filter(np.square(base_img - t_mean), sigma=cfg.texture_sigma, mode="reflect"),
        0.0,
    )
    local_tex = np.sqrt(t_var).astype(np.float32)

    channels = [
        base_img,
        gx_f,
        gy_f,
        gmag_f,
        gx_c,
        gy_c,
        dir_45,
        dir_135,
        dog_relief,
        local_tex,
    ]
    if scale_by_contrast:
        scaled: list[np.ndarray] = []
        for ch in channels:
            std = float(ch.std())
            if std > 1e-4:
                norm_ch = (ch - float(ch.mean())) / std
            else:
                norm_ch = ch - float(ch.mean())
            scaled.append(np.clip(norm_ch, -cfg.clip_value, cfg.clip_value).astype(np.float32))
        channels = scaled

    stacked = np.stack(channels, axis=0).astype(np.float32)
    if not np.isfinite(stacked).all():
        raise FloatingPointError("Non-finite value in extracted experimental feature map.")
    return stacked


def transform_patch_uint8(patch_u8: np.ndarray, cfg: ExpFeatureConfig) -> np.ndarray:
    """Transform a 2D uint8 grayscale cell patch into (C, H, W) float32 tensor array."""
    if patch_u8.ndim != 2 or patch_u8.dtype != np.uint8:
        raise ValueError(f"Expected 2D uint8 patch, got shape={patch_u8.shape}, dtype={patch_u8.dtype}.")

    if cfg.mode == "raw_grayscale":
        arr = (patch_u8.astype(np.float32) / 255.0 - 0.5) / 0.5
        return arr[None, :, :].astype(np.float32)

    if cfg.mode == "illumination_norm":
        norm = _normalize_illumination_patch(patch_u8, cfg)
        return norm[None, :, :].astype(np.float32)

    if cfg.mode == "micro_shadow":
        raw_centered = (patch_u8.astype(np.float32) / 255.0 - 0.5) / 0.5
        return _extract_multiscale_micro_shadow(raw_centered, cfg, scale_by_contrast=False)

    if cfg.mode == "combined":
        norm = _normalize_illumination_patch(patch_u8, cfg)
        return _extract_multiscale_micro_shadow(norm, cfg, scale_by_contrast=True)

    raise ValueError(f"Unsupported mode: {cfg.mode}")
