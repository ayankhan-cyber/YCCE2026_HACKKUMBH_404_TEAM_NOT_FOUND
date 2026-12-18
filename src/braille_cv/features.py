"""Directional gradient and local intensity micro-shadow feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.braille_cv.config import FeatureConfig
from src.braille_cv.io import InvalidImageError, validate_image


@dataclass(frozen=True)
class MicroShadowFeatures:
    """Container for extracted micro-shadow feature maps."""

    feature_map: np.ndarray          # Shape (H, W, C), float32
    channel_names: tuple[str, ...]
    channels: dict[str, np.ndarray]


def _to_unit_float32(gray: np.ndarray) -> np.ndarray:
    """Validate 2D grayscale image and scale safely to float32 [0.0, 1.0]."""
    safe = validate_image(gray)
    if safe.ndim != 2:
        raise InvalidImageError(
            f"Feature extraction requires a 2D grayscale image, got shape {safe.shape}."
        )
    if safe.dtype == np.uint8:
        return safe.astype(np.float32) / 255.0
    if safe.dtype == np.uint16:
        return safe.astype(np.float32) / 65535.0
    arr = safe.astype(np.float32, copy=True)
    max_val = float(arr.max())
    min_val = float(arr.min())
    if max_val > 1.0 and max_val <= 255.0 and min_val >= 0.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _sobel_scale_factor(ksize: int) -> float:
    """Normalize Sobel/Scharr derivative kernel gain to ~[-1, 1] for [0, 1] input."""
    if ksize == -1:  # Scharr: sum of positive weights = 16 -> 32 span
        return 1.0 / 16.0
    if ksize == 1:
        return 1.0 / 2.0
    return 1.0 / float(2 ** (2 * ksize - 3))


def extract_micro_shadow_features(
    gray: np.ndarray,
    config: FeatureConfig,
) -> MicroShadowFeatures:
    """Extract directional gradient and local intensity features for embossed dots.

    Designed to capture directional highlight-shadow transitions around raised
    embossments rather than assuming dark pixels alone correspond to dots.

    Channels produced:
        - ``intensity``: unit-scaled grayscale input [0, 1]
        - ``grad_deg_<angle>``: signed directional derivative for each configured angle
        - ``grad_abs_deg_<angle>``: directional edge magnitude for each configured angle
        - ``grad_magnitude``: isotropic gradient magnitude sqrt(gx^2 + gy^2)
        - ``local_mean``: local Gaussian intensity average
        - ``local_std``: local intensity standard deviation (contrast energy)
        - ``local_zscore``: local standardized deviation clipped to [-5, 5]
        - ``dog_response``: signed Difference-of-Gaussians (highlight vs. shadow polarity)
        - ``white_tophat``: bright local peaks above surrounding surface
        - ``black_hat``: dark local valleys/shadows below surrounding surface
    """
    img = _to_unit_float32(gray)
    ksize = int(config.gradient_kernel_size)
    scale = _sobel_scale_factor(ksize)

    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=ksize, scale=scale, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=ksize, scale=scale, borderType=cv2.BORDER_REFLECT_101)

    channels: dict[str, np.ndarray] = {"intensity": img}

    for deg in config.directions_deg:
        rad = np.deg2rad(float(deg))
        g_dir = (gx * float(np.cos(rad)) + gy * float(np.sin(rad))).astype(np.float32)
        label = f"{deg:g}".replace("-", "neg").replace(".", "_")
        channels[f"grad_deg_{label}"] = g_dir
        channels[f"grad_abs_deg_{label}"] = np.abs(g_dir).astype(np.float32)

    grad_mag = np.sqrt(np.square(gx) + np.square(gy)).astype(np.float32)
    channels["grad_magnitude"] = grad_mag

    local_mean = gaussian_filter(img, sigma=config.local_stats_sigma, mode="reflect").astype(np.float32)
    local_sq_mean = gaussian_filter(np.square(img), sigma=config.local_stats_sigma, mode="reflect").astype(np.float32)
    local_var = np.maximum(local_sq_mean - np.square(local_mean), 0.0)
    local_std = np.sqrt(local_var).astype(np.float32)
    local_zscore = np.clip(
        (img - local_mean) / (local_std + config.eps),
        -5.0,
        5.0,
    ).astype(np.float32)

    s_in, s_out = config.dog_sigmas
    dog = (
        gaussian_filter(img, sigma=s_in, mode="reflect")
        - gaussian_filter(img, sigma=s_out, mode="reflect")
    ).astype(np.float32)

    mk = int(config.morph_top_black_hat_size)
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    white_tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, morph_kernel).astype(np.float32)
    black_hat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, morph_kernel).astype(np.float32)

    channels["local_mean"] = local_mean
    channels["local_std"] = local_std
    channels["local_zscore"] = local_zscore
    channels["dog_response"] = dog
    channels["white_tophat"] = white_tophat
    channels["black_hat"] = black_hat

    if config.normalize_channels:
        normalized: dict[str, np.ndarray] = {}
        for name, arr in channels.items():
            mean = float(arr.mean())
            std = float(arr.std())
            if std < config.eps:
                normalized[name] = np.zeros_like(arr, dtype=np.float32)
            else:
                normalized[name] = np.clip((arr - mean) / std, -5.0, 5.0).astype(np.float32)
        channels = normalized

    channel_names = tuple(channels.keys())
    feature_map = np.stack([channels[name] for name in channel_names], axis=-1).astype(np.float32)

    if not np.isfinite(feature_map).all():
        raise FloatingPointError("Non-finite values encountered in extracted micro-shadow features.")

    return MicroShadowFeatures(
        feature_map=feature_map,
        channel_names=channel_names,
        channels=channels,
    )
