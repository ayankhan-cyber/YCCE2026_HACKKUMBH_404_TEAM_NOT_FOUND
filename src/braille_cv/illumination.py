"""Illumination normalization and local contrast enhancement (CLAHE)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.braille_cv.config import IlluminationConfig
from src.braille_cv.io import InvalidImageError, validate_image


def _validate_2d_gray_float(gray: np.ndarray) -> np.ndarray:
    """Validate a 2D grayscale array and return float32 scaled to [0.0, 1.0]."""
    safe = validate_image(gray)
    if safe.ndim != 2:
        raise InvalidImageError(
            f"Illumination functions require a 2D grayscale image, got shape {safe.shape}."
        )
    if safe.dtype == np.uint8:
        return safe.astype(np.float32) / 255.0
    if safe.dtype == np.uint16:
        return safe.astype(np.float32) / 65535.0
    arr = safe.astype(np.float32, copy=True)
    max_val = float(arr.max())
    if max_val > 1.0 and max_val <= 255.0 and float(arr.min()) >= 0.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def normalize_illumination(gray: np.ndarray, config: IlluminationConfig) -> np.ndarray:
    """Normalize low-frequency illumination gradients without mutating the input.

    Supported methods:
        - ``gaussian_divide``: Divides image by a smooth SciPy Gaussian background
          field and centers around 0.5 for numerical stability on flat regions.
        - ``morphological_bg``: Estimates background via morphological closing and
          applies background division.
        - ``retinex_ssr``: Log-domain Single-Scale Retinex relative to a Gaussian
          surround field, mapped smoothly to [0.0, 1.0].
        - ``none``: Returns float32 [0.0, 1.0] grayscale unchanged.

    Returns:
        2D float32 array in [0.0, 1.0].
    """
    img = _validate_2d_gray_float(gray)

    if config.method == "none":
        return img

    if config.method == "gaussian_divide":
        bg = gaussian_filter(img, sigma=config.sigma, mode="reflect")
        norm = 0.5 * (img / np.maximum(bg, config.eps))
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    if config.method == "morphological_bg":
        k = config.morph_kernel_size
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        bg_smooth = gaussian_filter(bg, sigma=max(1.0, k / 6.0), mode="reflect")
        norm = 0.5 * (img / np.maximum(bg_smooth, config.eps))
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    if config.method == "retinex_ssr":
        bg = gaussian_filter(img, sigma=config.sigma, mode="reflect")
        log_diff = np.log(img + config.eps) - np.log(np.maximum(bg, 0.0) + config.eps)
        # Centered affine/tanh-like compression preserves contrast without NaN on flat regions
        mapped = 0.5 + 0.5 * np.tanh(log_diff)
        return np.clip(mapped, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unsupported illumination method: {config.method}")


def apply_clahe(gray: np.ndarray, config: IlluminationConfig) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to grayscale input.

    Args:
        gray: 2D grayscale array (uint8 [0, 255] or float32 [0.0, 1.0]).
        config: IlluminationConfig holding CLAHE parameters.

    Returns:
        2D uint8 grayscale image in [0, 255].
    """
    safe = validate_image(gray)
    if safe.ndim != 2:
        raise InvalidImageError(
            f"CLAHE requires a 2D grayscale image, got shape {safe.shape}."
        )

    if safe.dtype == np.uint8:
        u8 = safe
    elif safe.dtype == np.uint16:
        u8 = np.clip(np.round(safe.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    else:
        arr = safe.astype(np.float32)
        if float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0:
            arr = arr * 255.0
        u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)

    if not config.clahe_enabled:
        return u8

    clahe = cv2.createCLAHE(
        clipLimit=float(config.clahe_clip_limit),
        tileGridSize=tuple(int(v) for v in config.clahe_tile_grid_size),
    )
    return clahe.apply(u8)
