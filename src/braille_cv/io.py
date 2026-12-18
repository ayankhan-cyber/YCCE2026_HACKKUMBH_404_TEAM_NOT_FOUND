"""Image loading and strict validation utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class InvalidImageError(ValueError):
    """Raised when an image array fails structural, dtype, or numerical checks."""


class ImageLoadError(OSError):
    """Raised when an image file cannot be read or decoded from disk."""


_SUPPORTED_DTYPES = (np.uint8, np.uint16, np.float32, np.float64)


def validate_image(
    image: np.ndarray,
    *,
    min_dim: int = 8,
    max_dim: int = 20000,
) -> np.ndarray:
    """Validate an in-memory image array and return a defensive copy.

    Args:
        image: Input NumPy array in 2D (H, W) or 3D (H, W, C) format.
        min_dim: Minimum allowed height and width in pixels.
        max_dim: Maximum allowed height and width in pixels.

    Returns:
        A contiguous copy of the validated image so caller data is never mutated.
    """
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(f"Expected numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0:
        raise InvalidImageError("Image array is empty.")
    if image.ndim not in (2, 3):
        raise InvalidImageError(f"Expected 2D or 3D image, got {image.ndim}D shape {image.shape}.")

    height, width = image.shape[:2]
    if height < min_dim or width < min_dim:
        raise InvalidImageError(
            f"Image dimensions ({height}x{width}) are below minimum ({min_dim}x{min_dim})."
        )
    if height > max_dim or width > max_dim:
        raise InvalidImageError(
            f"Image dimensions ({height}x{width}) exceed maximum ({max_dim}x{max_dim})."
        )

    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise InvalidImageError(
            f"Unsupported channel count {image.shape[2]}; expected 1, 3, or 4 channels."
        )

    if image.dtype.type not in _SUPPORTED_DTYPES:
        raise InvalidImageError(
            f"Unsupported dtype '{image.dtype}'; expected uint8, uint16, float32, or float64."
        )

    if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
        raise InvalidImageError("Floating-point image contains NaN or Inf values.")

    return np.ascontiguousarray(image.copy())


def load_image(
    source: str | Path | np.ndarray,
    *,
    min_dim: int = 8,
    max_dim: int = 20000,
) -> np.ndarray:
    """Load an image from disk or validate an array, preserving original files/arrays.

    Args:
        source: File path or NumPy image array.
        min_dim: Minimum allowed height and width in pixels.
        max_dim: Maximum allowed height and width in pixels.

    Returns:
        Validated defensive copy of the image array.
    """
    if isinstance(source, np.ndarray):
        return validate_image(source, min_dim=min_dim, max_dim=max_dim)

    if not isinstance(source, (str, Path)):
        raise InvalidImageError(
            f"Expected str, pathlib.Path, or numpy.ndarray, got {type(source).__name__}."
        )

    path = Path(source)
    if not path.exists():
        raise ImageLoadError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise ImageLoadError(f"Image path is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise ImageLoadError(f"Image file is empty (0 bytes): {path}")

    decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ImageLoadError(f"OpenCV failed to decode image file: {path}")

    return validate_image(decoded, min_dim=min_dim, max_dim=max_dim)
