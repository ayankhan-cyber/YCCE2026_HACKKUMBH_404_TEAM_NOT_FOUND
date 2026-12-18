"""Grayscale conversion, aspect-preserving resize, and 4-point perspective correction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.braille_cv.config import PerspectiveConfig, ResizeConfig
from src.braille_cv.io import InvalidImageError, validate_image


class InvalidGeometryError(ValueError):
    """Raised when perspective corners or geometric parameters are degenerate."""


@dataclass(frozen=True)
class ResizeResult:
    """Output and scaling metadata from aspect-ratio-preserving resize."""

    image: np.ndarray
    scale_x: float
    scale_y: float
    original_size: tuple[int, int]  # (width, height)
    resized_size: tuple[int, int]   # (width, height) before optional padding
    pad_offset: tuple[int, int]     # (pad_left, pad_top)


@dataclass(frozen=True)
class PerspectiveResult:
    """Output and transform metadata from 4-point perspective correction."""

    image: np.ndarray
    homography: np.ndarray
    src_corners: np.ndarray
    dst_corners: np.ndarray
    output_size: tuple[int, int]  # (width, height)


def _to_uint8_image(image: np.ndarray) -> np.ndarray:
    """Convert uint8, uint16, or float image safely to uint8 [0, 255]."""
    if image.dtype == np.uint8:
        return image.copy()
    if image.dtype == np.uint16:
        return np.clip(np.round(image.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    arr = image.astype(np.float32, copy=True)
    max_val = float(arr.max())
    min_val = float(arr.min())
    if min_val >= 0.0 and max_val <= 1.0:
        arr = arr * 255.0
    elif min_val >= 0.0 and max_val <= 255.0:
        pass
    else:
        span = max_val - min_val
        arr = np.zeros_like(arr) if span < 1e-12 else (arr - min_val) * (255.0 / span)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def to_grayscale(image: np.ndarray, *, color_space: str = "BGR") -> np.ndarray:
    """Convert a validated 2D/3D image to 2D uint8 grayscale without mutating input.

    Args:
        image: Input image array (H, W) or (H, W, C) with C in {1, 3, 4}.
        color_space: Color channel order for 3/4-channel inputs ('BGR' or 'RGB').

    Returns:
        2D uint8 grayscale array of shape (H, W).
    """
    cs = color_space.upper()
    if cs not in ("BGR", "RGB"):
        raise ValueError(f"Unsupported color_space '{color_space}'; expected 'BGR' or 'RGB'.")

    safe = validate_image(image)
    safe_u8 = _to_uint8_image(safe)

    if safe_u8.ndim == 2:
        return safe_u8
    channels = safe_u8.shape[2]
    if channels == 1:
        return safe_u8[:, :, 0].copy()
    if channels == 3:
        code = cv2.COLOR_BGR2GRAY if cs == "BGR" else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(safe_u8, code)
    if channels == 4:
        code = cv2.COLOR_BGRA2GRAY if cs == "BGR" else cv2.COLOR_RGBA2GRAY
        return cv2.cvtColor(safe_u8, code)

    raise InvalidImageError(f"Unexpected channel count: {channels}")


def _resolve_cv2_interpolation(name: str, scale: float) -> int:
    mapping = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
    }
    if name == "auto":
        return cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return mapping[name]


def resize_aspect_preserving(image: np.ndarray, config: ResizeConfig) -> ResizeResult:
    """Resize an image while strictly preserving aspect ratio.

    Args:
        image: Input 2D or 3D image array.
        config: ResizeConfig controlling target edge, interpolation, and optional padding.

    Returns:
        ResizeResult with resized image and exact scaling/padding metadata.
    """
    safe = validate_image(image)
    orig_h, orig_w = safe.shape[:2]

    if not config.enabled:
        return ResizeResult(
            image=safe,
            scale_x=1.0,
            scale_y=1.0,
            original_size=(orig_w, orig_h),
            resized_size=(orig_w, orig_h),
            pad_offset=(0, 0),
        )

    if config.target_long_side is not None:
        scale = float(config.target_long_side) / float(max(orig_h, orig_w))
    else:
        assert config.target_short_side is not None
        scale = float(config.target_short_side) / float(min(orig_h, orig_w))

    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    interp = _resolve_cv2_interpolation(config.interpolation, scale)
    resized = cv2.resize(safe, (new_w, new_h), interpolation=interp)

    scale_x = float(new_w) / float(orig_w)
    scale_y = float(new_h) / float(orig_h)
    pad_left = 0
    pad_top = 0

    if config.pad_to_square:
        target_side = max(new_w, new_h)
        pad_w = target_side - new_w
        pad_h = target_side - new_h
        pad_left = pad_w // 2
        pad_top = pad_h // 2
        pad_right = pad_w - pad_left
        pad_bottom = pad_h - pad_top
        border_val = (
            config.pad_value
            if resized.ndim == 2
            else (config.pad_value,) * resized.shape[2]
        )
        resized = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=border_val,
        )

    return ResizeResult(
        image=resized,
        scale_x=scale_x,
        scale_y=scale_y,
        original_size=(orig_w, orig_h),
        resized_size=(new_w, new_h),
        pad_offset=(pad_left, pad_top),
    )


def order_quad_points(points: np.ndarray | tuple[tuple[float, float], ...]) -> np.ndarray:
    """Order 4 quadrilateral corners into [top-left, top-right, bottom-right, bottom-left].

    Validates that all 4 points are finite, distinct, and form a non-degenerate polygon.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise InvalidGeometryError(f"Expected corners shape (4, 2), got {pts.shape}.")
    if not np.isfinite(pts).all():
        raise InvalidGeometryError("Corner coordinates contain NaN or Inf.")

    # Reject duplicate or nearly coincident points
    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(pts[i] - pts[j])) < 1.0:
                raise InvalidGeometryError(
                    f"Corner points {i} and {j} are coincident or too close."
                )

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[int(np.argmin(s))]     # top-left
    ordered[2] = pts[int(np.argmax(s))]     # bottom-right
    ordered[1] = pts[int(np.argmin(diff))]  # top-right
    ordered[3] = pts[int(np.argmax(diff))]  # bottom-left

    # Ensure 4 unique indices were selected and polygon area is non-degenerate
    if len({int(np.argmin(s)), int(np.argmax(s)), int(np.argmin(diff)), int(np.argmax(diff))}) != 4:
        # Fallback: sort around centroid by polar angle
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        # Clockwise from top-left (-3pi/4)
        idx = np.argsort(angles)
        ordered = pts[idx]
        tl_idx = int(np.argmin(ordered.sum(axis=1)))
        ordered = np.roll(ordered, -tl_idx, axis=0)

    area = float(cv2.contourArea(ordered))
    if area < 16.0:
        raise InvalidGeometryError(
            f"Perspective quadrilateral is degenerate or collinear (area={area:.2f})."
        )
    return ordered


def correct_perspective(image: np.ndarray, config: PerspectiveConfig) -> PerspectiveResult:
    """Warp a document region using 4 configurable corner points.

    Args:
        image: Input 2D or 3D image array.
        config: PerspectiveConfig containing corner points and output sizing.

    Returns:
        PerspectiveResult with rectified image and homography matrix.
    """
    safe = validate_image(image)
    h, w = safe.shape[:2]

    if not config.enabled:
        identity = np.eye(3, dtype=np.float32)
        full_quad = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        return PerspectiveResult(
            image=safe,
            homography=identity,
            src_corners=full_quad,
            dst_corners=full_quad.copy(),
            output_size=(w, h),
        )

    assert config.corners is not None
    raw_pts = np.asarray(config.corners, dtype=np.float32)
    src = order_quad_points(raw_pts) if config.order_corners else raw_pts

    if not np.isfinite(src).all() or src.shape != (4, 2):
        raise InvalidGeometryError("Invalid source corner array.")

    if config.output_size is not None:
        out_w, out_h = config.output_size
    else:
        width_top = float(np.linalg.norm(src[1] - src[0]))
        width_bottom = float(np.linalg.norm(src[2] - src[3]))
        height_left = float(np.linalg.norm(src[3] - src[0]))
        height_right = float(np.linalg.norm(src[2] - src[1]))
        out_w = max(8, int(round(max(width_top, width_bottom))))
        out_h = max(8, int(round(max(height_left, height_right))))

    dst = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )

    homography = cv2.getPerspectiveTransform(src, dst)
    border_map = {
        "replicate": cv2.BORDER_REPLICATE,
        "constant": cv2.BORDER_CONSTANT,
        "reflect": cv2.BORDER_REFLECT_101,
    }
    border_val = (
        config.border_value
        if safe.ndim == 2
        else (config.border_value,) * safe.shape[2]
    )
    warped = cv2.warpPerspective(
        safe,
        homography,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_map[config.border_mode],
        borderValue=border_val,
    )

    return PerspectiveResult(
        image=warped,
        homography=homography.astype(np.float32),
        src_corners=src,
        dst_corners=dst,
        output_size=(out_w, out_h),
    )
