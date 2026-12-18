"""Debug visualization helpers for intermediate processing stages."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.braille_cv.config import VisualizationConfig
from src.braille_cv.io import InvalidImageError


_COLORMAP_LOOKUP = {
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
    "gray": None,
}


def _to_bgr_panel(
    image: np.ndarray,
    *,
    panel_width: int,
    panel_height: int,
    label: str,
    colormap: str,
) -> np.ndarray:
    """Convert a 2D/3D stage array into a labeled BGR tile of fixed dimensions."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise InvalidImageError(f"Cannot visualize empty or invalid stage '{label}'.")

    arr = image.copy()
    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            arr_f = arr.astype(np.float32)
            min_v = float(arr_f.min())
            max_v = float(arr_f.max())
            if max_v - min_v < 1e-8:
                u8 = np.full(arr_f.shape, 128, dtype=np.uint8)
            else:
                u8 = np.clip(
                    np.round((arr_f - min_v) * (255.0 / (max_v - min_v))),
                    0,
                    255,
                ).astype(np.uint8)
        else:
            u8 = arr

        cmap_id = _COLORMAP_LOOKUP.get(colormap.lower(), cv2.COLORMAP_INFERNO)
        if cmap_id is not None and image.dtype != np.uint8:
            bgr = cv2.applyColorMap(u8, cmap_id)
        else:
            bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        if arr.dtype != np.uint8:
            arr_f = np.clip(arr.astype(np.float32), 0.0, 255.0)
            if float(arr_f.max()) <= 1.0:
                arr_f = arr_f * 255.0
            arr = np.round(arr_f).astype(np.uint8)
        bgr = arr[:, :, :3].copy() if arr.shape[2] == 4 else arr
    else:
        raise InvalidImageError(f"Unsupported stage shape {arr.shape} for '{label}'.")

    h, w = bgr.shape[:2]
    scale = min(float(panel_width) / float(w), float(panel_height) / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    y_off = (panel_height - new_h) // 2
    x_off = (panel_width - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # Banner header for readable stage label
    cv2.rectangle(canvas, (0, 0), (panel_width, 26), (20, 20, 20), thickness=-1)
    cv2.putText(
        canvas,
        label[:42],
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_debug_grid(
    stages: dict[str, np.ndarray],
    config: VisualizationConfig,
) -> np.ndarray:
    """Render labeled intermediate processing stages into a BGR montage image.

    Writes the rendered montage to ``config.save_path`` only when configured.
    """
    if not stages:
        raise ValueError("stages dictionary must not be empty.")

    first = next(iter(stages.values()))
    fh, fw = first.shape[:2]
    panel_w = config.max_panel_width
    panel_h = max(120, int(round(panel_w * (float(fh) / float(max(1, fw))))))

    tiles = [
        _to_bgr_panel(
            arr,
            panel_width=panel_w,
            panel_height=panel_h,
            label=name,
            colormap=config.colormap,
        )
        for name, arr in stages.items()
    ]

    cols = min(config.cols, len(tiles))
    rows = int(np.ceil(len(tiles) / float(cols)))
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((panel_h, panel_w, 3), dtype=np.uint8))

    grid_rows = [
        np.hstack(tiles[r * cols : (r + 1) * cols])
        for r in range(rows)
    ]
    montage = np.vstack(grid_rows)

    if config.save_path is not None:
        out_path = Path(config.save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(out_path), montage)
        if not ok:
            raise OSError(f"Failed to write debug visualization to {out_path}")

    return montage
