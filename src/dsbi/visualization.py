"""Annotation overlay visualization utility for DSBI recto and verso samples."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.braille_cv.io import InvalidImageError, validate_image
from src.dsbi.decoder import DSBIAnnotation, deskew_dsbi_image


# BGR colors chosen so recto and verso are immediately distinguishable
_SIDE_STYLES = {
    "recto": {
        "grid_color": (80, 180, 80),     # Green
        "box_color": (40, 140, 40),
        "dot_color": (0, 230, 0),        # Bright green
        "banner_bg": (20, 70, 20),
    },
    "verso": {
        "grid_color": (200, 110, 40),    # Blue-amber / teal contrast
        "box_color": (210, 80, 180),     # Magenta
        "dot_color": (0, 165, 255),      # Bright orange
        "banner_bg": (85, 35, 70),
    },
}


def visualize_dsbi_sample(
    image: np.ndarray,
    annotation: DSBIAnnotation,
    *,
    image_is_deskewed: bool = False,
    show_grid: bool = True,
    show_dots: bool = True,
    output_path: str | Path | None = None,
) -> np.ndarray:
    """Render DSBI cell grid lines and active dot markers onto a page image.

    If ``image_is_deskewed`` is False and the annotation specifies a skew angle,
    the original image is first deskewed via ``deskew_dsbi_image`` so overlaid
    ``v_lines`` / ``h_lines`` and dot markers match the verified annotation frame.
    """
    safe = validate_image(image)
    if safe.ndim == 2:
        canvas = cv2.cvtColor(safe, cv2.COLOR_GRAY2BGR)
    elif safe.shape[2] == 3:
        canvas = safe.copy()
    elif safe.shape[2] == 4:
        canvas = safe[:, :, :3].copy()
    else:
        raise InvalidImageError(f"Unsupported channel count for visualization: {safe.shape}")

    if not image_is_deskewed and not annotation.is_empty and annotation.skew_angle_deg is not None:
        canvas = deskew_dsbi_image(canvas, annotation.skew_angle_deg)

    style = _SIDE_STYLES.get(annotation.side, _SIDE_STYLES["recto"])
    h, w = canvas.shape[:2]

    if not annotation.is_empty:
        if show_grid:
            for x in annotation.v_lines:
                xi = int(round(x))
                if 0 <= xi < w:
                    cv2.line(canvas, (xi, 0), (xi, h - 1), style["grid_color"], 1)
            for y in annotation.h_lines:
                yi = int(round(y))
                if 0 <= yi < h:
                    cv2.line(canvas, (0, yi), (w - 1, yi), style["grid_color"], 1)

        if show_dots:
            for cell in annotation.cells:
                x0, y0, x1, y1 = annotation.cell_box(cell.row, cell.col)
                cv2.rectangle(
                    canvas,
                    (int(round(x0)) - 2, int(round(y0)) - 2),
                    (int(round(x1)) + 2, int(round(y1)) + 2),
                    style["box_color"],
                    1,
                )
                for dx, dy, val in annotation.cell_dot_coordinates(cell):
                    if val == 1:
                        cv2.circle(
                            canvas,
                            (int(round(dx)), int(round(dy))),
                            radius=4,
                            color=style["dot_color"],
                            thickness=-1,
                        )

    # Top banner clearly distinguishing recto vs verso
    cv2.rectangle(canvas, (0, 0), (w, 36), style["banner_bg"], thickness=-1)
    status = "EMPTY" if annotation.is_empty else f"cells={len(annotation.cells)} angle={annotation.skew_angle_deg}"
    banner_text = f"SIDE: {annotation.side.upper()} | {status}"
    cv2.putText(
        canvas,
        banner_text,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), canvas):
            raise OSError(f"Failed to write DSBI visualization image: {out}")

    return canvas
