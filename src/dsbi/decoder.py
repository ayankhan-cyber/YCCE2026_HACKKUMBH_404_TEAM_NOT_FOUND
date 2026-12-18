"""DSBI annotation decoder and geometry alignment helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np


VALID_SIDES = ("recto", "verso")


class DSBIAnnotationError(ValueError):
    """Raised when a DSBI annotation file fails structural or value validation."""

    def __init__(
        self,
        message: str,
        *,
        file_path: str | Path = "<memory>",
        line_number: int | None = None,
    ) -> None:
        self.file_path = str(file_path)
        self.line_number = line_number
        self.detail = message
        loc = f"{self.file_path}:{line_number}" if line_number is not None else self.file_path
        super().__init__(f"{loc}: {message}")


@dataclass(frozen=True)
class DSBICellAnnotation:
    """Single annotated 6-dot Braille cell from a DSBI annotation file.

    Dot order follows DSBI's cell diagram:
        dots[0..2] = left column top-to-bottom (dots 1, 2, 3)
        dots[3..5] = right column top-to-bottom (dots 4, 5, 6)
    """

    row: int
    col: int
    dots: tuple[int, int, int, int, int, int]

    @property
    def active_dots(self) -> tuple[int, ...]:
        """Return 1-based Braille dot indices (1..6) that are active."""
        return tuple(i + 1 for i, val in enumerate(self.dots) if val == 1)

    @property
    def bitmask(self) -> int:
        """Return 6-bit integer bitmask with dot 1 at LSB."""
        mask = 0
        for i, val in enumerate(self.dots):
            if val:
                mask |= 1 << i
        return mask


@dataclass(frozen=True)
class DSBIAnnotation:
    """Structured representation of one DSBI (+recto.txt or +verso.txt) file."""

    source_path: Path | None
    side: str
    is_empty: bool
    skew_angle_deg: float | None
    v_lines: tuple[float, ...]
    h_lines: tuple[float, ...]
    cells: tuple[DSBICellAnnotation, ...]
    warnings: tuple[str, ...] = ()

    @property
    def num_cell_rows(self) -> int:
        return len(self.h_lines) // 3

    @property
    def num_cell_cols(self) -> int:
        return len(self.v_lines) // 2

    @property
    def grid_shape(self) -> tuple[int, int]:
        return (self.num_cell_rows, self.num_cell_cols)

    def cell_box(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Return (x_left, y_top, x_right, y_bottom) in de-skewed pixel coordinates."""
        if self.is_empty:
            raise ValueError("Cannot compute cell_box for an empty DSBI annotation.")
        if not (1 <= row <= self.num_cell_rows):
            raise IndexError(f"row={row} out of bounds [1, {self.num_cell_rows}]")
        if not (1 <= col <= self.num_cell_cols):
            raise IndexError(f"col={col} out of bounds [1, {self.num_cell_cols}]")
        v_base = 2 * (col - 1)
        h_base = 3 * (row - 1)
        return (
            self.v_lines[v_base],
            self.h_lines[h_base],
            self.v_lines[v_base + 1],
            self.h_lines[h_base + 2],
        )

    def cell_dot_coordinates(
        self,
        cell: DSBICellAnnotation,
    ) -> tuple[tuple[float, float, int], ...]:
        """Return ((x, y, dot_value), ...) for dots 1..6 in de-skewed coordinates."""
        if self.is_empty:
            raise ValueError("Cannot compute dot coordinates for an empty DSBI annotation.")
        v_base = 2 * (cell.col - 1)
        h_base = 3 * (cell.row - 1)
        x_left = self.v_lines[v_base]
        x_right = self.v_lines[v_base + 1]
        y_top, y_mid, y_bot = (
            self.h_lines[h_base],
            self.h_lines[h_base + 1],
            self.h_lines[h_base + 2],
        )
        coords = (
            (x_left, y_top, cell.dots[0]),
            (x_left, y_mid, cell.dots[1]),
            (x_left, y_bot, cell.dots[2]),
            (x_right, y_top, cell.dots[3]),
            (x_right, y_mid, cell.dots[4]),
            (x_right, y_bot, cell.dots[5]),
        )
        return coords


def infer_side_from_filename(path: str | Path) -> str:
    """Infer 'recto' or 'verso' from a DSBI image or annotation filename."""
    stem = Path(path).stem
    if stem.endswith("+recto"):
        return "recto"
    if stem.endswith("+verso"):
        return "verso"
    raise ValueError(
        f"Cannot infer DSBI side ('+recto' or '+verso') from filename: {path}"
    )


def _parse_float_tokens(
    line: str,
    *,
    field_name: str,
    file_path: str | Path,
    line_number: int,
) -> tuple[float, ...]:
    tokens = line.split()
    if not tokens:
        raise DSBIAnnotationError(
            f"Expected {field_name} coordinates, found blank line.",
            file_path=file_path,
            line_number=line_number,
        )
    values: list[float] = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise DSBIAnnotationError(
                f"Invalid float token '{tok}' in {field_name}.",
                file_path=file_path,
                line_number=line_number,
            ) from exc
        if not math.isfinite(val):
            raise DSBIAnnotationError(
                f"Non-finite coordinate '{tok}' in {field_name}.",
                file_path=file_path,
                line_number=line_number,
            )
        if val < 0.0:
            raise DSBIAnnotationError(
                f"Negative coordinate {val} in {field_name}.",
                file_path=file_path,
                line_number=line_number,
            )
        values.append(val)
    return tuple(values)


def parse_dsbi_annotation_text(
    text: str,
    *,
    side: str,
    source_path: Path | None = None,
    source_name: str = "<memory>",
    strict_monotonic: bool = False,
    strict_bounds: tuple[int, int] | None = None,
) -> DSBIAnnotation:
    """Parse raw DSBI annotation text into a validated DSBIAnnotation object."""
    if side not in VALID_SIDES:
        raise ValueError(f"Invalid side '{side}'; expected one of {VALID_SIDES}.")

    loc_name = str(source_path) if source_path is not None else source_name
    raw_lines = text.splitlines()
    non_empty: list[tuple[int, str]] = [
        (idx, ln.strip()) for idx, ln in enumerate(raw_lines, start=1) if ln.strip()
    ]

    if not non_empty:
        return DSBIAnnotation(
            source_path=source_path,
            side=side,
            is_empty=True,
            skew_angle_deg=None,
            v_lines=(),
            h_lines=(),
            cells=(),
            warnings=(),
        )

    if len(non_empty) < 3:
        last_line_no = non_empty[-1][0]
        raise DSBIAnnotationError(
            f"Incomplete DSBI header: expected 3 header lines (angle, v_lines, h_lines), found {len(non_empty)}.",
            file_path=loc_name,
            line_number=last_line_no,
        )

    ang_ln, ang_text = non_empty[0]
    try:
        skew_angle = float(ang_text)
    except ValueError as exc:
        raise DSBIAnnotationError(
            f"Invalid skew angle '{ang_text}'.",
            file_path=loc_name,
            line_number=ang_ln,
        ) from exc
    if not math.isfinite(skew_angle):
        raise DSBIAnnotationError(
            f"Non-finite skew angle '{ang_text}'.",
            file_path=loc_name,
            line_number=ang_ln,
        )

    v_ln, v_text = non_empty[1]
    v_lines = _parse_float_tokens(
        v_text,
        field_name="v_lines",
        file_path=loc_name,
        line_number=v_ln,
    )
    if len(v_lines) < 2 or len(v_lines) % 2 != 0:
        raise DSBIAnnotationError(
            f"v_lines count must be a positive even integer, got {len(v_lines)}.",
            file_path=loc_name,
            line_number=v_ln,
        )

    h_ln, h_text = non_empty[2]
    h_lines = _parse_float_tokens(
        h_text,
        field_name="h_lines",
        file_path=loc_name,
        line_number=h_ln,
    )
    if len(h_lines) < 3 or len(h_lines) % 3 != 0:
        raise DSBIAnnotationError(
            f"h_lines count must be a positive multiple of 3, got {len(h_lines)}.",
            file_path=loc_name,
            line_number=h_ln,
        )

    warnings: list[str] = []

    v_inversions = [
        (i, v_lines[i], v_lines[i + 1])
        for i in range(len(v_lines) - 1)
        if v_lines[i] >= v_lines[i + 1]
    ]
    if v_inversions:
        msg = f"Non-increasing v_lines at indices {v_inversions}"
        if strict_monotonic:
            raise DSBIAnnotationError(msg, file_path=loc_name, line_number=v_ln)
        warnings.append(f"line {v_ln}: {msg}")

    h_inversions = [
        (i, h_lines[i], h_lines[i + 1])
        for i in range(len(h_lines) - 1)
        if h_lines[i] >= h_lines[i + 1]
    ]
    if h_inversions:
        msg = f"Non-increasing h_lines at indices {h_inversions}"
        if strict_monotonic:
            raise DSBIAnnotationError(msg, file_path=loc_name, line_number=h_ln)
        warnings.append(f"line {h_ln}: {msg}")

    if strict_bounds is not None:
        max_w, max_h = strict_bounds
        if max(v_lines) > float(max_w):
            raise DSBIAnnotationError(
                f"v_lines max {max(v_lines)} exceeds image width {max_w}.",
                file_path=loc_name,
                line_number=v_ln,
            )
        if max(h_lines) > float(max_h):
            raise DSBIAnnotationError(
                f"h_lines max {max(h_lines)} exceeds image height {max_h}.",
                file_path=loc_name,
                line_number=h_ln,
            )

    n_rows = len(h_lines) // 3
    n_cols = len(v_lines) // 2
    cells: list[DSBICellAnnotation] = []
    seen_rc: set[tuple[int, int]] = set()

    for line_no, cell_text in non_empty[3:]:
        parts = cell_text.split()
        if len(parts) != 8:
            raise DSBIAnnotationError(
                f"Expected 8 integer tokens (row col d1..d6), got {len(parts)}.",
                file_path=loc_name,
                line_number=line_no,
            )
        ints: list[int] = []
        for tok in parts:
            try:
                ints.append(int(tok))
            except ValueError as exc:
                raise DSBIAnnotationError(
                    f"Non-integer token '{tok}' in cell record.",
                    file_path=loc_name,
                    line_number=line_no,
                ) from exc

        row, col = ints[0], ints[1]
        dots_list = ints[2:]
        if not (1 <= row <= n_rows):
            raise DSBIAnnotationError(
                f"Cell row {row} out of range [1, {n_rows}].",
                file_path=loc_name,
                line_number=line_no,
            )
        if not (1 <= col <= n_cols):
            raise DSBIAnnotationError(
                f"Cell col {col} out of range [1, {n_cols}].",
                file_path=loc_name,
                line_number=line_no,
            )
        if any(d not in (0, 1) for d in dots_list):
            raise DSBIAnnotationError(
                f"Invalid dot indicator(s) {dots_list}; expected binary 0 or 1.",
                file_path=loc_name,
                line_number=line_no,
            )
        if (row, col) in seen_rc:
            raise DSBIAnnotationError(
                f"Duplicate cell record at (row={row}, col={col}).",
                file_path=loc_name,
                line_number=line_no,
            )
        seen_rc.add((row, col))
        dots_tuple = (
            dots_list[0],
            dots_list[1],
            dots_list[2],
            dots_list[3],
            dots_list[4],
            dots_list[5],
        )
        cells.append(DSBICellAnnotation(row=row, col=col, dots=dots_tuple))

    return DSBIAnnotation(
        source_path=source_path,
        side=side,
        is_empty=False,
        skew_angle_deg=skew_angle,
        v_lines=v_lines,
        h_lines=h_lines,
        cells=tuple(cells),
        warnings=tuple(warnings),
    )


def parse_dsbi_annotation(
    path: str | Path,
    *,
    side: str | None = None,
    strict_monotonic: bool = False,
    strict_bounds: tuple[int, int] | None = None,
) -> DSBIAnnotation:
    """Load and parse a DSBI annotation file from disk."""
    ann_path = Path(path)
    if not ann_path.exists():
        raise FileNotFoundError(f"DSBI annotation file does not exist: {ann_path}")
    if not ann_path.is_file():
        raise FileNotFoundError(f"DSBI annotation path is not a file: {ann_path}")

    resolved_side = side if side is not None else infer_side_from_filename(ann_path)
    text = ann_path.read_text(encoding="utf-8")
    return parse_dsbi_annotation_text(
        text,
        side=resolved_side,
        source_path=ann_path,
        strict_monotonic=strict_monotonic,
        strict_bounds=strict_bounds,
    )


def deskew_dsbi_image(image: np.ndarray, skew_angle_deg: float) -> np.ndarray:
    """Deskew an original DSBI scan to match the (+recto/+verso) annotation frame.

    Matches upstream DSBI ``imageRotate(src, dst, -angle)`` where ``angle > 0``
    indicates clockwise dot skew, requiring a counter-clockwise rotation of
    ``+skew_angle_deg`` in ``cv2.getRotationMatrix2D`` with C-style integer
    truncation of the expanded canvas dimensions.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy.ndarray.")
    if not math.isfinite(skew_angle_deg):
        raise ValueError(f"skew_angle_deg must be finite, got {skew_angle_deg}.")

    h, w = image.shape[:2]
    rad = float(skew_angle_deg) * math.pi / 180.0
    a = abs(math.sin(rad))
    b = abs(math.cos(rad))
    out_w = max(1, int(h * a + w * b))
    out_h = max(1, int(w * a + h * b))

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(skew_angle_deg), 1.0)
    mat[0, 2] += int(round((out_w - w) / 2.0))
    mat[1, 2] += int(round((out_h - h) / 2.0))

    border_val = 255 if image.ndim == 2 else (255,) * image.shape[2]
    return cv2.warpAffine(
        image,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
