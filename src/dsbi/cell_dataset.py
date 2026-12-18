"""Cell-level patch extraction dataset for 6-dot Braille recognition on DSBI."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.braille_cv.geometry import to_grayscale
from src.braille_cv.io import load_image
from src.dsbi.decoder import VALID_SIDES, deskew_dsbi_image, parse_dsbi_annotation
from src.dsbi.splits import DSBIPageRecord


@dataclass(frozen=True)
class CellCropConfig:
    """Configuration for extracting normalized 6-dot Braille cell crops."""

    sides: tuple[str, ...] = ("recto",)
    image_mode: str = "original_deskewed"  # 'original_deskewed' or 'deskewed'
    pad_x_frac: float = 0.45
    pad_y_frac: float = 0.25
    output_size: tuple[int, int] = (64, 48)  # (height, width)
    grayscale: bool = True
    normalize: bool = True
    strict_monotonic: bool = False

    def __post_init__(self) -> None:
        if not self.sides or any(s not in VALID_SIDES for s in self.sides):
            raise ValueError(f"sides must be a non-empty subset of {VALID_SIDES}.")
        if self.image_mode not in ("original_deskewed", "deskewed"):
            raise ValueError(
                "image_mode for cell extraction must be 'original_deskewed' or 'deskewed'."
            )
        if self.pad_x_frac < 0.0 or self.pad_y_frac < 0.0:
            raise ValueError("Padding fractions must be non-negative.")
        oh, ow = self.output_size
        if oh <= 8 or ow <= 8:
            raise ValueError("output_size (height, width) must be > 8.")


@dataclass(frozen=True)
class DSBICellSample:
    """Single extracted cell metadata and 6-dot binary label tuple."""

    page_id: str
    book_name: str
    side: str
    row: int
    col: int
    box_xyxy: tuple[float, float, float, float]
    dots: tuple[int, int, int, int, int, int]
    cache_key: tuple[str, str]


class DSBICellDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset yielding normalized cell patches and 6 binary dot labels."""

    def __init__(
        self,
        pages: Sequence[DSBIPageRecord],
        *,
        config: CellCropConfig | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.config = config or CellCropConfig()
        self.transform = transform

        self._page_images: dict[tuple[str, str], np.ndarray] = {}
        samples: list[DSBICellSample] = []

        for page in pages:
            orig_img: np.ndarray | None = None
            for side in self.config.sides:
                ann_path = (
                    page.recto_annotation_path
                    if side == "recto"
                    else page.verso_annotation_path
                )
                ann = parse_dsbi_annotation(
                    ann_path,
                    side=side,
                    strict_monotonic=self.config.strict_monotonic,
                )
                if ann.is_empty or not ann.cells:
                    continue

                if self.config.image_mode == "deskewed":
                    deskew_path = (
                        page.recto_image_path if side == "recto" else page.verso_image_path
                    )
                    side_img = load_image(deskew_path)
                else:
                    if orig_img is None:
                        orig_img = load_image(page.original_image_path)
                    assert ann.skew_angle_deg is not None
                    side_img = deskew_dsbi_image(orig_img, ann.skew_angle_deg)

                if self.config.grayscale:
                    side_img = to_grayscale(side_img, color_space="BGR")

                cache_key = (page.page_id, side)
                self._page_images[cache_key] = side_img

                for cell in ann.cells:
                    x0, y0, x1, y1 = ann.cell_box(cell.row, cell.col)
                    if x1 <= x0 or y1 <= y0:
                        raise ValueError(
                            f"Degenerate cell box {(x0, y0, x1, y1)} in {page.page_id} ({side}) "
                            f"row={cell.row} col={cell.col}."
                        )
                    samples.append(
                        DSBICellSample(
                            page_id=page.page_id,
                            book_name=page.book_name,
                            side=side,
                            row=cell.row,
                            col=cell.col,
                            box_xyxy=(x0, y0, x1, y1),
                            dots=cell.dots,
                            cache_key=cache_key,
                        )
                    )

        self.samples: tuple[DSBICellSample, ...] = tuple(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def _extract_patch(self, sample: DSBICellSample) -> np.ndarray:
        img = self._page_images[sample.cache_key]
        img_h, img_w = img.shape[:2]
        x0, y0, x1, y1 = sample.box_xyxy
        cell_w = x1 - x0
        cell_h = y1 - y0
        pad_x = cell_w * self.config.pad_x_frac
        pad_y = cell_h * self.config.pad_y_frac

        req_x0 = int(round(x0 - pad_x))
        req_y0 = int(round(y0 - pad_y))
        req_x1 = int(round(x1 + pad_x))
        req_y1 = int(round(y1 + pad_y))

        # Clamp and replicate border if padded crop extends outside page boundary
        pad_left = max(0, -req_x0)
        pad_top = max(0, -req_y0)
        pad_right = max(0, req_x1 - img_w)
        pad_bottom = max(0, req_y1 - img_h)

        cx0 = max(0, req_x0)
        cy0 = max(0, req_y0)
        cx1 = min(img_w, req_x1)
        cy1 = min(img_h, req_y1)
        patch = img[cy0:cy1, cx0:cx1]

        if pad_left or pad_top or pad_right or pad_bottom:
            patch = cv2.copyMakeBorder(
                patch,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REPLICATE,
            )

        out_h, out_w = self.config.output_size
        interp = (
            cv2.INTER_AREA
            if (patch.shape[0] > out_h or patch.shape[1] > out_w)
            else cv2.INTER_LINEAR
        )
        return cv2.resize(patch, (out_w, out_h), interpolation=interp)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        patch = self._extract_patch(sample)

        if patch.ndim == 2:
            arr = patch.astype(np.float32)[None, :, :]
        else:
            arr = np.transpose(patch.astype(np.float32), (2, 0, 1))

        arr = arr / 255.0
        if self.config.normalize:
            arr = (arr - 0.5) / 0.5

        tensor = torch.from_numpy(np.ascontiguousarray(arr))
        if self.transform is not None:
            tensor = self.transform(tensor)

        target = torch.tensor(sample.dots, dtype=torch.float32)
        return {
            "image": tensor,
            "target": target,
            "metadata": {
                "page_id": sample.page_id,
                "book_name": sample.book_name,
                "side": sample.side,
                "row": sample.row,
                "col": sample.col,
            },
        }

    def summary(self) -> dict[str, Any]:
        """Compute exact sample counts, book/side breakdown, and per-dot class balance."""
        n = len(self.samples)
        side_counts = Counter(s.side for s in self.samples)
        book_counts = Counter(s.book_name for s in self.samples)
        page_counts = len({s.page_id for s in self.samples})
        pos_counts = [sum(s.dots[i] for s in self.samples) for i in range(6)]
        pos_rates = [round(c / n, 4) if n > 0 else 0.0 for c in pos_counts]
        pos_weights = [
            round((n - c) / max(c, 1), 4) if n > 0 else 1.0 for c in pos_counts
        ]
        return {
            "total_cells": n,
            "unique_pages": page_counts,
            "side_counts": dict(side_counts),
            "book_counts": dict(sorted(book_counts.items())),
            "per_dot_positive_counts": pos_counts,
            "per_dot_positive_rates": pos_rates,
            "recommended_pos_weight": pos_weights,
        }
