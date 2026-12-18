"""PyTorch Dataset and DataLoader utilities for the DSBI dataset."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader, Dataset

from src.braille_cv.io import load_image
from src.dsbi.decoder import (
    DSBIAnnotation,
    VALID_SIDES,
    deskew_dsbi_image,
    parse_dsbi_annotation,
)
from src.dsbi.splits import DSBIPageRecord, build_dsbi_splits


VALID_IMAGE_MODES = ("original", "deskewed", "original_deskewed")


@dataclass(frozen=True)
class DSBISampleRecord:
    """Indexable page+side sample pointing to DSBI image and annotation files."""

    page_id: str
    book_name: str
    side: str
    image_path: Path
    deskewed_image_path: Path
    annotation_path: Path
    upstream_split: str


class DSBIDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset yielding DSBI page images, parsed annotations, side, and metadata."""

    def __init__(
        self,
        pages: Sequence[DSBIPageRecord],
        *,
        sides: tuple[str, ...] = ("recto", "verso"),
        image_mode: str = "original",
        include_empty_annotations: bool = True,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        strict_monotonic: bool = False,
    ) -> None:
        if not sides or any(s not in VALID_SIDES for s in sides):
            raise ValueError(f"sides must be a non-empty subset of {VALID_SIDES}, got {sides}.")
        if image_mode not in VALID_IMAGE_MODES:
            raise ValueError(
                f"Invalid image_mode '{image_mode}'; expected one of {VALID_IMAGE_MODES}."
            )

        self.sides = tuple(sides)
        self.image_mode = image_mode
        self.include_empty_annotations = include_empty_annotations
        self.transform = transform
        self.strict_monotonic = strict_monotonic

        records: list[DSBISampleRecord] = []
        for page in pages:
            for side in self.sides:
                deskew_path = (
                    page.recto_image_path if side == "recto" else page.verso_image_path
                )
                ann_path = (
                    page.recto_annotation_path
                    if side == "recto"
                    else page.verso_annotation_path
                )
                if not page.original_image_path.exists():
                    raise FileNotFoundError(
                        f"Missing DSBI original image: {page.original_image_path}"
                    )
                if not deskew_path.exists():
                    raise FileNotFoundError(
                        f"Missing DSBI deskewed image: {deskew_path}"
                    )
                if not ann_path.exists():
                    raise FileNotFoundError(
                        f"Missing DSBI annotation file: {ann_path}"
                    )

                if not include_empty_annotations:
                    parsed = parse_dsbi_annotation(
                        ann_path,
                        side=side,
                        strict_monotonic=strict_monotonic,
                    )
                    if parsed.is_empty:
                        continue

                records.append(
                    DSBISampleRecord(
                        page_id=page.page_id,
                        book_name=page.book_name,
                        side=side,
                        image_path=page.original_image_path,
                        deskewed_image_path=deskew_path,
                        annotation_path=ann_path,
                        upstream_split=page.upstream_split,
                    )
                )

        self.records: tuple[DSBISampleRecord, ...] = tuple(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        annotation: DSBIAnnotation = parse_dsbi_annotation(
            rec.annotation_path,
            side=rec.side,
            strict_monotonic=self.strict_monotonic,
        )

        if self.image_mode == "deskewed":
            img = load_image(rec.deskewed_image_path)
            coord_frame = "deskewed"
        elif self.image_mode == "original_deskewed":
            raw = load_image(rec.image_path)
            if annotation.skew_angle_deg is not None:
                img = deskew_dsbi_image(raw, annotation.skew_angle_deg)
                coord_frame = "deskewed"
            else:
                img = raw
                coord_frame = "original"
        else:
            img = load_image(rec.image_path)
            coord_frame = "original"

        sample: dict[str, Any] = {
            "image": img,
            "annotation": annotation,
            "side": rec.side,
            "metadata": {
                "page_id": rec.page_id,
                "book_name": rec.book_name,
                "side": rec.side,
                "image_path": str(rec.image_path),
                "deskewed_image_path": str(rec.deskewed_image_path),
                "annotation_path": str(rec.annotation_path),
                "upstream_split": rec.upstream_split,
                "image_mode": self.image_mode,
                "coordinate_frame": coord_frame,
                "image_shape": tuple(img.shape),
                "skew_angle_deg": annotation.skew_angle_deg,
                "is_empty": annotation.is_empty,
                "num_cells": len(annotation.cells),
            },
        }

        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def dsbi_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-sized DSBI images and structured annotations into lists."""
    return {
        "image": [item["image"] for item in batch],
        "annotation": [item["annotation"] for item in batch],
        "side": [item["side"] for item in batch],
        "metadata": [item["metadata"] for item in batch],
    }


def create_dsbi_dataloaders(
    dataset_root: str | Path,
    *,
    split_mode: str = "book_disjoint",
    val_fraction: float = 0.2,
    val_books: tuple[str, ...] | None = None,
    seed: int = 42,
    sides: tuple[str, ...] = ("recto", "verso"),
    image_mode: str = "original",
    include_empty_annotations: bool = True,
    batch_size: int = 4,
    num_workers: int = 0,
    transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build train/val/test DSBIDataset instances and DataLoaders with leakage report."""
    report = build_dsbi_splits(
        dataset_root,
        mode=split_mode,
        val_fraction=val_fraction,
        val_books=val_books,
        seed=seed,
    )

    datasets = {
        "train": DSBIDataset(
            report.train_pages,
            sides=sides,
            image_mode=image_mode,
            include_empty_annotations=include_empty_annotations,
            transform=transform,
        ),
        "val": DSBIDataset(
            report.val_pages,
            sides=sides,
            image_mode=image_mode,
            include_empty_annotations=include_empty_annotations,
            transform=transform,
        ),
        "test": DSBIDataset(
            report.test_pages,
            sides=sides,
            image_mode=image_mode,
            include_empty_annotations=include_empty_annotations,
            transform=transform,
        ),
    }

    loaders = {
        name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            collate_fn=dsbi_collate_fn,
        )
        for name, ds in datasets.items()
    }

    return {"split_report": report, "datasets": datasets, "dataloaders": loaders}
