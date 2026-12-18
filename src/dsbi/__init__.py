"""DSBI annotation decoder, leakage-safe split builder, Dataset, and visualizer."""

from src.dsbi.cell_dataset import CellCropConfig, DSBICellDataset, DSBICellSample
from src.dsbi.dataset import (
    DSBIDataset,
    DSBISampleRecord,
    create_dsbi_dataloaders,
    dsbi_collate_fn,
)
from src.dsbi.decoder import (
    DSBIAnnotation,
    DSBIAnnotationError,
    DSBICellAnnotation,
    deskew_dsbi_image,
    infer_side_from_filename,
    parse_dsbi_annotation,
    parse_dsbi_annotation_text,
)
from src.dsbi.splits import DSBIPageRecord, DSBISplitReport, build_dsbi_splits, discover_dsbi_pages
from src.dsbi.visualization import visualize_dsbi_sample

__all__ = [
    "CellCropConfig",
    "DSBIAnnotation",
    "DSBIAnnotationError",
    "DSBICellAnnotation",
    "DSBICellDataset",
    "DSBICellSample",
    "DSBIDataset",
    "DSBIPageRecord",
    "DSBISampleRecord",
    "DSBISplitReport",
    "build_dsbi_splits",
    "create_dsbi_dataloaders",
    "deskew_dsbi_image",
    "discover_dsbi_pages",
    "dsbi_collate_fn",
    "infer_side_from_filename",
    "parse_dsbi_annotation",
    "parse_dsbi_annotation_text",
    "visualize_dsbi_sample",
]
