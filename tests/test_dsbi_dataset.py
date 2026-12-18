"""Tests for src.dsbi annotation decoder, split safety, Dataset/DataLoader, and visualization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.dsbi import (
    DSBIAnnotationError,
    DSBIDataset,
    DSBIPageRecord,
    build_dsbi_splits,
    create_dsbi_dataloaders,
    deskew_dsbi_image,
    parse_dsbi_annotation,
    parse_dsbi_annotation_text,
    visualize_dsbi_sample,
)


DSBI_ROOT = Path("data/raw/dsbi/DSBI-master")


def _sample_valid_text() -> str:
    return "\n".join(
        [
            "0.80",
            "10 30 50 70",
            "20 40 60 90 110 130",
            "1 1 1 0 1 1 0 0",
            "2 2 0 1 0 0 1 1",
        ]
    )


def test_valid_annotation_parsing_and_coordinate_mapping() -> None:
    ann = parse_dsbi_annotation_text(_sample_valid_text(), side="recto")
    assert not ann.is_empty
    assert ann.side == "recto"
    assert ann.skew_angle_deg == pytest.approx(0.80)
    assert ann.v_lines == (10.0, 30.0, 50.0, 70.0)
    assert ann.h_lines == (20.0, 40.0, 60.0, 90.0, 110.0, 130.0)
    assert ann.grid_shape == (2, 2)
    assert len(ann.cells) == 2

    c0 = ann.cells[0]
    assert c0.row == 1 and c0.col == 1
    assert c0.active_dots == (1, 3, 4)
    assert ann.cell_box(1, 1) == (10.0, 20.0, 30.0, 60.0)
    dot_coords = ann.cell_dot_coordinates(c0)
    # Dots 1, 2, 3 on left x=10; dots 4, 5, 6 on right x=30
    assert dot_coords == (
        (10.0, 20.0, 1),
        (10.0, 40.0, 0),
        (10.0, 60.0, 1),
        (30.0, 20.0, 1),
        (30.0, 40.0, 0),
        (30.0, 60.0, 0),
    )


def test_empty_annotation_files() -> None:
    empty_ann = parse_dsbi_annotation_text("   \n\n  ", side="verso")
    assert empty_ann.is_empty
    assert empty_ann.side == "verso"
    assert empty_ann.skew_angle_deg is None
    assert empty_ann.v_lines == ()
    assert empty_ann.h_lines == ()
    assert empty_ann.cells == ()

    if DSBI_ROOT.exists():
        real_empty = parse_dsbi_annotation(
            DSBI_ROOT / "data/Massage/M+1+verso.txt"
        )
        assert real_empty.is_empty
        assert real_empty.side == "verso"


@pytest.mark.parametrize(
    ("bad_text", "expected_line"),
    [
        ("0.5\n10 20\n", 2),                       # Incomplete header (<3 lines)
        ("not_a_float\n10 20\n10 20 30\n", 1),     # Bad skew angle
        ("0.5\n10 abc\n10 20 30\n", 2),            # Non-float v_line
        ("0.5\n10 20 30\n10 20 30\n", 2),          # Odd v_lines count
        ("0.5\n10 20\n10 20\n", 3),                # h_lines not multiple of 3
        ("0.5\n10 -5\n10 20 30\n", 2),             # Negative coordinate
        ("0.5\n10 20\n10 20 30\n1 1 0 1 0\n", 4),   # Wrong cell token count
        ("0.5\n10 20\n10 20 30\n1 1 x 0 0 0 0 0\n", 4),  # Non-int dot value
        ("0.5\n10 20\n10 20 30\n2 1 1 0 0 0 0 0\n", 4),  # Row out of bounds
        ("0.5\n10 20\n10 20 30\n1 2 1 0 0 0 0 0\n", 4),  # Col out of bounds
        ("0.5\n10 20\n10 20 30\n1 1 1 2 0 0 0 0\n", 4),  # Non-binary dot value 2
        ("0.5\n10 20\n10 20 30\n1 1 1 -1 0 0 0 0\n", 4), # Non-binary dot value -1
        (
            "0.5\n10 20\n10 20 30\n1 1 1 0 0 0 0 0\n1 1 0 1 0 0 0 0\n",
            5,
        ),  # Duplicate (row, col)
    ],
)
def test_malformed_and_invalid_annotations_report_file_and_line(
    tmp_path: Path,
    bad_text: str,
    expected_line: int,
) -> None:
    bad_file = tmp_path / "sample+recto.txt"
    bad_file.write_text(bad_text, encoding="utf-8")

    with pytest.raises(DSBIAnnotationError) as exc_info:
        parse_dsbi_annotation(bad_file)

    err = exc_info.value
    assert err.line_number == expected_line
    assert "sample+recto.txt" in err.file_path
    assert f":{expected_line}:" in str(err)


def test_coordinate_monotonic_and_bounds_validation() -> None:
    non_mono_v = "0.0\n30 20\n10 20 30\n1 1 1 0 0 0 0 0\n"
    # Default preserves original values and records warning
    warn_ann = parse_dsbi_annotation_text(non_mono_v, side="recto", strict_monotonic=False)
    assert warn_ann.v_lines == (30.0, 20.0)
    assert len(warn_ann.warnings) == 1

    # Strict monotonic raises on line 2
    with pytest.raises(DSBIAnnotationError) as exc_mono:
        parse_dsbi_annotation_text(non_mono_v, side="recto", strict_monotonic=True)
    assert exc_mono.value.line_number == 2

    # Strict bounds rejects coordinates exceeding image width/height
    with pytest.raises(DSBIAnnotationError) as exc_bounds:
        parse_dsbi_annotation_text(
            _sample_valid_text(),
            side="recto",
            strict_bounds=(60, 200),
        )
    assert exc_bounds.value.line_number == 2


@pytest.mark.skipif(not DSBI_ROOT.exists(), reason="Extracted DSBI dataset not present")
def test_all_real_dsbi_annotations_parse_and_preserve_values() -> None:
    recto_files = sorted((DSBI_ROOT / "data").rglob("*+recto.txt"))
    verso_files = sorted((DSBI_ROOT / "data").rglob("*+verso.txt"))
    assert len(recto_files) == 114
    assert len(verso_files) == 114

    parsed_recto = [parse_dsbi_annotation(p) for p in recto_files]
    parsed_verso = [parse_dsbi_annotation(p) for p in verso_files]
    assert sum(1 for a in parsed_recto if not a.is_empty) == 110
    assert sum(1 for a in parsed_verso if not a.is_empty) == 110

    # Verify M+7+recto.txt cell 1 (1 8 0 0 1 1 0 0) -> dots (3, 4)
    m7 = parse_dsbi_annotation(DSBI_ROOT / "data/Massage/M+7+recto.txt")
    assert m7.cells[0].row == 1
    assert m7.cells[0].col == 8
    assert m7.cells[0].active_dots == (3, 4)


@pytest.mark.skipif(not DSBI_ROOT.exists(), reason="Extracted DSBI dataset not present")
def test_split_leakage_prevention_and_reproducibility() -> None:
    r1 = build_dsbi_splits(DSBI_ROOT, mode="book_disjoint", val_fraction=0.2, seed=42)
    r2 = build_dsbi_splits(DSBI_ROOT, mode="book_disjoint", val_fraction=0.2, seed=42)
    assert [p.page_id for p in r1.train_pages] == [p.page_id for p in r2.train_pages]
    assert [p.page_id for p in r1.val_pages] == [p.page_id for p in r2.val_pages]
    assert len(r1.train_pages) + len(r1.val_pages) == 26
    assert len(r1.test_pages) == 88
    assert r1.page_overlap_train_val == 0
    assert r1.page_overlap_train_test == 0
    assert r1.page_overlap_val_test == 0
    assert r1.book_overlap_train_val == ()
    assert len(r1.limitations) >= 1

    # Page-disjoint mode also keeps zero page leakage while explicitly documenting book overlap
    r_page = build_dsbi_splits(DSBI_ROOT, mode="page_disjoint", val_fraction=0.2, seed=42)
    assert len(r_page.train_pages) + len(r_page.val_pages) == 26
    assert r_page.page_overlap_train_val == 0
    assert r_page.page_overlap_train_test == 0
    assert r_page.page_overlap_val_test == 0
    assert len(r_page.book_overlap_train_val) > 0


@pytest.mark.skipif(not DSBI_ROOT.exists(), reason="Extracted DSBI dataset not present")
def test_dsbi_dataset_indexing_recto_verso_transforms_and_dataloader(tmp_path: Path) -> None:
    bundle = create_dsbi_dataloaders(
        DSBI_ROOT,
        split_mode="book_disjoint",
        val_fraction=0.2,
        seed=7,
        sides=("recto", "verso"),
        image_mode="original",
        batch_size=2,
    )
    train_ds: DSBIDataset = bundle["datasets"]["train"]
    val_ds: DSBIDataset = bundle["datasets"]["val"]
    test_ds: DSBIDataset = bundle["datasets"]["test"]
    report = bundle["split_report"]

    assert len(train_ds) == 2 * len(report.train_pages)
    assert len(val_ds) == 2 * len(report.val_pages)
    assert len(test_ds) == 2 * len(report.test_pages)

    s_recto = train_ds[0]
    s_verso = train_ds[1]
    assert s_recto["side"] == "recto"
    assert s_verso["side"] == "verso"
    assert s_recto["metadata"]["page_id"] == s_verso["metadata"]["page_id"]
    assert s_recto["metadata"]["book_name"] in report.train_books
    assert s_recto["image"].shape[:2] == (2338, 1700)

    # Test transform invocation without mutating dataset records
    def tag_transform(sample: dict) -> dict:
        out = dict(sample)
        out["transformed"] = True
        out["image"] = cv2.resize(sample["image"], (256, 256))
        return out

    transformed_ds = DSBIDataset(report.val_pages[:2], transform=tag_transform)
    t_item = transformed_ds[0]
    assert t_item["transformed"] is True
    assert t_item["image"].shape == (256, 256, 3)

    # DataLoader batch collation check
    first_batch = next(iter(bundle["dataloaders"]["val"]))
    assert len(first_batch["image"]) == 2
    assert len(first_batch["annotation"]) == 2
    assert len(first_batch["side"]) == 2

    # Visualization overlay test on recto and verso written strictly to tmp_path
    r_vis_path = tmp_path / "vis_recto.png"
    v_vis_path = tmp_path / "vis_verso.png"
    vis_r = visualize_dsbi_sample(
        s_recto["image"],
        s_recto["annotation"],
        image_is_deskewed=False,
        output_path=r_vis_path,
    )
    vis_v = visualize_dsbi_sample(
        s_verso["image"],
        s_verso["annotation"],
        image_is_deskewed=False,
        output_path=v_vis_path,
    )
    assert r_vis_path.exists() and r_vis_path.stat().st_size > 0
    assert v_vis_path.exists() and v_vis_path.stat().st_size > 0
    assert vis_r.ndim == 3 and vis_v.ndim == 3
    # Distinct recto vs verso top banner color
    assert not np.array_equal(vis_r[5, 5], vis_v[5, 5])


def test_dataset_handles_missing_files_explicitly(tmp_path: Path) -> None:
    missing_page = DSBIPageRecord(
        page_id="Book/P+1.jpg",
        book_name="Book",
        relative_page_path="Book/P+1.jpg",
        original_image_path=tmp_path / "missing.jpg",
        recto_image_path=tmp_path / "missing+recto.jpg",
        recto_annotation_path=tmp_path / "missing+recto.txt",
        verso_image_path=tmp_path / "missing+verso.jpg",
        verso_annotation_path=tmp_path / "missing+verso.txt",
        upstream_split="train",
    )
    with pytest.raises(FileNotFoundError):
        DSBIDataset([missing_page])


def test_deskew_dsbi_image_dimensions() -> None:
    img = np.full((120, 80, 3), 200, dtype=np.uint8)
    out = deskew_dsbi_image(img, 0.8)
    assert out.ndim == 3 and out.shape[2] == 3
    assert out.shape[0] >= 120 and out.shape[1] >= 80
