"""Phase 0 tests: split hygiene and label-format invariants (run after `python -m src.dataset --audit`)."""
import json

import pytest

from src import dataset as D

pytestmark = pytest.mark.skipif(not D.ANNOT_PATH.exists(), reason="run python -m src.dataset --audit first")


def test_splits_disjoint_and_cover():
    ids = {s: set(json.loads((D.SPLITS / f"{s}.json").read_text())["ids"]) for s in ("train", "dev", "blind")}
    assert not (ids["train"] & ids["dev"]) and not (ids["train"] & ids["blind"]) and not (ids["dev"] & ids["blind"])
    assert len(ids["train"] | ids["dev"] | ids["blind"]) == len(D.load_records())


def test_official_test_pages_in_blind_and_no_dsbi_book_straddles():
    recs = D.load_records()
    assert all(r.split == "blind" for r in recs if r.group == "uploaded")
    book_splits = {}
    for r in recs:
        if r.source == "dsbi":
            book_splits.setdefault(r.meta["book"], set()).add(r.split)
    assert all(len(v) == 1 for v in book_splits.values())
    assert "Massage - Copy" not in book_splits


def test_masks_and_boxes_valid():
    for r in D.load_records():
        for c in r.cells:
            assert 0 <= c.mask <= 63
            x0, y0, x1, y1 = c.bbox
            assert x1 > x0 and y1 > y0
