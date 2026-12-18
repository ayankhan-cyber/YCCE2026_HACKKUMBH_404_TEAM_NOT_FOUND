"""End-to-end smoke test on a dev photo (skipped without data/checkpoint)."""
import cv2
import pytest

from src import dataset as D
from src.utils import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "checkpoints/main/best.pt").exists() or not D.ANNOT_PATH.exists(),
                                reason="needs trained checkpoint + audited data")


def test_pipeline_runs_and_returns_contract():
    from src.pipeline import Pipeline
    r = [x for x in D.load_records("dev") if x.source == "angelina" and x.group != "not_braille"][0]
    out = Pipeline().run(cv2.imread(r.image), keep_debug=False)
    assert {"text", "cells", "grid_debug"} <= set(out)
    assert len(out["cells"]) > 0.6 * len(r.cells)
    c = out["cells"][0]
    assert {"bbox", "mask", "char", "confidence"} <= set(c) and 0 <= c["mask"] < 64
    assert 0.0 <= c["confidence"] <= 1.0
