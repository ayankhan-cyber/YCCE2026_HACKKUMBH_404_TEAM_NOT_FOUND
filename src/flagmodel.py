"""Learned per-cell review score: estimates P(cell is wrong) from grid + detector evidence.

Features: raw confidence, grid residual, the three weakest slot confidences, mean slot confidence, dot count,
index in line, mask.  Gradient-boosted trees (scikit-learn) fitted on DEV-split predictions only (page-grouped
cross-validation was used to report quality; see docs).  Model file: checkpoints/<run>/flag_model.pkl.
If it is missing the raw confidence is used unchanged.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


def features(c: dict) -> list[float]:
    sc = sorted(c.get("slot_conf") or [1.0] * 6)
    return [c["confidence"], c["residual"], sc[0], sc[1], sc[2], float(np.mean(sc)), bin(c["mask"]).count("1"), c["index"], c["mask"]]


class FlagModel:
    def __init__(self, path: Path):
        d = pickle.loads(Path(path).read_bytes())          # local file written by scripts/fit_flag_model.py
        self.m, self.hi, self.med = d["model"], d["conf_high"], d["conf_medium"]

    def apply(self, cells: list[dict]) -> None:
        if not cells:
            return
        p = self.m.predict_proba(np.array([features(c) for c in cells]))[:, 1]
        for c, r in zip(cells, p):
            c["raw_confidence"] = c["confidence"]
            c["risk"] = round(float(r), 4)
            c["confidence"] = round(1.0 - float(r), 4)


def load(ckpt: Path) -> "FlagModel | None":
    f = Path(ckpt).parent / "flag_model.pkl"
    return FlagModel(f) if f.exists() else None
