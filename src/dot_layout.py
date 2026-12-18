"""Fit where each of the 6 dots sits inside an Angelina cell box (data-driven, train split only).

Angelina labels cells, not dots. Single-dot cells (masks 1,2,4,8,16,32) are cropped, resampled to a
fixed grid in box coordinates, and their high-pass magnitude is averaged; the peak is the dot position
as a fraction of the box. Result is cached in ``data/processed/dot_layout.json`` and used to derive
dot-level targets for Angelina pages.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .dataset import load_records
from .utils import PROCESSED

LAYOUT_PATH = PROCESSED / "dot_layout.json"
_DEFAULT = [[0.28, 0.18], [0.28, 0.55], [0.28, 0.88], [0.80, 0.18], [0.80, 0.55], [0.80, 0.88]]


def fit_layout(max_pages: int = 60, seed: int = 42) -> list[list[float]]:
    """Return 6 (fx, fy) box-fractions, fitted on *train* Angelina pages only.

    For each dot k, grid-search (fx, fy) maximising  mean(|highpass| at cells where bit k is set)
    minus mean(|highpass| where it is not). Neighbouring dots cancel out because they are
    present in both groups with similar probability.
    """
    rng = np.random.RandomState(seed)
    recs = [r for r in load_records("train") if r.source == "angelina" and r.cells]
    rng.shuffle(recs)
    X0, Y0, W, H, M, PG, hps = [], [], [], [], [], [], []
    for pi, r in enumerate(recs[:max_pages]):
        g = cv2.imread(r.image, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        hps.append(cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 6)), (0, 0), 1.5))
        for c in r.cells:
            x0, y0, x1, y1 = c.bbox
            X0.append(x0); Y0.append(y0); W.append(x1 - x0); H.append(y1 - y0); M.append(c.mask); PG.append(pi)
    X0, Y0, W, H, M, PG = map(np.asarray, (X0, Y0, W, H, M, PG))
    fxs, fys = np.linspace(0.1, 0.95, 18), np.linspace(0.0, 1.1, 23)
    out = []
    for k in range(6):
        bit = ((M >> k) & 1).astype(bool)
        best, arg = -1e9, (0.5, 0.5)
        for fx in fxs:
            for fy in fys:
                px = np.clip((X0 + fx * W).round().astype(int), 0, None)
                py = np.clip((Y0 + fy * H).round().astype(int), 0, None)
                v = np.empty(len(M), np.float32)
                for pi in range(len(hps)):
                    sel = PG == pi
                    h_, w_ = hps[pi].shape
                    v[sel] = hps[pi][np.clip(py[sel], 0, h_ - 1), np.clip(px[sel], 0, w_ - 1)]
                score = v[bit].mean() - v[~bit].mean()
                if score > best:
                    best, arg = score, (fx, fy)
        out.append([float(arg[0]), float(arg[1])])
    # Braille geometry: two columns, three equally spaced rows -> regularise the noisy per-dot fits.
    cx = [np.mean([o[0] for o in out[:3]]), np.mean([o[0] for o in out[3:]])]
    ry = np.array([(out[i][1] + out[i + 3][1]) / 2 for i in range(3)])
    dy, y0 = np.polyfit([0, 1, 2], ry, 1)
    return [[round(float(cx[i // 3]), 3), round(float(y0 + (i % 3) * dy), 3)] for i in range(6)]


def get_layout() -> list[list[float]]:
    """Cached fitted layout (fits on first use)."""
    if LAYOUT_PATH.exists():
        return json.loads(LAYOUT_PATH.read_text())["layout"]
    lay = fit_layout()
    LAYOUT_PATH.write_text(json.dumps({"layout": lay, "default_guess": _DEFAULT}))
    return lay


if __name__ == "__main__":
    print(np.round(get_layout(), 3).tolist())
