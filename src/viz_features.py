"""Save a figure of every micro-shadow channel for one image (Phase 2 deliverable)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from .preprocess import preprocess
from .shadow import CHANNELS, features_np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    """CLI: python -m src.viz_features --in img --out fig.png"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = preprocess(cv2.imread(a.inp))
    f, th = features_np(p.flat)
    e = cv2.GaussianBlur(np.abs(p.gray.astype(np.float32) - cv2.GaussianBlur(p.gray.astype(np.float32), (0, 0), 8)), (0, 0), 20)
    cy, cx = np.unravel_index(e.argmax(), e.shape)
    h, w = p.flat.shape
    y0, x0 = int(np.clip(cy - 90, 0, max(0, h - 180))), int(np.clip(cx - 130, 0, max(0, w - 260)))
    c = (slice(y0, y0 + 180), slice(x0, x0 + 260))
    fig, ax = plt.subplots(3, 3, figsize=(15, 10))
    ax = ax.ravel()
    ax[0].imshow(p.gray[c], cmap="gray"); ax[0].set_title("raw gray (scale-normalised)")
    for i, n in enumerate(CHANNELS):
        v = np.percentile(np.abs(f[i][c]), 99) + 1e-6
        ax[i + 1].imshow(f[i][c], cmap="gray" if n in ("gray", "lcn") else "RdBu_r", vmin=-v, vmax=v)
        ax[i + 1].set_title(n + (f"  (light az={np.rad2deg(th):.0f} deg)" if n == "dipole" else ""))
    for x in ax:
        x.axis("off")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=80)


if __name__ == "__main__":
    main()
