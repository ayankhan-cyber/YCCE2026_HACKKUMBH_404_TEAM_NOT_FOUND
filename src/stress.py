"""Phase 9 -- stress tests on dev photos: blur, darkness, rotation, curved page, JPEG, noise.

    python -m src.stress --pages 8 --out logs/stress_dev.json

Every perturbation is applied to the *real* dev photo and the ground-truth dots are transformed with it, so
dot-level F1 stays exact. Runs on dev only.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from . import dataset as D
from .metrics import match_points, prf
from .pipeline import Pipeline
from .utils import set_seed, setup_logging


def _bow(img: np.ndarray, pts: np.ndarray, amp: float):
    h, w = img.shape[:2]
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    dy = (amp * np.sin(np.pi * np.arange(w) / w)).astype(np.float32)
    out = cv2.remap(img, xs, ys - dy[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = pts.copy()
    p[:, 1] += np.interp(p[:, 0], np.arange(w), dy)
    return out, p


def _rot(img: np.ndarray, pts: np.ndarray, deg: float):
    h, w = img.shape[:2]
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), np.c_[h - 1 - pts[:, 1], pts[:, 0]]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE), pts @ M[:, :2].T + M[:, 2]


def perturbations():
    def jpeg(q):
        return lambda im, p: (cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1), p)
    rng = np.random.RandomState(0)
    return {
        "clean": lambda im, p: (im, p),
        "blur_sigma2": lambda im, p: (cv2.GaussianBlur(im, (0, 0), 2), p),
        "blur_sigma4": lambda im, p: (cv2.GaussianBlur(im, (0, 0), 4), p),
        "dark_x0.25": lambda im, p: ((im * 0.25 + rng.randn(*im.shape) * 3).clip(0, 255).astype(np.uint8), p),
        "gradient_light": lambda im, p: ((im * np.linspace(0.35, 1.15, im.shape[1])[None, :, None]).clip(0, 255).astype(np.uint8), p),
        "rotate_12deg": lambda im, p: _rot(im, p, 12),
        "rotate_90deg": lambda im, p: _rot(im, p, 90),
        "curved_page_30px": lambda im, p: _bow(im, p, 30),
        "jpeg_q15": jpeg(15),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=8)
    ap.add_argument("--out", default="logs/stress_dev.json")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    setup_logging(); set_seed(a.seed)
    P = Pipeline(seed=a.seed)
    recs = [r for r in D.load_records("dev") if r.group != "not_braille"]
    recs = [r for r in recs if r.source == "angelina"][: a.pages // 2 + a.pages % 2] + [r for r in recs if r.source == "dsbi"][: a.pages // 2]
    res = {}
    for name, fn in perturbations().items():
        tot = np.zeros(3, int)
        for r in recs:
            img = cv2.imread(r.image)
            rect, _ = D.record_dots(r)
            im2, p2 = fn(img, rect.astype(np.float32))
            o = P.run(im2, keep_debug=False, use_page_detect=r.source != "dsbi")
            pr = np.array(o["dots_orig"]).reshape(-1, 2)
            tot += match_points(np.c_[pr, np.ones(len(pr))], p2, 0.35 * D.record_pitch(r))
        pp, rr, ff = prf(*tot)
        res[name] = dict(P=round(pp, 4), R=round(rr, 4), F1=round(ff, 4))
        print(name, res[name], flush=True)
    json.dump(dict(pages=[r.id for r in recs], results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
