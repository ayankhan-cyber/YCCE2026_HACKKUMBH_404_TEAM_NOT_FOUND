"""Training/eval crops for the dot detector: page cache + heatmap targets (stride-2 CenterNet style).

``build_cache`` stores every labelled page, rescaled so that its dot pitch equals TARGET_PITCH, as a
memory-mappable .npy (gray, *not* flattened -- flattening happens after augmentation, as at inference).
Dots are stored in the same rescaled frame.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import augment as A
from .dataset import load_records, record_dots, record_pitch
from .preprocess import TARGET_PITCH
from .shadow import FeatureConfig
from .utils import PROCESSED

CACHE = PROCESSED / "cache"
STRIDE = 2
SIGMA_T = 1.3  # target Gaussian sigma in output pixels (= 2.6 input px, ~0.26 pitch)


def _key(rid: str) -> str:
    return hashlib.md5(rid.encode()).hexdigest()[:16]


def build_cache(splits=("train", "dev")) -> None:
    """Create/refresh the page cache for the given splits (never 'blind': it is only used by evaluate.py)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = {}
    for sp in splits:
        for r in load_records(sp):
            f = CACHE / f"{_key(r.id)}.npy"
            if r.group == "not_braille":
                g = cv2.imread(r.image, cv2.IMREAD_GRAYSCALE)
                s = min(1.0, 1400.0 / max(g.shape))
                rect = ver = np.zeros((0, 2), np.float32)
            else:
                g = cv2.imread(r.image, cv2.IMREAD_GRAYSCALE)
                s = TARGET_PITCH / record_pitch(r)
                rect, ver = record_dots(r)
            gs = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            np.save(f, gs)
            meta[r.id] = dict(file=f.name, recto=(rect * s).astype(np.float32), verso=(ver * s).astype(np.float32),
                              split=sp, source=r.source, group=r.group,
                              verso_valid=bool(r.source == "dsbi" and not r.meta.get("verso_unlabeled", True)),
                              scale=float(s))
    old = pickle.loads((CACHE / "meta.pkl").read_bytes()) if (CACHE / "meta.pkl").exists() else {}
    old.update(meta)
    (CACHE / "meta.pkl").write_bytes(pickle.dumps(old))


def load_meta() -> dict:
    """Cache index (id -> dict)."""
    return pickle.loads((CACHE / "meta.pkl").read_bytes())


def make_targets(recto: np.ndarray, verso: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Heatmaps (2,H,W) [recto, verso] and offsets (2,H,W) for the recto channel at stride 2."""
    n = A.S // STRIDE
    heat = np.zeros((2, n, n), np.float32)
    off = np.zeros((2, n, n), np.float32)
    r = int(3 * SIGMA_T)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    for ch, pts in enumerate((recto, verso)):
        for x, y in pts / STRIDE:
            ix, iy = int(np.floor(x)), int(np.floor(y))
            if not (0 <= ix < n and 0 <= iy < n):
                continue
            # sub-pixel accurate gaussian centred at (x-0.5, y-0.5) in output-pixel-centre coordinates
            g = np.exp(-((xx + ix - (x - 0.5)) ** 2 + (yy + iy - (y - 0.5)) ** 2) / (2 * SIGMA_T ** 2))
            y0, y1, x0, x1 = max(0, iy - r), min(n, iy + r + 1), max(0, ix - r), min(n, ix + r + 1)
            heat[ch, y0:y1, x0:x1] = np.maximum(heat[ch, y0:y1, x0:x1], g[y0 - iy + r:y1 - iy + r, x0 - ix + r:x1 - ix + r])
            if ch == 0:
                heat[0, iy, ix] = 1.0
                off[:, iy, ix] = (x - 0.5 - ix, y - 0.5 - iy)
            else:
                heat[1, iy, ix] = 1.0
    return heat, off


class DotCropDataset(Dataset):
    """Random (train) or deterministic (dev) SxS crops with features and targets."""

    def __init__(self, split: str, n: int, seed: int, train: bool, synth_prob: float = 0.35,
                 use_verso: bool = True, neg_prob: float = 0.04, cfg: FeatureConfig = FeatureConfig(),
                 real_only: bool = False, light_deg: float | None = None):
        self.meta = {k: v for k, v in load_meta().items() if v["split"] == split}
        self.ids = sorted(self.meta)
        self.pos_ids = [i for i in self.ids if self.meta[i]["group"] != "not_braille"]
        self.neg_ids = [i for i in self.ids if self.meta[i]["group"] == "not_braille"]
        # weight sources so DSBI (large, scanner) does not drown the phone photos
        self.w = np.array([1.0 if self.meta[i]["source"] == "angelina" else 0.6 for i in self.pos_ids])
        self.w /= self.w.sum()
        self.n, self.seed, self.train = n, seed, train
        self.synth_prob, self.use_verso, self.neg_prob, self.cfg = synth_prob, use_verso, neg_prob, cfg
        self.real_only, self.light_deg = real_only, light_deg
        self._pages: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return self.n

    def _page(self, i: str) -> np.ndarray:
        if i not in self._pages:
            self._pages[i] = np.load(CACHE / self.meta[i]["file"], mmap_mode="r")
        return self._pages[i]

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.RandomState((self.seed * 1000003 + idx) % (2 ** 31) if not self.train
                                    else np.random.randint(0, 2 ** 31 - 1))
        if self.train and self.neg_ids and rng.rand() < self.neg_prob:
            i = self.neg_ids[rng.randint(len(self.neg_ids))]
        else:
            i = self.pos_ids[rng.choice(len(self.pos_ids), p=self.w)]
        m = self.meta[i]
        page = np.asarray(self._page(i))
        smp = A.make_sample(page, m["recto"], m["verso"], rng, synth_prob=0.0 if self.real_only or not self.train else self.synth_prob,
                            aug=self.train, light_deg=self.light_deg)
        verso_ok = float(self.use_verso and (m["verso_valid"] or smp["synth"] and m["verso_valid"]))
        heat, off = make_targets(smp["recto"], smp["verso"] if verso_ok else np.zeros((0, 2), np.float32))
        return dict(img=torch.from_numpy(smp["img"])[None], heat=torch.from_numpy(heat), off=torch.from_numpy(off),
                    verso_ok=torch.tensor(verso_ok), synth=torch.tensor(float(smp["synth"])))
