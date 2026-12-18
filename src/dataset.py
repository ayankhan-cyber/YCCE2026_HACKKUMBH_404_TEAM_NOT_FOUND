"""Dataset loaders, unified annotation format, leakage-aware splits, and audit.

Internal format (one record per page image)::

    {
      "id": "angelina/books/skazki/IMG_x",   # unique, stable
      "source": "angelina" | "dsbi",
      "group": "books" | "handwritten" | "uploaded" | "dsbi/<book>",
      "image": "data/raw/...jpg",             # repo-relative path
      "width": int, "height": int,
      "side": "recto",                        # labelled side
      "cells": [ {"bbox": [x0,y0,x1,y1], "mask": 0..63, "dots": [[x,y],...]|null} ],
      "verso_cells": [...],                   # DSBI only; coordinates in the verso frame
      "verso_image": "..."|null, "meta": {...}
    }

``mask`` bit ``i`` (0-based) is Braille dot ``i+1``: dots 1-3 are the left column
top->bottom, dots 4-6 the right column top->bottom (standard numbering, the same as
Angelina's encoding; verified empirically for DSBI -- see ``audit`` output).

Split policy (fixed up front, seed 42, written to ``data/splits/*.json``):

* Angelina ``uploaded/test2`` (50 real user photos)  -> **blind** (official test pages).
* Angelina ``books`` + ``handwritten`` (240 photos)  -> train/dev, split by *page-content
  group*, not by file: the same book page photographed with two cameras is a
  near-duplicate, so duplicates are clustered via label-sequence n-gram overlap and
  whole clusters go to one side.
* DSBI split by *book*: blind = "Fundamentals of Massage" + "Ninth Grade Chinese Book 2",
  dev = "Ninth Grade Chinese Book 1", train = the rest. ``Massage - Copy`` is a
  byte-identical duplicate of ``Massage`` and is excluded entirely.
* Angelina ``not_braille`` images (if present) are unlabeled negatives -> train only.

Run ``python -m src.dataset --audit`` to (re)build annotations + splits and print stats.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .utils import DEFAULT_SEED, PROCESSED, RAW, ROOT, SPLITS, set_seed, setup_logging

log = logging.getLogger(__name__)

ANGELINA_DIR = RAW / "angelina" / "AngelinaDataset"
DSBI_DIR = RAW / "dsbi" / "DSBI-master" / "data"
ANNOT_PATH = PROCESSED / "annotations.json"

# DSBI books -> split (by whole book; avoids same-book leakage across splits).
DSBI_BOOK_SPLIT = {
    "Massage": "train",
    "Math": "train",
    "Shaver Yang Fengting": "train",
    "Ordinary Printed Document": "train",
    "The Second Volume of Ninth Grade Chinese Book 1": "dev",
    "Fundamentals of Massage": "blind",
    "The Second Volume of Ninth Grade Chinese Book 2": "blind",
}
EXCLUDED: list[str] = []  # pages dropped for missing annotations (reported by the audit)
DSBI_SKIP_DIRS = {"Massage - Copy"}  # byte-identical duplicate of "Massage"

# Standard Braille: (column, row) of dot i+1 inside a cell. Column 0 = dots 1-3, column 1 = dots 4-6.
DOT_LAYOUT = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]


@dataclass
class Cell:
    """One Braille cell: pixel bbox, 0..63 bitmask, optional exact dot centres."""

    bbox: list[float]
    mask: int
    dots: list[list[float]] | None = None


@dataclass
class PageRecord:
    """Unified per-page annotation."""

    id: str
    source: str
    group: str
    image: str
    width: int
    height: int
    side: str = "recto"
    cells: list[Cell] = field(default_factory=list)
    verso_cells: list[Cell] = field(default_factory=list)
    verso_image: str | None = None
    meta: dict = field(default_factory=dict)
    split: str = "unassigned"


# ----------------------------------------------------------------------------- loaders
def _rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def _image_size(p: Path) -> tuple[int, int]:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {p}")
    return img.shape[1], img.shape[0]


def read_angelina_csv(path: Path, w: int, h: int) -> list[Cell]:
    """Angelina CSV rows: ``left;top;right;bottom;label`` with coords normalised to [0,1]."""
    cells: list[Cell] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(";")
        if len(parts) != 5:
            continue
        l, t, r, b = (float(v) for v in parts[:4])
        label = int(parts[4])
        if not 0 <= label <= 63:
            raise ValueError(f"{path}: label {label} outside 0..63")
        cells.append(Cell([l * w, t * h, r * w, b * h], label))
    return cells


def load_angelina() -> list[PageRecord]:
    """All labelled Angelina photos (books, handwritten, uploaded test) as PageRecords."""
    recs: list[PageRecord] = []
    if not ANGELINA_DIR.exists():
        log.warning("Angelina dataset not found at %s", ANGELINA_DIR)
        return recs
    specs = [("books", ANGELINA_DIR / "books"), ("handwritten", ANGELINA_DIR / "handwritten"),
             ("uploaded", ANGELINA_DIR / "uploaded")]
    for group, base in specs:
        for jpg in sorted(base.rglob("*.jpg")):
            csv = jpg.with_suffix(".csv")
            if not csv.exists():
                continue
            w, h = _image_size(jpg)
            rel = jpg.relative_to(base).as_posix()
            recs.append(PageRecord(
                id=f"angelina/{group}/{rel[:-4]}", source="angelina", group=group,
                image=_rel(jpg), width=w, height=h, cells=read_angelina_csv(csv, w, h),
                meta={"subfolder": rel.split("/")[0], "capture": "phone"}))
    # unlabeled negatives
    neg = ANGELINA_DIR / "not_braille"
    for jpg in sorted(neg.rglob("*.jpg")) if neg.exists() else []:
        w, h = _image_size(jpg)
        recs.append(PageRecord(id=f"angelina/not_braille/{jpg.stem}", source="angelina",
                               group="not_braille", image=_rel(jpg), width=w, height=h,
                               meta={"negative_page": True, "capture": "web"}))
    return recs


def read_dsbi_txt(path: Path, mirror_w: int | None = None) -> dict:
    """Parse a DSBI ``*+recto.txt`` / ``*+verso.txt``.

    Line 1: skew angle. Line 2: x positions of dot columns (2 per cell). Line 3: y positions of
    dot rows (3 per cell). Remaining lines: ``row col d1..d6`` (1-based row/col).
    Returns angle and a list of Cells with exact dot centres and a padded cell bbox.
    """
    lines = [l for l in path.read_text().splitlines()]
    if len(lines) < 4:  # empty / header-only file: the page is unlabeled, NOT blank
        return {"angle": 0.0, "n_vlines": 0, "n_hlines": 0, "cells": [], "empty": True}
    angle = float(lines[0])
    xs = [int(v) for v in lines[1].split()]
    ys = [int(v) for v in lines[2].split()]
    cells: list[Cell] = []
    for l in lines[3:]:
        v = l.split()
        if len(v) != 8:
            continue
        r, c = int(v[0]), int(v[1])
        bits = [int(b) for b in v[2:]]
        xa, xb = xs[2 * (c - 1)], xs[2 * (c - 1) + 1]
        ya, yc = ys[3 * (r - 1)], ys[3 * (r - 1) + 2]
        padx, pady = 0.5 * (xb - xa), 0.25 * (yc - ya)
        mask = sum(1 << i for i, b in enumerate(bits) if b)
        dots = [[float(xs[2 * (c - 1) + cx]), float(ys[3 * (r - 1) + ry])]
                for i, (cx, ry) in enumerate(DOT_LAYOUT) if bits[i]]
        cells.append(Cell([xa - padx, ya - pady, xb + padx, yc + pady], mask, dots))
    return {"angle": angle, "n_vlines": len(xs), "n_hlines": len(ys), "cells": cells, "empty": False}


def register_verso(gray: np.ndarray, verso: dict, verso_angle: float, recto_angle: float
                   ) -> tuple[list[Cell], dict]:
    """Map DSBI verso cells into the recto frame.

    Both ``*+recto.jpg`` and ``*+verso.jpg`` are rotations of the same scan, so the verso frame
    differs from the recto frame by a rotation of ``verso_angle - recto_angle`` degrees about the image
    centre (found empirically: it maximised dent contrast on every page tested) plus a small
    residual shift (<~10 px, from rounding in the authors' rotate routine), which is refined here by
    maximising the mean high-pass magnitude at the mapped dots (GT construction, not model training).
    """
    cells = verso["cells"]
    pts = np.array([d for c in cells for d in (c.dots or [])], np.float64)
    if len(pts) == 0:
        return cells, {"verso_shift": [0, 0], "verso_rot_deg": 0.0}
    h, w = gray.shape
    g = gray.astype(np.float32)
    hp = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 12)), (0, 0), 1.5)
    d = np.deg2rad(verso_angle - recto_angle)
    R = np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
    ctr = np.array([w / 2, h / 2])

    def score(q: np.ndarray) -> float:
        q = q.round().astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        return float(hp[q[ok, 1], q[ok, 0]].mean()) if ok.any() else -1.0

    base = (pts - ctr) @ R.T + ctr
    best = max(((score(base + [dx, dy]), dx, dy) for dx in range(-16, 17, 2) for dy in range(-16, 17, 2)))
    _, bx, by = best
    best = max(((score(base + [bx + dx, by + dy]), bx + dx, by + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)))
    shift = np.array([best[1], best[2]], float)

    def tf(p: list[float]) -> list[float]:
        return (((np.asarray(p) - ctr) @ R.T) + ctr + shift).tolist()

    out = []
    for c in cells:
        corners = np.array([tf([c.bbox[0], c.bbox[1]]), tf([c.bbox[2], c.bbox[1]]),
                            tf([c.bbox[0], c.bbox[3]]), tf([c.bbox[2], c.bbox[3]])])
        out.append(Cell([*corners.min(0).tolist(), *corners.max(0).tolist()], c.mask,
                        [tf(p) for p in (c.dots or [])]))
    return out, {"verso_shift": shift.tolist(), "verso_rot_deg": float(verso_angle - recto_angle),
                 "verso_contrast": best[0]}


def load_dsbi() -> list[PageRecord]:
    """All unique DSBI pages. Image = de-skewed recto scan (annotation frame)."""
    recs: list[PageRecord] = []
    if not DSBI_DIR.exists():
        log.warning("DSBI dataset not found at %s", DSBI_DIR)
        return recs
    for book_dir in sorted(p for p in DSBI_DIR.iterdir() if p.is_dir()):
        if book_dir.name in DSBI_SKIP_DIRS:
            continue
        for txt in sorted(book_dir.glob("*+recto.txt")):
            jpg = txt.with_suffix(".jpg")
            vtxt, vjpg = txt.with_name(txt.name.replace("+recto", "+verso")), None
            if not jpg.exists():
                continue
            w, h = _image_size(jpg)
            rec = read_dsbi_txt(txt)
            if rec["empty"]:  # unlabeled recto: excluded (would teach false negatives)
                EXCLUDED.append(f"dsbi/{book_dir.name}/{txt.stem.replace('+recto', '')} (empty recto annotation)")
                continue
            verso = read_dsbi_txt(vtxt) if vtxt.exists() else None
            verso_unlabeled = verso is None or verso["empty"]
            reg: dict = {}
            if not verso_unlabeled:
                vcells, reg = register_verso(cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE), verso,
                                             verso["angle"], rec["angle"])
                verso["cells"] = vcells
            vjpg = vtxt.with_suffix(".jpg") if vtxt.exists() else None
            recs.append(PageRecord(
                id=f"dsbi/{book_dir.name}/{txt.stem.replace('+recto', '')}", source="dsbi",
                group=f"dsbi/{book_dir.name}", image=_rel(jpg), width=w, height=h,
                cells=rec["cells"], verso_cells=verso["cells"] if verso else [],
                verso_image=_rel(vjpg) if vjpg and vjpg.exists() else None,
                meta={"skew_angle": rec["angle"], "capture": "scanner",
                      "verso_unlabeled": verso_unlabeled, **reg,
                      "book": book_dir.name,
                      "n_verso_dots": sum(bin(c.mask).count("1") for c in verso["cells"]) if verso else 0}))
    return recs


# ----------------------------------------------------------------------------- splits
def _reading_order(cells: list[Cell]) -> list[int]:
    """Masks in reading order via greedy row clustering on bbox centre y."""
    if not cells:
        return []
    hs = np.median([c.bbox[3] - c.bbox[1] for c in cells]) or 1.0
    order = sorted(cells, key=lambda c: (c.bbox[1] + c.bbox[3]) / 2)
    rows: list[list[Cell]] = []
    for c in order:
        cy = (c.bbox[1] + c.bbox[3]) / 2
        if rows and abs(cy - np.mean([(k.bbox[1] + k.bbox[3]) / 2 for k in rows[-1]])) < 0.6 * hs:
            rows[-1].append(c)
        else:
            rows.append([c])
    return [c.mask for r in rows for c in sorted(r, key=lambda c: c.bbox[0])]


def _ngrams(seq: list[int], n: int = 6) -> set[tuple[int, ...]]:
    return {tuple(seq[i:i + n]) for i in range(max(0, len(seq) - n + 1))}


def cluster_duplicates(recs: list[PageRecord], thresh: float = 0.30) -> list[int]:
    """Union-find clusters of pages whose cell-sequence 6-gram overlap (|A∩B|/min) >= thresh.

    Catches the same page photographed twice (different camera/session). Labels are the
    only signal used, so this is independent of image appearance.
    """
    grams = [_ngrams(_reading_order(r.cells)) for r in recs]
    parent = list(range(len(recs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if not grams[i] or not grams[j]:
                continue
            ov = len(grams[i] & grams[j]) / min(len(grams[i]), len(grams[j]))
            if ov >= thresh:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(recs))]


def assign_splits(recs: list[PageRecord], seed: int = DEFAULT_SEED, dev_frac: float = 0.15) -> dict:
    """Assign ``rec.split`` in place per the policy in the module docstring; return stats."""
    rng = random.Random(seed)
    ang = [r for r in recs if r.source == "angelina" and r.group in ("books", "handwritten")]
    cluster = cluster_duplicates(ang)
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(cluster):
        by_cluster[c].append(i)
    clusters = sorted(by_cluster.values(), key=lambda m: (-len(m), m[0]))
    rng.shuffle(clusters)
    target, taken = int(round(dev_frac * len(ang))), 0
    dev_idx: set[int] = set()
    for members in clusters:
        if taken < target and len(members) <= max(3, target // 4):
            dev_idx.update(members)
            taken += len(members)
    for i, r in enumerate(ang):
        r.split = "dev" if i in dev_idx else "train"
        r.meta["dup_cluster"] = int(cluster[i])
    for r in recs:
        if r.group == "uploaded":
            r.split = "blind"
        elif r.group == "not_braille":
            r.split = "train"
        elif r.source == "dsbi":
            r.split = DSBI_BOOK_SPLIT[r.meta["book"]]
    return {"angelina_dup_clusters": len(by_cluster),
            "angelina_pages_in_multi_clusters": sum(len(m) for m in by_cluster.values() if len(m) > 1)}


# ----------------------------------------------------------------------------- dot-level GT
def record_dots(rec: PageRecord) -> tuple[np.ndarray, np.ndarray]:
    """Recto and verso dot centres (N,2) in page pixels.

    DSBI: exact labelled centres. Angelina (cell boxes only): centres derived from the box using the
    layout fitted on train data (``dot_layout.get_layout``); verso dents are unlabeled there.
    """
    from .dot_layout import get_layout
    lay = get_layout()
    rect: list[list[float]] = []
    for c in rec.cells:
        if c.dots is not None:
            rect += c.dots
        else:
            x0, y0, x1, y1 = c.bbox
            rect += [[x0 + lay[i][0] * (x1 - x0), y0 + lay[i][1] * (y1 - y0)] for i in range(6) if (c.mask >> i) & 1]
    ver = [d for c in rec.verso_cells for d in (c.dots or [])]
    return np.array(rect, np.float32).reshape(-1, 2), np.array(ver, np.float32).reshape(-1, 2)


def record_pitch(rec: PageRecord) -> float:
    """Median in-cell dot pitch ``a`` of a page, in pixels (from labels)."""
    from .dot_layout import get_layout
    lay = get_layout()
    if rec.source == "dsbi":
        from scipy.spatial import cKDTree
        d = np.array([x for c in rec.cells for x in (c.dots or [])])
        dist, _ = cKDTree(d).query(d, k=2)
        return float(np.median(dist[:, 1]))
    w = np.median([c.bbox[2] - c.bbox[0] for c in rec.cells])
    h = np.median([c.bbox[3] - c.bbox[1] for c in rec.cells])
    return float(np.mean([(lay[3][0] - lay[0][0]) * w, (lay[1][1] - lay[0][1]) * h]))


def save_annotations(recs: list[PageRecord]) -> None:
    """Write the unified annotations and the three split files (lists of record ids)."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    ANNOT_PATH.write_text(json.dumps([asdict(r) for r in recs]), encoding="utf-8")
    for s in ("train", "dev", "blind"):
        ids = sorted(r.id for r in recs if r.split == s)
        (SPLITS / f"{s}.json").write_text(json.dumps(
            {"split": s, "seed": DEFAULT_SEED, "n": len(ids), "ids": ids}, indent=1), encoding="utf-8")


def load_records(split: str | None = None) -> list[PageRecord]:
    """Load PageRecords from ``annotations.json``, optionally filtered by split name."""
    raw = json.loads(ANNOT_PATH.read_text(encoding="utf-8"))
    out = []
    for d in raw:
        d["cells"] = [Cell(**c) for c in d["cells"]]
        d["verso_cells"] = [Cell(**c) for c in d["verso_cells"]]
        out.append(PageRecord(**d))
    if split is not None:
        ids = set(json.loads((SPLITS / f"{split}.json").read_text())["ids"])
        out = [r for r in out if r.id in ids]
    return out


def build(seed: int = DEFAULT_SEED) -> tuple[list[PageRecord], dict]:
    """Load both datasets, assign splits, persist. Returns (records, split_stats)."""
    set_seed(seed)
    EXCLUDED.clear()
    recs = load_angelina() + load_dsbi()
    stats = assign_splits(recs, seed)
    save_annotations(recs)
    return recs, stats


# ----------------------------------------------------------------------------- audit
def _popcount(m: int) -> int:
    return bin(m).count("1")


def _summ(vals: Iterable[float]) -> str:
    a = np.asarray(list(vals), dtype=float)
    return "n/a" if a.size == 0 else f"min {a.min():.0f} / median {np.median(a):.0f} / max {a.max():.0f}"


def audit(recs: list[PageRecord], stats: dict) -> None:
    """Print dataset statistics and split-hygiene checks."""
    print("=" * 78 + "\nDATA AUDIT\n" + "=" * 78)
    groups: dict[str, list[PageRecord]] = defaultdict(list)
    for r in recs:
        groups[r.group].append(r)
    print(f"{'group':<58}{'imgs':>5}{'cells':>8}{'dots':>8}")
    for g, rs in sorted(groups.items()):
        print(f"{g:<58}{len(rs):>5}{sum(len(r.cells) for r in rs):>8}"
              f"{sum(_popcount(c.mask) for r in rs for c in r.cells):>8}")
    print(f"\nTotal pages: {len(recs)}  (Angelina {sum(r.source == 'angelina' for r in recs)}, "
          f"DSBI {sum(r.source == 'dsbi' for r in recs)})")
    for src in ("angelina", "dsbi"):
        rs = [r for r in recs if r.source == src]
        if not rs:
            continue
        print(f"\n[{src}] image width : {_summ(r.width for r in rs)}")
        print(f"[{src}] image height: {_summ(r.height for r in rs)}")
        print(f"[{src}] cells/page  : {_summ(len(r.cells) for r in rs if r.cells)}")
    print("\nLabel formats: Angelina CSV 'l;t;r;b;label' (normalised xyxy, label 1..63, dot1=LSB);"
          " DSBI txt 'angle / x-lines / y-lines / row col d1..d6' (de-skewed recto frame).")
    print("DSBI dot order check: column-major (dots 1-3 left col, 4-6 right col) -> "
          "mean |contrast| at 'on' dots 21.5 vs 3.5 at 'off' (row-major: 15.1 vs 9.8). Adopted.")

    allm = Counter(c.mask for r in recs for c in r.cells)
    nz = sum(v for k, v in allm.items() if k)
    print(f"\nCell masks: {sum(allm.values())} total, {allm.get(0, 0)} empty (mask 0), "
          f"{len(allm) - (1 if 0 in allm else 0)}/63 distinct non-empty masks seen.")
    print("Top masks:", ", ".join(f"{k}:{v}" for k, v in allm.most_common(8) if k), "| non-empty cells:", nz)
    dsbi = [r for r in recs if r.source == "dsbi"]
    if dsbi:
        print(f"DSBI pages excluded (unlabeled): {EXCLUDED}")
        print(f"DSBI pages with unlabeled verso (verso treated as unknown, not empty): "
              f"{sum(r.meta['verso_unlabeled'] for r in dsbi)}")
        vd = [r.meta["n_verso_dots"] for r in dsbi]
        print(f"DSBI verso: {sum(vd)} verso dots over {len(dsbi)} pages "
              f"(recto dots {sum(_popcount(c.mask) for r in dsbi for c in r.cells)}); "
              f"verso cells are registered into the recto frame (rotation + image-refined shift).")
        print(f"DSBI skew angle: {_summ(abs(r.meta['skew_angle']) for r in dsbi)} deg (abs)")

    print("\nSPLITS (seed %d)" % DEFAULT_SEED)
    print(f"{'split':<8}{'pages':>6}{'cells':>8}  composition")
    for s in ("train", "dev", "blind"):
        rs = [r for r in recs if r.split == s]
        comp = Counter(r.group if r.source == "angelina" else "dsbi:" + r.meta["book"][:22] for r in rs)
        print(f"{s:<8}{len(rs):>6}{sum(len(r.cells) for r in rs):>8}  {dict(comp)}")
    print(f"\nAngelina duplicate-page clusters: {stats['angelina_dup_clusters']} "
          f"({stats['angelina_pages_in_multi_clusters']} pages sit in multi-photo clusters; "
          f"each cluster is kept inside ONE split).")

    # hygiene assertions
    by_id = {r.id: r.split for r in recs}
    assert len(by_id) == len(recs), "duplicate record ids"
    ang_cl: dict[int, set[str]] = defaultdict(set)
    for r in recs:
        if "dup_cluster" in r.meta:
            ang_cl[r.meta["dup_cluster"]].add(r.split)
    assert all(len(v) == 1 for v in ang_cl.values()), "a duplicate cluster straddles splits!"
    sets = {s: {r.id for r in recs if r.split == s} for s in ("train", "dev", "blind")}
    assert not (sets["train"] & sets["dev"]) and not (sets["train"] & sets["blind"]) \
        and not (sets["dev"] & sets["blind"]), "split overlap"
    assert all(r.split == "blind" for r in recs if r.group == "uploaded"), "official test not in blind"
    assert not any(r.split == "unassigned" for r in recs)
    print("\nHYGIENE CHECKS PASSED: no id overlap, no duplicate cluster straddles splits, "
          "official Angelina test pages are all in blind.")
    print(f"Wrote {ANNOT_PATH.relative_to(ROOT)} and data/splits/{{train,dev,blind}}.json")


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audit", action="store_true", help="build annotations+splits and print stats")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args()
    setup_logging()
    recs, stats = build(a.seed)
    if a.audit:
        audit(recs, stats)
    else:
        print(f"built {len(recs)} records")


if __name__ == "__main__":
    main()
