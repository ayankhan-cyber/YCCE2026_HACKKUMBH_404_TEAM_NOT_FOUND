"""Phase 6 -- evaluation on dev (and, only with --final, on the blind split).

    python -m src.evaluate --calibrate                     # pick detector threshold on DEV only
    python -m src.evaluate --split dev --out logs/eval_dev.json
    python -m src.evaluate --split blind --final           # run once, at the very end
    python -m src.evaluate --input photo.jpg --seed 42     # single-image reproduce (prints text)

Metrics: dot- and cell-level P/R/F1, Character Error Rate, recto/verso false-positive rate, F1 under
rotated light (real-image rotations + synthetic relighting), baselines and inference-time ablations.
The blind split is refused unless ``--final`` is given and is never used for any threshold.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from . import dataset as D
from . import decode
from .metrics import match_points, prf, verso_false_positives
from .pipeline import Detector, Pipeline
from .preprocess import TARGET_PITCH, flatten_illumination, preprocess
from .synth import render_relief
from .utils import ROOT, set_seed, setup_logging

log = logging.getLogger("evaluate")


# ----------------------------------------------------------------------------- text / cells
def lev(a: str, b: str) -> int:
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _wlev(a: list, b: list) -> int:
    """Word-level Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1]


def gt_text(cells: list[D.Cell]) -> str:
    """Reference page text from labelled cells: row clustering, spaces from horizontal gaps, Grade-1 decode."""
    if not cells:
        return ""
    w = float(np.median([c.bbox[2] - c.bbox[0] for c in cells]))
    h = float(np.median([c.bbox[3] - c.bbox[1] for c in cells]))
    rows: list[list[D.Cell]] = []
    for c in sorted(cells, key=lambda c: (c.bbox[1] + c.bbox[3]) / 2):
        cy = (c.bbox[1] + c.bbox[3]) / 2
        if rows and abs(cy - np.mean([(k.bbox[1] + k.bbox[3]) / 2 for k in rows[-1]])) < 0.6 * h:
            rows[-1].append(c)
        else:
            rows.append([c])
    lines = []
    for r in rows:
        r = sorted(r, key=lambda c: c.bbox[0])
        ms: list[int | None] = [r[0].mask]
        for a, b in zip(r, r[1:]):
            gap = int(round((b.bbox[0] - a.bbox[0]) / (w * 1.04))) - 1   # cell pitch ~ 1.04 box width
            ms += [None] * min(max(gap, 0), 3)
            ms.append(b.mask)
        lines.append(ms)
    return decode.decode_lines(lines)


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def cell_match(pred: list[dict], gt: list[D.Cell], need_mask: bool) -> tuple[int, int, int]:
    """Greedy IoU>=0.5 one-to-one matching of predicted to GT cells (optionally requiring equal mask)."""
    used = set()
    tp = 0
    for p in sorted(pred, key=lambda c: -c["confidence"]):
        best, bj = 0.5, -1
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = _iou(p["bbox"], g.bbox)
            if v >= best and (not need_mask or p["mask"] == g.mask):
                best, bj = v, j
        if bj >= 0:
            used.add(bj); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


# ----------------------------------------------------------------------------- baselines
def baseline_threshold(img: np.ndarray, prep) -> np.ndarray:
    """Naive: adaptive threshold on raw (un-flattened) gray, blob centroids with plausible area."""
    g = cv2.GaussianBlur(prep.gray, (0, 0), 1.0)
    t = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 6)
    n, _, st, cen = cv2.connectedComponentsWithStats(t)
    k = [i for i in range(1, n) if 4 <= st[i, 4] <= (0.6 * TARGET_PITCH) ** 2 * 3]
    return np.c_[cen[k], np.ones(len(k))] if k else np.zeros((0, 3))


def baseline_hough(img: np.ndarray, prep) -> np.ndarray:
    """Hough-circle detector on raw gray at the expected dot radius."""
    g = cv2.GaussianBlur(prep.gray, (0, 0), 1.5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1, TARGET_PITCH * 0.7, param1=60, param2=9,
                         minRadius=int(TARGET_PITCH * 0.18), maxRadius=int(TARGET_PITCH * 0.45))
    return np.c_[c[0][:, :2], np.ones(len(c[0]))] if c is not None else np.zeros((0, 3))


def _flat_to_orig(pts: np.ndarray, prep) -> np.ndarray:
    from .pipeline import _map_back
    return _map_back(pts, prep) if len(pts) else np.zeros((0, 2))


# ----------------------------------------------------------------------------- per-page eval
def eval_page(P: Pipeline, r: D.PageRecord, **kw) -> dict:
    """Run one page; return counts for every metric."""
    img = cv2.imread(r.image)
    t0 = time.time()
    o = P.run(img, **kw)
    dt = time.time() - t0
    rect, ver = D.record_dots(r) if r.group != "not_braille" else (np.zeros((0, 2)), np.zeros((0, 2)))
    tol = 0.35 * D.record_pitch(r) if r.group != "not_braille" else 4.0
    pr = np.array(o["dots_orig"]).reshape(-1, 2)
    sc = np.array(o["dots_flat"]).reshape(-1, 3)[:, 2] if len(pr) else np.zeros(0)
    tp, fp, fn = match_points(np.c_[pr, sc], rect, tol)
    res = dict(id=r.id, source=r.source, group=r.group, dot=(tp, fp, fn), sec=dt, flags=o["flags"])
    if r.source == "dsbi" and not r.meta.get("verso_unlabeled", True) and len(ver):
        res["verso"] = verso_false_positives(np.c_[pr, sc], ver, rect, tol)
    if r.group != "not_braille":
        res["cell_det"] = cell_match(o["cells"], r.cells, False)
        res["cell_exact"] = cell_match(o["cells"], r.cells, True)
        ref, hyp = gt_text(r.cells), o["text"]
        res["cer"] = (lev(hyp, ref), len(ref))
        rw, hw = ref.split(), hyp.split()
        res["wer"] = (_wlev(hw, rw), len(rw))
        res["page_exact"] = (int(hyp.strip() == ref.strip()), 1)
    else:
        res["false_cells"] = len(o["cells"])
    return res


def aggregate(rows: list[dict]) -> dict:
    """Micro-averaged metrics over pages."""
    def s(key, i):
        return sum(r[key][i] for r in rows if key in r)
    out = {"pages": len(rows), "braille_pages": sum(r["group"] != "not_braille" for r in rows)}
    out["dot_P"], out["dot_R"], out["dot_F1"] = [round(v, 4) for v in prf(s("dot", 0), s("dot", 1), s("dot", 2))]
    out["cell_det_P"], out["cell_det_R"], out["cell_det_F1"] = [round(v, 4) for v in prf(s("cell_det", 0), s("cell_det", 1), s("cell_det", 2))]
    out["cell_exact_P"], out["cell_exact_R"], out["cell_exact_F1"] = [round(v, 4) for v in prf(s("cell_exact", 0), s("cell_exact", 1), s("cell_exact", 2))]
    out["CER"] = round(s("cer", 0) / max(s("cer", 1), 1), 4)
    out["char_accuracy"] = round(1 - out["CER"], 4)
    out["WER"] = round(s("wer", 0) / max(s("wer", 1), 1), 4)
    out["exact_page_accuracy"] = round(s("page_exact", 0) / max(s("page_exact", 1), 1), 4)
    vn = s("verso", 1)
    out["verso_FPR"] = round(s("verso", 0) / vn, 4) if vn else None
    out["verso_dents_scored"] = vn
    neg = [r for r in rows if r["group"] == "not_braille"]
    out["false_cells_per_negative_page"] = round(sum(r["false_cells"] for r in neg) / len(neg), 2) if neg else None
    out["sec_per_page"] = round(float(np.mean([r["sec"] for r in rows])), 2)
    out["page_detect_fallback_rate"] = round(float(np.mean([not r["flags"].get("page_found", False) for r in rows])), 3)
    return out


def run_split(P: Pipeline, recs, **kw) -> tuple[dict, list[dict]]:
    rows = []
    for i, r in enumerate(recs):
        rows.append(eval_page(P, r, **kw))
        if (i + 1) % 10 == 0:
            log.info("%d/%d pages", i + 1, len(recs))
    return aggregate(rows), rows


# ----------------------------------------------------------------------------- lighting robustness
def lighting_robustness(P: Pipeline, recs, n_pages: int = 6, seed: int = 42) -> dict:
    """(a) real photos rotated 0/90/180/270 (= light rotated relative to the page);
    (b) synthetic re-lighting of dev pages from GT dots under top / right / bottom / left / oblique light."""
    out: dict = {"real_rotation": {}, "synthetic_relight": {}}
    pages = [r for r in recs if r.group != "not_braille"]
    rng = np.random.RandomState(seed)
    ang = [r for r in pages if r.source == "angelina"]
    for rot in (0, 90, 180, 270):
        tot = np.zeros(3, int)
        for r in ang[:n_pages]:
            img = cv2.imread(r.image)
            rect, _ = D.record_dots(r)
            h, w = img.shape[:2]
            code = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot]
            im2 = img if code is None else cv2.rotate(img, code)
            if rot == 90: rect2 = np.c_[h - 1 - rect[:, 1], rect[:, 0]]
            elif rot == 180: rect2 = np.c_[w - 1 - rect[:, 0], h - 1 - rect[:, 1]]
            elif rot == 270: rect2 = np.c_[rect[:, 1], w - 1 - rect[:, 0]]
            else: rect2 = rect
            o = P.run(im2, keep_debug=False, use_page_detect=False)
            pr = np.array(o["dots_orig"]).reshape(-1, 2)
            tot += match_points(np.c_[pr, np.ones(len(pr))], rect2, 0.35 * D.record_pitch(r))
        out["real_rotation"][str(rot)] = round(prf(*tot)[2], 4)
    names = {"light_from_top": 270, "light_from_right": 0, "light_from_bottom": 90, "light_from_left": 180, "oblique_30deg": 330}
    for name, deg in names.items():
        tot = np.zeros(3, int)
        for r in pages[:n_pages]:
            rect, ver = D.record_dots(r)
            s = TARGET_PITCH / D.record_pitch(r)
            rect, ver = rect * s, ver * s
            cx, cy = np.median(rect, 0)
            S = 384
            keep = lambda p: p[(abs(p[:, 0] - cx) < S / 2) & (abs(p[:, 1] - cy) < S / 2)] - [cx - S / 2, cy - S / 2] if len(p) else p
            rc, vc = keep(rect), keep(ver)
            img = render_relief((S, S), rc, vc, TARGET_PITCH, deg, np.random.RandomState(int(rng.randint(1 << 30))), falloff=0.4)
            flat = flatten_illumination(img, 5 * TARGET_PITCH)
            d = P.det(flat)
            tot += match_points(d.recto, rc, 3.5)
        out["synthetic_relight"][name] = round(prf(*tot)[2], 4)
    for k in out:
        v = list(out[k].values())
        out[k]["_max_drop"] = round(max(v) - min(v), 4)
    return out


# ----------------------------------------------------------------------------- baselines
def baselines(recs, max_pages: int = 25) -> dict:
    res = {}
    for name, fn in (("threshold_raw_gray", baseline_threshold), ("hough_circles", baseline_hough)):
        tot = np.zeros(3, int)
        for r in [x for x in recs if x.group != "not_braille"][:max_pages]:
            img = cv2.imread(r.image)
            prep = preprocess(img, use_flatten=False)
            pts = fn(img, prep)
            po = _flat_to_orig(pts, prep)
            rect, _ = D.record_dots(r)
            tot += match_points(np.c_[po, np.ones(len(po))] if len(po) else np.zeros((0, 3)), rect, 0.35 * D.record_pitch(r))
        p, rc, f = prf(*tot)
        res[name] = dict(P=round(p, 4), R=round(rc, 4), F1=round(f, 4), pages=min(max_pages, len(recs)))
    return res


# ----------------------------------------------------------------------------- calibration (dev only)
def calibrate(P: Pipeline, recs, out: Path) -> float:
    """Choose the detector's peak threshold maximising dev dot-F1; save next to the checkpoint."""
    pages = [r for r in recs if r.group != "not_braille"][::2]
    best, bt = -1, 0.3
    table = {}
    cache = []
    for r in pages:
        img = cv2.imread(r.image)
        prep = preprocess(img)
        cache.append((r, prep, P.det(prep.flat, thr=0.15)))
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6):
        tot = np.zeros(3, int)
        for r, prep, d in cache:
            pts = d.recto[d.recto[:, 2] >= thr]
            rect, _ = D.record_dots(r)
            tot += match_points(np.c_[_flat_to_orig(pts, prep), pts[:, 2]] if len(pts) else np.zeros((0, 3)), rect, 0.35 * D.record_pitch(r))
        f = prf(*tot)[2]
        table[thr] = round(f, 4)
        if f > best:
            best, bt = f, thr
    out.write_text(json.dumps({"thr": bt, "dev_f1_by_thr": table, "split": "dev", "n_pages": len(pages)}, indent=1))
    log.info("calibrated thr=%.2f %s", bt, table)
    return bt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "blind", "train"])
    ap.add_argument("--final", action="store_true", help="required to touch the blind split")
    ap.add_argument("--ckpt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out")
    ap.add_argument("--input")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--full", action="store_true", help="also run lighting robustness + baselines")
    ap.add_argument("--no-flatten", action="store_true")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--no-polarity", action="store_true")
    a = ap.parse_args()
    setup_logging()
    set_seed(a.seed)
    if a.input:
        P = Pipeline(a.ckpt, a.seed)
        o = P.run(cv2.imread(a.input), keep_debug=False, auto_orient=True)
        print(o["text"])
        return
    if a.split == "blind" and not a.final:
        raise SystemExit("blind split is reserved for the final evaluation: pass --final (and do not tune on it)")
    P = Pipeline(a.ckpt, a.seed)
    recs = D.load_records(a.split)
    if a.calibrate:
        if a.split != "dev":
            raise SystemExit("calibration is dev-only")
        calibrate(P, recs, P.det.ckpt.parent / "threshold.json")
        return
    kw = dict(use_flatten=not a.no_flatten, use_head=not a.no_head, use_polarity=not a.no_polarity, keep_debug=False)
    agg, rows = run_split(P, recs, **kw)
    report = dict(split=a.split, seed=a.seed, ckpt=str(P.det.ckpt.relative_to(ROOT)), thr=P.det.thr, flags=kw, **agg)
    by_src = {}
    for s in ("angelina", "dsbi"):
        sub = [r for r in rows if r["source"] == s]
        if sub:
            by_src[s] = aggregate(sub)
    report["by_source"] = by_src
    if a.full:
        report["lighting"] = lighting_robustness(P, recs, seed=a.seed)
        report["baselines"] = baselines(recs)
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
