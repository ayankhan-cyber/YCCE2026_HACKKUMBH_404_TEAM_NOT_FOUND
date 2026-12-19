"""Phase 5 -- one call from photo to text, cells, confidences and debug views.

    from src.pipeline import Pipeline
    out = Pipeline().run(cv2.imread("photo.jpg"))
    out["text"], out["cells"], out["grid_debug"]

Fully offline; the detector checkpoint (trained from random init by ``src.train``) is loaded from disk.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from . import decode, grid, verso
from . import flagmodel
from .model import extract_dots, make_model
from .preprocess import TARGET_PITCH, Prep, preprocess
from .shadow import FeatureConfig, compute_features, estimate_light
from .utils import ROOT, set_seed

log = logging.getLogger(__name__)
CONF_HIGH, CONF_MED = 0.70, 0.45   # overlay colour thresholds (green / amber / red)
TILE, OVERLAP = 768, 48


@dataclass
class Detections:
    """Raw detector output on one flattened page (flat-frame coordinates)."""

    recto: np.ndarray          # (N,3) x,y,score  (before verso rejection)
    verso: np.ndarray          # (M,3)
    heat_r: np.ndarray         # (h/2,w/2) sigmoid
    heat_v: np.ndarray
    relief: np.ndarray         # (h,w) relief channel (+ = raised)
    feats_vis: np.ndarray      # uint8 micro-shadow visualisation
    theta: float
    sign_scores: tuple = (0.0, 0.0)


def default_checkpoint() -> Path:
    """Checkpoint selected on the DEV split (name stored in checkpoints/FINAL; falls back to ``main``)."""
    f = ROOT / "checkpoints" / "FINAL"
    run = f.read_text().strip() if f.exists() else "main"
    return ROOT / "checkpoints" / run / "best.pt"


class Detector:
    """Wraps a trained DotNet checkpoint; tiled full-page inference."""

    def __init__(self, ckpt: str | Path | None = None, device: str | None = None, thr: float | None = None):
        ckpt = Path(ckpt).resolve() if ckpt else default_checkpoint()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        d = torch.load(ckpt, map_location=self.device, weights_only=False)
        self.cfg = FeatureConfig(**d["cfg"])
        self.model = make_model((d.get("args") or {}).get("arch", "dotnet")).to(self.device)
        self.model.load_state_dict(d["model"])
        self.model.eval()
        tj = ckpt.parent / "threshold.json"      # chosen on the dev split only (src.evaluate --calibrate)
        self.thr = thr if thr is not None else (json.loads(tj.read_text())["thr"] if tj.exists() else 0.3)
        self.ckpt = ckpt

    @torch.no_grad()
    def __call__(self, flat: np.ndarray, thr: float | None = None, theta: float | None = None,
                 sign_search: bool = True) -> Detections:
        """Detect on a flattened page in the light frame. The light *axis* is estimated reliably but its *sign*
        (which side the flashlight is on) is not, so both signs are tried and the hypothesis whose detections
        are more confident (higher mean peak score) wins."""
        if theta is None:
            x0 = torch.from_numpy(flat)[None, None].to(self.device).float() / 127.5 - 1.0
            theta = float(estimate_light(x0, self.cfg)[0][0])
        a = self._run(flat, theta, thr)
        if not sign_search:
            return a
        b = self._run(flat, theta + np.pi, thr)
        ms = lambda d: float(d.recto[:, 2].mean()) if len(d.recto) else 0.0
        win, lose = (b, a) if ms(b) > ms(a) else (a, b)
        win.sign_scores = (ms(a), ms(b))
        return win

    @torch.no_grad()
    def _run(self, flat: np.ndarray, theta: float, thr: float | None) -> Detections:
        """One detection pass with the page rotated so that light azimuth ``theta`` points along +x."""
        h, w = flat.shape
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, s], [-s, c]])
        Wc, Hc = int(np.ceil(abs(w * c) + abs(h * s))), int(np.ceil(abs(w * s) + abs(h * c)))
        Wc, Hc = Wc + Wc % 2, Hc + Hc % 2
        b = np.array([Wc / 2, Hc / 2]) - R @ np.array([w / 2, h / 2])
        canon = cv2.warpAffine(flat, np.hstack([R, b[:, None]]), (Wc, Hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x = torch.from_numpy(canon)[None, None].to(self.device)
        feats, _ = compute_features(x, torch.zeros(1, device=self.device), self.cfg)
        out = torch.zeros(1, 4, Hc // 2, Wc // 2, device=self.device)
        step = TILE - 2 * OVERLAP
        for y0 in range(0, max(Hc - 2 * OVERLAP, 1), step):
            for x0 in range(0, max(Wc - 2 * OVERLAP, 1), step):
                ya, xa = min(y0, max(Hc - TILE, 0)), min(x0, max(Wc - TILE, 0))
                ya, xa = ya - ya % 2, xa - xa % 2
                tile = feats[:, :, ya:ya + TILE, xa:xa + TILE]
                th_, tw_ = (tile.shape[2] // 2) * 2, (tile.shape[3] // 2) * 2
                o = self.model(tile[:, :, :th_, :tw_])
                m = OVERLAP // 2
                oy0, ox0 = ya // 2, xa // 2
                ys = slice(0 if ya == 0 else m, o.shape[2]); xs = slice(0 if xa == 0 else m, o.shape[3])
                out[:, :, oy0 + ys.start:oy0 + o.shape[2], ox0 + xs.start:ox0 + o.shape[3]] = o[:, :, ys, xs]
        dets = extract_dots(out, self.thr if thr is None else thr)[0]
        heat = torch.sigmoid(out[0, :2]).cpu().numpy()
        relief = feats[0, verso.RELIEF_CH].cpu().numpy()
        # ---- back to the input frame:  p = R^T (q - b)
        back = lambda q: (q - b) @ R
        rec, ver = dets["recto"].copy(), dets["verso"].copy()
        for d in (rec, ver):
            if len(d):
                d[:, :2] = back(d[:, :2])
        ins = lambda d: d[(d[:, 0] >= 0) & (d[:, 0] < w) & (d[:, 1] >= 0) & (d[:, 1] < h)] if len(d) else d
        rec, ver = ins(rec), ins(ver)
        A = R.T
        Mfull = np.hstack([A, (-A @ b)[:, None]])
        Mheat = np.hstack([A, (-A @ b / 2)[:, None]])
        wb = lambda m, M, size: cv2.warpAffine(m.astype(np.float32), M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        heat_r, heat_v = wb(heat[0], Mheat, (w // 2, h // 2)), wb(heat[1], Mheat, (w // 2, h // 2))
        relief = wb(relief, Mfull, (w, h))
        vis = np.clip(relief * 60 + 128, 0, 255).astype(np.uint8)
        return Detections(rec, ver, heat_r, heat_v, relief, vis, float(theta))


def _map_back(pts_flat: np.ndarray, prep: Prep) -> np.ndarray:
    """Flat-frame points -> original-image pixel coordinates."""
    p = pts_flat[:, :2] / prep.scale
    if prep.H is None:
        return p
    inv = np.linalg.inv(prep.H)
    return cv2.perspectiveTransform(p.reshape(-1, 1, 2).astype(np.float64), inv).reshape(-1, 2)


def _orient_score(lines: list[list[int | None]]) -> float:
    """Log-likelihood of the decoded Grade-1 letters under English letter frequencies (orientation check)."""
    freq = dict(zip("etaoinshrdlcumwfgypbvkjxqz", [12.7, 9.1, 8.2, 7.5, 7.0, 6.7, 6.3, 6.1, 6.0, 4.3, 4.0, 2.8, 2.8, 2.4, 2.4, 2.2,
                                                    2.0, 2.0, 1.9, 1.5, 1.0, 0.8, 0.15, 0.15, 0.1, 0.07]))
    s = n = 0
    for l in lines:
        for ch in decode._lookup_decode(l).lower():
            if ch in freq:
                s += np.log(freq[ch] / 100); n += 1
            elif ch not in " .,;:'-!?\"0123456789":
                s += np.log(1e-4); n += 1
    return s / max(n, 1)


class Pipeline:
    """image -> {text, cells, grid_debug, ...}."""

    def __init__(self, ckpt: str | Path | None = None, seed: int = 42, device: str | None = None):
        set_seed(seed)
        self.det = Detector(ckpt, device)
        self.flag = flagmodel.load(self.det.ckpt)       # learned review score (optional)
        self.conf_high, self.conf_med = (self.flag.hi, self.flag.med) if self.flag else (CONF_HIGH, CONF_MED)

    def _refine_scale(self, img, prep, d, use_flatten, use_page_detect):
        """Pick the scale at which the detector's dots sit one TARGET_PITCH apart.

        Autocorrelation can lock onto the cell pitch (~2.4x) or be ~20% off. Candidates (the estimate and
        fractions of it) are scored by how many detections have a nearest neighbour at the in-cell pitch;
        the winner is then fine-corrected by its median nearest-neighbour distance.
        """
        T = TARGET_PITCH

        def stats(dd):
            p = dd.recto
            if len(p) < 8:
                return 0.0, None
            nn = cKDTree(p[:, :2]).query(p[:, :2], k=2)[0][:, 1]
            return float(((nn > 0.75 * T) & (nn < 1.3 * T)).sum()), float(np.median(nn))

        def make(pt):
            c = preprocess(img, pitch=float(pt), use_flatten=use_flatten, use_page_detect=use_page_detect)
            c.flags.update(pitch_estimated=True, pitch_refined=True)
            return c, self.det(c.flat, sign_search=False)

        sc, m = stats(d)
        best = (sc, prep, d, m)
        if not (m is not None and sc >= 150 and abs(m - T) < 0.7):
            for f in (1 / 2.4, 1 / 1.5, 0.8):
                c, dd = make(prep.pitch * f)
                s2, m2 = stats(dd)
                if s2 > best[0]:
                    best = (s2, c, dd, m2)
            sc, cur, cd, m = best
            if m is not None and abs(m - T) >= 0.7:
                c, dd = make(cur.pitch * m / T)
                s2, m2 = stats(dd)
                if s2 >= 0.9 * sc:
                    best = (s2, c, dd, m2)
        return best[1], best[2]

    def run(self, img: np.ndarray, *, use_flatten: bool = True, use_page_detect: bool = True, pitch: float | None = None,
            use_head: bool = True, use_polarity: bool = True, auto_orient: bool = False, keep_debug: bool = True,
            script: str = "english") -> dict:
        """Run the full chain on a BGR image. ``pitch`` (original-image px) overrides pitch estimation."""
        t0 = time.time()
        prep = preprocess(img, pitch=pitch, use_flatten=use_flatten, use_page_detect=use_page_detect)
        t1 = time.time()
        d = self.det(prep.flat, sign_search=pitch is not None)
        if pitch is None:     # self-consistency: detected dots must sit one TARGET_PITCH apart; re-scale otherwise
            prep, d = self._refine_scale(img, prep, d, use_flatten, use_page_detect)
            d = self.det(prep.flat)
        t2 = time.time()
        kept, rej = verso.reject_verso(d.recto, d.heat_v, d.relief, use_head=use_head, use_polarity=use_polarity)
        res = grid.reconstruct(kept, TARGET_PITCH, d.heat_r)
        t3 = time.time()
        flip = 0
        if auto_orient and res.cells:
            best = (res.quality - 0.02 * _orient_score(res.lines), 0, res)
            for rot in (90, 180, 270):
                k = kept.copy()
                H_, W_ = prep.flat.shape
                if rot == 90:  k[:, :2] = np.c_[H_ - k[:, 1], k[:, 0]]
                elif rot == 180: k[:, :2] = np.c_[W_ - k[:, 0], H_ - k[:, 1]]
                else: k[:, :2] = np.c_[k[:, 1], W_ - k[:, 0]]
                r2 = grid.reconstruct(k, TARGET_PITCH, None)
                if r2.cells:
                    best = min(best, (r2.quality - 0.02 * _orient_score(r2.lines), rot, r2), key=lambda t: t[0])
            flip = best[1]
            if flip:
                log.info("page re-oriented by %d deg", flip)
                res = best[2]
        text = decode.decode_lines(res.lines, script)
        t4 = time.time()
        cells = []
        for c in res.cells:
            bb = np.array([[c.bbox[0], c.bbox[1]], [c.bbox[2], c.bbox[1]], [c.bbox[2], c.bbox[3]], [c.bbox[0], c.bbox[3]]])
            o = _map_back(bb, prep) if flip == 0 else bb / prep.scale
            cells.append(dict(bbox=[float(o[:, 0].min()), float(o[:, 1].min()), float(o[:, 0].max()), float(o[:, 1].max())],
                              bbox_flat=c.bbox, mask=c.mask, char=decode.char_for(c.mask), unicode=decode.to_unicode(c.mask),
                              confidence=round(c.conf, 4), line=c.line, index=c.k, residual=round(c.resid, 4),
                              slot_conf=[round(float(v), 3) for v in c.slot_conf]))
        if self.flag:
            self.flag.apply(cells)
        for c in cells:
            c["level"] = "high" if c["confidence"] >= self.conf_high else "medium" if c["confidence"] >= self.conf_med else "low"
        out = dict(thresholds=dict(high=self.conf_high, medium=self.conf_med), timings=dict(preprocess=t1 - t0, detect=t2 - t1, grid=t3 - t2, decode=t4 - t3), text=text, cells=cells, flags=prep.flags, orientation_deg=flip, decoder=decode.backend(),
                   lines_masks=res.lines, script=script, n_dots=int(len(kept)), n_verso_rejected=int(len(rej)),
                   light_dir_deg=float(np.rad2deg(d.theta)), grid_quality=res.quality,
                   dots_flat=kept.tolist(), dots_orig=_map_back(kept, prep).tolist() if len(kept) else [],
                   grid_debug=dict(angle_deg=res.angle_deg, cell_pitch=res.cell_pitch, pitch=res.pitch,
                                   n_lines=len(res.lines), lines=res.debug.get("lines", [])))
        if keep_debug:
            out["debug"] = dict(prep=prep, det=d, rejected=rej, grid=res)
        return out


def render_overlay(img: np.ndarray, out: dict, show_chars: bool = True) -> np.ndarray:
    """Original photo with confidence-coloured cell boxes (green / amber / red)."""
    vis = img.copy()
    t = max(1, int(round(vis.shape[1] / 700)))
    for c in out["cells"]:
        conf = c["confidence"]
        lv = c.get("level") or ("high" if conf >= CONF_HIGH else "medium" if conf >= CONF_MED else "low")
        col = {"high": (60, 170, 40), "medium": (0, 170, 255), "low": (40, 40, 220)}[lv]
        x0, y0, x1, y1 = map(int, c["bbox"])
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, t)
        if show_chars and c["char"].strip():
            cv2.putText(vis, c["char"], (x0, max(y0 - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t + 0.2, col, max(1, t - 1), cv2.LINE_AA)
    return vis


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="photo -> text")
    ap.add_argument("image"); ap.add_argument("--ckpt"); ap.add_argument("--overlay"); ap.add_argument("--orient", action="store_true")
    a = ap.parse_args()
    im = cv2.imread(a.image)
    o = Pipeline(a.ckpt).run(im, auto_orient=a.orient)
    print(o["text"])
    print({k: o[k] for k in ("flags", "n_dots", "n_verso_rejected", "light_dir_deg", "grid_quality", "decoder")})
    if a.overlay:
        cv2.imwrite(a.overlay, render_overlay(im, o))
