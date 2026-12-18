"""Phase 1 -- page detection, perspective deskew, scale normalisation, illumination flattening.

``preprocess(img_bgr)`` returns a :class:`Prep` with a *flattened grayscale page at a fixed dot pitch*
(``TARGET_PITCH`` px between neighbouring dots of a cell), ready for micro-shadow feature extraction.

Everything degrades gracefully: if no page quadrilateral is found the full frame is used and
``Prep.flags['page_found']`` is False; if the dot pitch cannot be estimated a page-width prior is used and
``flags['pitch_estimated']`` is False.
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

TARGET_PITCH = 10.0  # px between neighbouring dots of one cell after normalisation
MIN_PAGE_FRAC = 0.35  # a detected quad must cover at least this fraction of the frame


@dataclass
class Prep:
    """Result of preprocessing; every stage is kept for debugging / UI."""

    original: np.ndarray                 # BGR input
    warped: np.ndarray                   # BGR, perspective-corrected page (original scale)
    gray: np.ndarray                     # uint8 gray after scale normalisation, *before* flattening
    flat: np.ndarray                     # uint8 gray, scale-normalised and illumination-flattened
    quad: np.ndarray | None              # 4x2 page corners in the original image (tl,tr,br,bl)
    scale: float                         # multiply warped-page coordinates by this to get ``flat`` coordinates
    pitch: float                         # estimated dot pitch in warped-page pixels
    flags: dict = field(default_factory=dict)
    H: np.ndarray | None = None          # 3x3 original -> warped homography (None = identity / full frame)


# ----------------------------------------------------------------------------- page detection
def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def detect_page(img: np.ndarray) -> np.ndarray | None:
    """Largest convex quadrilateral covering >= ``MIN_PAGE_FRAC`` of the frame, or None.

    Tries an Otsu-brightness mask (page is brighter than the table) and a Canny-edge mask, on a
    downscaled copy, and returns the best quad in original-image coordinates.
    """
    h, w = img.shape[:2]
    sc = 700.0 / max(h, w)
    small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else img.copy()
    sc = min(sc, 1.0)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    area_img = g.shape[0] * g.shape[1]
    masks = []
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(otsu)
    masks.append(255 - otsu)
    edges = cv2.Canny(g, 30, 100)
    masks.append(cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2))
    best, best_area = None, 0.0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    for m in masks:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            a = cv2.contourArea(c)
            if a < MIN_PAGE_FRAC * area_img or a > 0.98 * area_img:
                continue  # too small, or just the frame itself
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
            if len(approx) == 4 and a > best_area:
                best, best_area = approx.reshape(4, 2), a
    return None if best is None else order_quad(best / sc)


def page_homography(quad: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """3x3 homography mapping ``quad`` to an upright rectangle, and that rectangle's (w, h)."""
    tl, tr, br, bl = quad
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst), (w, h)


def warp_page(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-warp ``quad`` to an upright rectangle (output size from the quad's edge lengths)."""
    Hm, (w, h) = page_homography(quad)
    return cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------------- illumination
def flatten_illumination(gray: np.ndarray, sigma: float, clahe_clip: float = 1.5) -> np.ndarray:
    """Remove slow illumination (flash falloff, vignetting) and equalise contrast.

    Background = morphological closing (removes dark dot shadows) smoothed with a large Gaussian
    (``sigma`` should be several dot-pitches so dipoles survive); output = gray / background,
    re-centred, then mild CLAHE. Returns uint8.
    """
    g = gray.astype(np.float32) + 1.0
    f = 4 if min(g.shape) >= 160 else 1          # the background is smooth: estimate it at 1/f resolution
    gs = cv2.resize(g, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) if f > 1 else g
    k = int(max(3, round(sigma * 1.5 / f))) | 1
    bg = cv2.morphologyEx(gs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), sigma / f)
    if f > 1:
        bg = cv2.resize(bg, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    ratio = g / np.maximum(bg, 1.0)
    out = np.clip((ratio - 1.0) * 160.0 + 128.0, 0, 255).astype(np.uint8)
    if clahe_clip > 0:
        out = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(out)
    return out


# ----------------------------------------------------------------------------- scale
def estimate_pitch(gray: np.ndarray, lo: float = 4.0, hi: float = 60.0) -> float | None:
    """Estimate the in-cell dot pitch ``a`` (px) from the periodicity of the micro-relief.

    Energy map = |gray - blur| (peaks at dots, absolute so shadow/highlight both count), its
    autocorrelation is computed by FFT (page-sized Hann window), and the *shortest* significant
    off-origin peak of the autocorrelation is the lattice step ``a`` (vertical/horizontal neighbours
    in a cell). Works on a copy downscaled to <= 1024 px; returns pitch in input pixels, or None.
    """
    h, w = gray.shape
    f = min(1.0, 1024.0 / max(h, w))
    g = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32) if f < 1 else gray.astype(np.float32)
    e = np.abs(g - cv2.GaussianBlur(g, (0, 0), 8 if f < 1 else 10))
    e = cv2.GaussianBlur(e, (0, 0), 1.2)
    # robust clip: strong print/text edges must not dominate
    e = np.minimum(e, np.percentile(e, 99))
    e -= e.mean()
    win = np.outer(np.hanning(e.shape[0]), np.hanning(e.shape[1])).astype(np.float32)
    F = np.fft.rfft2(e * win)
    ac = np.fft.fftshift(np.fft.irfft2(np.abs(F) ** 2, s=e.shape))
    ac /= ac.max() + 1e-9
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    R = int(hi * f) + 2
    patch = ac[cy - R:cy + R + 1, cx - R:cx + R + 1]
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    mx = cv2.dilate(patch, np.ones((5, 5), np.uint8))
    peaks = (patch >= mx - 1e-9) & (rr >= lo * f) & (rr <= hi * f) & (patch > 0.06)
    if not peaks.any():
        return None
    # shortest strong peak: threshold relative to the strongest off-origin peak
    pv = patch[peaks]
    keep = peaks & (patch >= 0.45 * pv.max())
    r = rr[keep].min()
    return float(r / f)


def prior_pitch(page_w: int) -> float:
    """Fallback when autocorrelation fails: ~30 cells per line, cell width ~2.4 pitch."""
    return page_w / (30.0 * 2.4)


# ----------------------------------------------------------------------------- driver
def preprocess(img: np.ndarray, pitch: float | None = None, use_flatten: bool = True,
               use_page_detect: bool = True, target_pitch: float = TARGET_PITCH) -> Prep:
    """Full Phase-1 chain. ``pitch`` can be supplied (training, from labels) to skip estimation."""
    flags: dict = {}
    quad = detect_page(img) if use_page_detect else None
    if quad is not None:   # a quad hugging the frame edge means the page is cut off by the frame: cropping would lose dots
        hh, ww = img.shape[:2]
        near = ((quad[:, 0] < 0.015 * ww) | (quad[:, 0] > 0.985 * ww) | (quad[:, 1] < 0.015 * hh) | (quad[:, 1] > 0.985 * hh)).sum()
        if near >= 2:
            quad = None
            flags["page_clipped_by_frame"] = True
    flags["page_found"] = quad is not None
    warped = warp_page(img, quad) if quad is not None else img.copy()
    gray0 = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if pitch is None:
        pitch = estimate_pitch(gray0)
        flags["pitch_estimated"] = pitch is not None
        if pitch is None:
            pitch = prior_pitch(gray0.shape[1])
    else:
        flags["pitch_estimated"] = False
        flags["pitch_given"] = True
    scale = target_pitch / pitch
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    gray = cv2.resize(gray0, None, fx=scale, fy=scale, interpolation=interp) if abs(scale - 1) > 1e-3 else gray0
    flat = flatten_illumination(gray, sigma=5 * target_pitch) if use_flatten else gray
    return Prep(img, warped, gray, flat, quad, float(scale), float(pitch), flags,
                page_homography(quad)[0] if quad is not None else None)


def save_debug(prep: Prep, out: Path, stem: str = "page") -> None:
    """Write per-stage images and a before/after figure."""
    out.mkdir(parents=True, exist_ok=True)
    vis = prep.original.copy()
    if prep.quad is not None:
        cv2.polylines(vis, [prep.quad.astype(np.int32)], True, (0, 200, 0), max(2, vis.shape[1] // 300))
    cv2.imwrite(str(out / f"{stem}_1_detect.jpg"), vis)
    cv2.imwrite(str(out / f"{stem}_2_warped.jpg"), prep.warped)
    cv2.imwrite(str(out / f"{stem}_3_scaled_gray.png"), prep.gray)
    cv2.imwrite(str(out / f"{stem}_4_flat.png"), prep.flat)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 7))
    ax[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax[0].set_title("input + detected page" + ("" if prep.quad is not None else " (FALLBACK: full frame)"))
    h, w = prep.flat.shape
    e = cv2.GaussianBlur(np.abs(prep.gray.astype(np.float32) - cv2.GaussianBlur(prep.gray.astype(np.float32), (0, 0), 8)), (0, 0), 20)
    cy, cx = np.unravel_index(e.argmax(), e.shape)  # crop around the densest relief
    y0, x0 = int(np.clip(cy - 110, 0, max(0, h - 220))), int(np.clip(cx - 160, 0, max(0, w - 320)))
    c = (slice(y0, y0 + 220), slice(x0, x0 + 320))
    ax[1].imshow(prep.gray[c], cmap="gray", vmin=0, vmax=255); ax[1].set_title(f"before flatten (crop), pitch={prep.pitch:.1f}px -> {TARGET_PITCH:.0f}px")
    ax[2].imshow(prep.flat[c], cmap="gray", vmin=0, vmax=255); ax[2].set_title("after flatten + CLAHE (crop)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{stem}_before_after.png", dpi=90)
    plt.close(fig)


def main() -> None:
    """CLI: ``python -m src.preprocess --in <img> --out <dir>``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    img = cv2.imread(a.inp)
    if img is None:
        raise SystemExit(f"cannot read {a.inp}")
    p = preprocess(img)
    save_debug(p, Path(a.out), Path(a.inp).stem)
    print({"flags": p.flags, "pitch_px": round(p.pitch, 2), "scale": round(p.scale, 3), "out_shape": p.flat.shape})


if __name__ == "__main__":
    main()
