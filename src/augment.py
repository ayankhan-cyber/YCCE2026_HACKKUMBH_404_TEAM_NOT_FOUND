"""Augmentation (Phase 3): geometry (rotation / scale / perspective / page-bow), photometric (brightness
gradients, gamma, blur, noise, JPEG) and simulated directional lighting (``synth.render_relief``).

Geometry is a single warp  p_src = M @ (p_out + D(p_out))  where M is a homography (rotation, scale,
perspective, translation) and D a smooth displacement field that bows text lines. Annotations are mapped
forward through the exact inverse, so image and labels stay consistent.
"""
from __future__ import annotations

import cv2
import numpy as np

from .preprocess import TARGET_PITCH, flatten_illumination
from .synth import render_relief

S = 256  # training crop size (px at target pitch)


def _disp(p: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Smooth bow displacement field for output points p (N,2); coef = [ay1, ay2, ay3, ax1, ax2, ay_y]."""
    u = (p[:, 0] - S / 2) / (S / 2)
    v = (p[:, 1] - S / 2) / (S / 2)
    dy = coef[0] * u + coef[1] * (u * u - 1 / 3) + coef[2] * (u ** 3 - 0.6 * u) + coef[5] * u * v
    dx = coef[3] * v + coef[4] * (v * v - 1 / 3)
    return np.stack([dx, dy], 1)


def sample_geometry(rng: np.random.RandomState, zoom_range=(0.7, 1.4), rot_deg: float = 14.0,
                    bow: float = 5.0, persp: float = 6e-4) -> dict:
    """Draw warp parameters. ``zoom``>1 enlarges dots (source px -> out px)."""
    ang = rng.uniform(-rot_deg, rot_deg)
    if rng.rand() < 0.7:                       # arbitrary page orientation: real photos share one light direction,
        ang = rng.uniform(0.0, 360.0)          # so without this the detector overfits to it (v1: F1 29% at 180 deg)
    return dict(zoom=float(np.exp(rng.uniform(np.log(zoom_range[0]), np.log(zoom_range[1])))), ang=float(ang),
                flip=bool(rng.rand() < 0.5), px=float(rng.uniform(-persp, persp)), py=float(rng.uniform(-persp, persp)),
                coef=rng.uniform(-bow, bow, 6) * np.array([1, 0.5, 0.5, 0.3, 0.2, 0.3]))


def build_M(center: np.ndarray, g: dict) -> np.ndarray:
    """3x3 matrix mapping (displaced) output coords to source coords."""
    a = np.deg2rad(g["ang"])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Sc = np.diag([1 / g["zoom"] * (-1 if g["flip"] else 1), 1 / g["zoom"], 1.0])
    P = np.array([[1, 0, 0], [0, 1, 0], [g["px"], g["py"], 1.0]])
    To = np.array([[1, 0, -S / 2], [0, 1, -S / 2], [0, 0, 1.0]])
    Tc = np.array([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1.0]])
    return Tc @ R @ Sc @ P @ To


def warp_image(src: np.ndarray, M: np.ndarray, coef: np.ndarray, border: int = cv2.BORDER_REFLECT) -> np.ndarray:
    """Sample ``src`` (H,W) into an SxS crop through p_src = M (p_out + D(p_out))."""
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    p = np.stack([xs.ravel(), ys.ravel()], 1)
    q = p + _disp(p, coef)
    h = np.c_[q, np.ones(len(q))] @ M.T
    h = h[:, :2] / h[:, 2:3]
    return cv2.remap(src, h[:, 0].reshape(S, S).astype(np.float32), h[:, 1].reshape(S, S).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=border)


def forward_points(pts: np.ndarray, M: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Map source points to output coordinates (inverse of the warp; fixed-point for the displacement)."""
    if len(pts) == 0:
        return pts.reshape(0, 2)
    h = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(M).T
    q = h[:, :2] / h[:, 2:3]
    p = q.copy()
    for _ in range(6):
        p = q - _disp(p, coef)
    return p.astype(np.float32)


def photometric(img: np.ndarray, rng: np.random.RandomState, strength: float = 1.0) -> np.ndarray:
    """Brightness gradient, gamma/contrast, blur, noise, JPEG. uint8 in/out."""
    x = img.astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S - 0.5
    ang = rng.uniform(0, 2 * np.pi)
    ramp = 1 + strength * rng.uniform(0, 0.5) * (np.cos(ang) * xx + np.sin(ang) * yy) * 2
    vign = 1 - strength * rng.uniform(0, 0.4) * ((xx - rng.uniform(-.3, .3)) ** 2 + (yy - rng.uniform(-.3, .3)) ** 2) * 3
    x = x * ramp * vign
    x = np.clip(x, 0, 1) ** rng.uniform(0.75, 1.35)
    x = (x - x.mean()) * rng.uniform(0.7, 1.3) + x.mean()
    if rng.rand() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.3))
    x = x + rng.randn(S, S).astype(np.float32) * rng.uniform(0, 0.025) * strength
    u8 = np.clip(x * 255, 0, 255).astype(np.uint8)
    if rng.rand() < 0.5:
        q = int(rng.randint(35, 95))
        u8 = cv2.imdecode(cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_GRAYSCALE)
    return u8


def make_sample(page: np.ndarray | None, recto: np.ndarray, verso: np.ndarray, rng: np.random.RandomState,
                synth_prob: float = 0.35, aug: bool = True, geom: dict | None = None,
                center: np.ndarray | None = None, force_synth: bool | None = None,
                light_deg: float | None = None, flatten: bool = True) -> dict:
    """Produce one SxS training/eval crop.

    Args:
        page: normalised-scale gray page (dots at TARGET_PITCH), or None for a pure-synthetic sample.
        recto, verso: dot centres in page pixels (same frame as ``page``).
    Returns dict(img uint8 SxS (flattened), recto (N,2), verso (M,2), synth bool).
    """
    allp = recto if len(recto) else (verso if len(verso) else np.array([[S / 2, S / 2]], np.float32))
    h, w = (page.shape if page is not None else (2000, 2000))
    if center is None:
        if rng.rand() < 0.92 and len(allp):
            c = allp[rng.randint(len(allp))] + rng.randn(2) * S * 0.18
        else:
            c = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        center = c
    g = geom if geom is not None else (sample_geometry(rng) if aug else dict(zoom=1.0, ang=0.0, flip=False, px=0.0, py=0.0, coef=np.zeros(6)))
    M = build_M(np.asarray(center, np.float64), g)
    def _ok(p):  # drop non-finite / far-away points (projective divide can blow up for dots far from the crop)
        return p[np.isfinite(p).all(1) & (np.abs(p) < 4 * S).all(1)] if len(p) else p
    rec_o = _ok(forward_points(recto, M, g["coef"]))
    ver_o = _ok(forward_points(verso, M, g["coef"]))
    use_synth = (page is None) or (force_synth if force_synth is not None else (aug and rng.rand() < synth_prob))
    if use_synth:
        pitch_out = TARGET_PITCH * g["zoom"]
        img = render_relief((S, S), rec_o, ver_o, pitch_out,
                            light_deg if light_deg is not None else rng.uniform(0, 360), rng,
                            relief=float(np.exp(rng.uniform(np.log(0.5), np.log(1.8)))),
                            grazing=float(np.exp(rng.uniform(np.log(0.6), np.log(1.6)))),
                            noise=float(rng.uniform(0.5, 2.5)), falloff=1.0)
        # synthetic dots are rendered at the out frame's pitch; resample so that pitch == TARGET_PITCH
    else:
        img = warp_image(page, M, g["coef"])
        if aug:
            img = photometric(img, rng)
    if flatten:
        img = flatten_illumination(img, sigma=5 * TARGET_PITCH * (1.0))
    m = lambda p: p[(p[:, 0] > -3) & (p[:, 0] < S + 3) & (p[:, 1] > -3) & (p[:, 1] < S + 3)] if len(p) else p
    return dict(img=img, recto=m(rec_o), verso=m(ver_o), synth=use_synth, zoom=g["zoom"], M=M)
