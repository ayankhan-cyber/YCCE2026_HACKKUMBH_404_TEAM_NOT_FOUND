"""Physically-motivated relief renderer used for (a) the light-rotation invariance test, (b) the
lighting-robustness evaluation and (c) *additional* training pages (always mixed with real photos).

A height map is built from dot centres (raised Gaussian bumps for recto dots, dents for verso dots),
shaded with a directional light (small-slope Lambertian model), then paper texture, illumination
falloff, blur and sensor noise are added. Dot positions come from real annotations, so layouts and
verso/recto geometry are real; only the shading is simulated.
"""
from __future__ import annotations

import cv2
import numpy as np


def _noise(shape: tuple[int, int], sigma: float, rng: np.random.RandomState) -> np.ndarray:
    n = cv2.GaussianBlur(rng.randn(*shape).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6)


def render_relief(shape: tuple[int, int], recto: np.ndarray, verso: np.ndarray, pitch: float,
                  light_deg: float, rng: np.random.RandomState, relief: float = 1.0,
                  grazing: float = 1.0, noise: float = 1.0, falloff: float = 1.0,
                  verso_gain: float = 0.8) -> np.ndarray:
    """Render a uint8 grayscale page.

    Args:
        shape: (H, W) of the output (dots are given in the same pixel frame).
        recto, verso: (N,2) dot centres (x,y). Recto = raised, verso = recessed.
        pitch: dot pitch in px (sets bump size: sigma ~ 0.3 * pitch).
        light_deg: in-plane azimuth the light comes *from* (0 = from the right, 90 = from below, image y down).
        relief: overall contrast gain; ``grazing``: shading gain (smaller elevation -> larger).
    """
    h, w = shape
    imp = np.zeros((h, w), np.float32)
    for pts, sgn in ((recto, 1.0), (verso, -verso_gain)):
        if len(pts):
            xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            np.add.at(imp, (yi, xi), sgn)
    sig = max(0.9, 0.28 * pitch)
    height = cv2.GaussianBlur(imp, (0, 0), sig) * (2 * np.pi * sig * sig) * 0.6 * pitch  # bump height ~ 0.6*pitch
    hy, hx = np.gradient(height)
    a = np.deg2rad(light_deg)
    lx, ly = np.cos(a), np.sin(a)
    # small-slope Lambertian: shading ~ n.L ~ 1 - (hx*lx + hy*ly)*gain  (slopes facing the light are brighter)
    shade = -(hx * lx + hy * ly) * 0.55 * grazing * relief
    page = np.full((h, w), 1.0, np.float32) + shade
    # paper: fibres + mottling
    page *= 1 + 0.012 * noise * _noise((h, w), 0.8, rng) + 0.02 * noise * _noise((h, w), 6, rng)
    # illumination: linear gradient + radial falloff
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g_dir = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(g_dir) * (xx / w - 0.5) + np.sin(g_dir) * (yy / h - 0.5)) * rng.uniform(0.0, 0.5) * falloff
    rad = ((xx / w - rng.uniform(0.3, 0.7)) ** 2 + (yy / h - rng.uniform(0.3, 0.7)) ** 2) * rng.uniform(0, 0.5) * falloff
    page *= (1 + grad - rad)
    img = page * rng.uniform(150, 215)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.0))
    img += rng.randn(h, w).astype(np.float32) * 1.2 * noise
    return np.clip(img, 0, 255).astype(np.uint8)
