"""Phase 4 -- reject recessed back-side (verso) dents.

Two independent cues, both usable at inference without labels:
  * the detector's explicit *verso head* (a dent heat-map trained as its own class on DSBI verso labels),
  * dipole *polarity*: the light-frame relief map is positive on raised dots and negative on dents.
A candidate recto dot is dropped when the verso head fires at least as strongly as the recto head
there, or when the local relief sign is clearly negative.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

RELIEF_CH = 6  # index of the relief channel in src.shadow.CHANNELS


def _sample(m: np.ndarray, pts: np.ndarray, stride: float, rad: int = 1) -> np.ndarray:
    mm = maximum_filter(m, size=2 * rad + 1)
    xi = np.clip((pts[:, 0] / stride).astype(int), 0, m.shape[1] - 1)
    yi = np.clip((pts[:, 1] / stride).astype(int), 0, m.shape[0] - 1)
    return mm[yi, xi]


def reject_verso(dots: np.ndarray, heat_v: np.ndarray | None, relief: np.ndarray | None, stride: int = 2,
                 ratio: float = 1.0, polarity_thr: float = -1.0, use_head: bool = True,
                 use_polarity: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Split ``dots`` (N,3: x,y,score) into (kept, rejected)."""
    if len(dots) == 0:
        return dots, dots
    bad = np.zeros(len(dots), bool)
    if use_head and heat_v is not None:
        bad |= _sample(heat_v, dots, stride) > ratio * dots[:, 2]
    if use_polarity and relief is not None:
        # mean relief in a small disc around the dot (relief map is at full resolution)
        r = np.array([relief[max(int(y) - 2, 0):int(y) + 3, max(int(x) - 2, 0):int(x) + 3].mean() for x, y, _ in dots])
        # page-relative polarity: most candidates are genuine raised dots, so the median defines "raised"
        # (this makes the cue immune to a global sign flip of the light-direction estimate)
        med = float(np.median(r))
        if abs(med) > 1e-3:
            bad |= (r * np.sign(med) / abs(med)) < polarity_thr
    return dots[~bad], dots[bad]
