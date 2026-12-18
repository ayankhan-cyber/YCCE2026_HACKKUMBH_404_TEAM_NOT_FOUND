"""Phase 2 test: light-frame features stay stable when the same relief is re-lit from rotated directions."""
import numpy as np
import pytest
import torch

from src import dataset as D
from src.preprocess import TARGET_PITCH, flatten_illumination
from src.shadow import CHANNELS, FeatureConfig, compute_features
from src.synth import render_relief

pytestmark = pytest.mark.skipif(not D.ANNOT_PATH.exists(), reason="run python -m src.dataset --audit first")


def _layout(seed=0, size=360):
    recs = [r for r in D.load_records("dev") if r.source == "angelina" and len(r.cells) > 150]
    r = recs[seed]
    rect, ver = D.record_dots(r)
    s = TARGET_PITCH / D.record_pitch(r)
    rect, ver = rect * s, ver * s
    # densest window
    best = max(((np.sum((abs(rect[:, 0] - x) < size / 2) & (abs(rect[:, 1] - y) < size / 2)), x, y)
                for x, y in rect[::25]))
    _, x, y = best
    keep = lambda p: p[(abs(p[:, 0] - x) < size / 2) & (abs(p[:, 1] - y) < size / 2)] - [x - size / 2, y - size / 2]
    return keep(rect), keep(ver) if len(ver) else ver, (size, size)


def _feat(rect, ver, shape, phi, seed):
    img = render_relief(shape, rect, ver, TARGET_PITCH, phi, np.random.RandomState(seed), falloff=0.3)
    flat = flatten_illumination(img, 5 * TARGET_PITCH)
    f, th = compute_features(torch.from_numpy(flat)[None, None])
    return f[0].numpy(), float(th[0])


def _angdiff(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def test_light_direction_is_recovered_and_features_invariant():
    rect, ver, shape = _layout()
    base_phi = 30.0
    f0, th0 = _feat(rect, ver, shape, base_phi, 1)
    centers = np.clip(np.round(rect).astype(int), 0, shape[0] - 1)
    errs, corr, cdip = [], {"gray": [], "relief": [], "dog_fine": []}, []
    ci = CHANNELS.index("dipole")
    for dphi in (90, 180, 270, 45):
        f1, th1 = _feat(rect, ver, shape, base_phi + dphi, 2)
        errs.append(_angdiff(th1 - th0, np.deg2rad(dphi)))
        for c in corr:
            i = CHANNELS.index(c)
            corr[c].append(np.corrcoef(f0[i].ravel(), f1[i].ravel())[0, 1])
        # the dipole peak value *at dot centres* is light-direction independent (its lobes rotate)
        cdip.append(np.corrcoef(f0[ci][centers[:, 1], centers[:, 0]], f1[ci][centers[:, 1], centers[:, 0]])[0, 1])
    print("light-angle error (deg):", np.rad2deg(errs).round(1))
    print({k: np.round(v, 2).tolist() for k, v in corr.items()}, "dipole@centres", np.round(cdip, 2).tolist())
    assert np.rad2deg(np.mean(errs)) < 15, "light azimuth not recovered"
    assert np.mean(corr["relief"]) > 0.6, "relief channel not stable under re-lighting"
    assert np.mean(corr["relief"]) > np.mean(corr["gray"]) + 0.4, "invariant channel must beat raw gray"
