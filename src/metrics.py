"""Matching + metrics shared by training (dev monitoring) and evaluate.py."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def match_points(pred: np.ndarray, gt: np.ndarray, tol: float) -> tuple[int, int, int]:
    """Greedy one-to-one matching by descending score. pred (N,>=2[,score]) gt (M,2). Returns (tp, fp, fn)."""
    if len(pred) == 0:
        return 0, 0, len(gt)
    if len(gt) == 0:
        return 0, len(pred), 0
    order = np.argsort(-pred[:, 2]) if pred.shape[1] > 2 else np.arange(len(pred))
    tree = cKDTree(gt[:, :2])
    used = np.zeros(len(gt), bool)
    tp = 0
    for i in order:
        d, j = tree.query(pred[i, :2], k=min(4, len(gt)), distance_upper_bound=tol)
        for dd, jj in zip(np.atleast_1d(d), np.atleast_1d(j)):
            if np.isfinite(dd) and jj < len(gt) and not used[jj]:
                used[jj] = True
                tp += 1
                break
    return tp, len(pred) - tp, len(gt) - tp


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall, F1."""
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / max(p + r, 1e-9))


def verso_false_positives(pred_recto: np.ndarray, gt_verso: np.ndarray, gt_recto: np.ndarray, tol: float) -> tuple[int, int]:
    """Predicted recto dots that sit on a verso dent (and not on a real recto dot). Returns (n_fp, n_verso_gt)."""
    if len(pred_recto) == 0 or len(gt_verso) == 0:
        return 0, len(gt_verso)
    tv = cKDTree(gt_verso[:, :2])
    near_v = tv.query(pred_recto[:, :2], distance_upper_bound=tol)[0] < np.inf
    if len(gt_recto):
        near_r = cKDTree(gt_recto[:, :2]).query(pred_recto[:, :2], distance_upper_bound=tol)[0] < np.inf
    else:
        near_r = np.zeros(len(pred_recto), bool)
    return int((near_v & ~near_r).sum()), len(gt_verso)
