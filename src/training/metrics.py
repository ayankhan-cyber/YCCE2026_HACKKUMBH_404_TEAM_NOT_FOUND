"""Evaluation metrics for 6-dot multi-label Braille cell recognition."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _safe_div(num: int | float, den: int | float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def compute_braille_metrics(
    logits_or_probs: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = True,
    metadata: list[dict[str, Any]] | None = None,
    max_error_examples: int = 10,
) -> dict[str, Any]:
    """Compute dot-level, per-dot, and exact 6-dot cell metrics plus error examples."""
    if isinstance(logits_or_probs, torch.Tensor):
        t_pred = logits_or_probs.detach().cpu()
        probs = torch.sigmoid(t_pred).numpy() if from_logits else t_pred.numpy()
    else:
        arr = np.asarray(logits_or_probs, dtype=np.float32)
        probs = 1.0 / (1.0 + np.exp(-arr)) if from_logits else arr

    if isinstance(targets, torch.Tensor):
        y_true = targets.detach().cpu().numpy().astype(np.int64)
    else:
        y_true = np.asarray(targets, dtype=np.int64)

    if probs.shape != y_true.shape or probs.ndim != 2 or probs.shape[1] != 6:
        raise ValueError(f"Expected shape (N, 6) for probs and targets, got {probs.shape} and {y_true.shape}.")

    y_pred = (probs >= threshold).astype(np.int64)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    dot_precision = _safe_div(tp, tp + fp)
    dot_recall = _safe_div(tp, tp + fn)
    dot_f1 = _safe_div(2.0 * dot_precision * dot_recall, dot_precision + dot_recall)
    dot_accuracy = _safe_div(tp + tn, tp + tn + fp + fn)

    exact_matches = np.all(y_pred == y_true, axis=1)
    exact_cell_accuracy = float(exact_matches.mean()) if len(exact_matches) > 0 else 0.0

    per_dot: list[dict[str, Any]] = []
    for d in range(6):
        d_tp = int(((y_pred[:, d] == 1) & (y_true[:, d] == 1)).sum())
        d_fp = int(((y_pred[:, d] == 1) & (y_true[:, d] == 0)).sum())
        d_fn = int(((y_pred[:, d] == 0) & (y_true[:, d] == 1)).sum())
        d_tn = int(((y_pred[:, d] == 0) & (y_true[:, d] == 0)).sum())
        p = _safe_div(d_tp, d_tp + d_fp)
        r = _safe_div(d_tp, d_tp + d_fn)
        f1 = _safe_div(2.0 * p * r, p + r)
        per_dot.append(
            {
                "dot": d + 1,
                "precision": p,
                "recall": r,
                "f1": f1,
                "tp": d_tp,
                "fp": d_fp,
                "fn": d_fn,
                "tn": d_tn,
            }
        )

    fp_examples: list[dict[str, Any]] = []
    fn_examples: list[dict[str, Any]] = []
    for idx in range(len(y_true)):
        has_fp = bool(np.any((y_pred[idx] == 1) & (y_true[idx] == 0)))
        has_fn = bool(np.any((y_pred[idx] == 0) & (y_true[idx] == 1)))
        if not has_fp and not has_fn:
            continue
        entry = {
            "index": idx,
            "y_true": y_true[idx].tolist(),
            "y_pred": y_pred[idx].tolist(),
            "probs": [round(float(x), 4) for x in probs[idx]],
        }
        if metadata is not None and idx < len(metadata):
            entry["metadata"] = metadata[idx]
        if has_fp and len(fp_examples) < max_error_examples:
            fp_examples.append(entry)
        if has_fn and len(fn_examples) < max_error_examples:
            fn_examples.append(entry)
        if len(fp_examples) >= max_error_examples and len(fn_examples) >= max_error_examples:
            break

    return {
        "num_cells": int(len(y_true)),
        "dot_precision": dot_precision,
        "dot_recall": dot_recall,
        "dot_f1": dot_f1,
        "dot_accuracy": dot_accuracy,
        "exact_cell_accuracy": exact_cell_accuracy,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_dot": per_dot,
        "false_positive_examples": fp_examples,
        "false_negative_examples": fn_examples,
    }
