"""Independent validation, leakage, baseline, error, and robustness audit for BrailleCellCNN."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dsbi import CellCropConfig, DSBICellDataset, build_dsbi_splits
from src.models import BrailleCNNConfig, BrailleCellCNN
from src.training.metrics import compute_braille_metrics


def _normalize_json_types(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _normalize_json_types(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_json_types(v) for v in obj]
    return obj


def _extract_raw_uint8_patches(dataset: DSBICellDataset) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    patches: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for sample in dataset.samples:
        patch = dataset._extract_patch(sample)
        patches.append(patch)
        targets.append(np.asarray(sample.dots, dtype=np.int64))
        meta.append(
            {
                "page_id": sample.page_id,
                "book_name": sample.book_name,
                "side": sample.side,
                "row": sample.row,
                "col": sample.col,
            }
        )
    return np.stack(patches, axis=0), np.stack(targets, axis=0), meta


def _patches_to_tensor(patches_u8: np.ndarray) -> torch.Tensor:
    arr = patches_u8.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(np.ascontiguousarray(arr[:, None, :, :]))


def _predict_cnn(
    model: BrailleCellCNN,
    patches_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    tensor = _patches_to_tensor(patches_u8)
    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            xb = tensor[start : start + batch_size].to(device)
            logits_list.append(model(xb).cpu())
    return torch.cat(logits_list, dim=0).numpy()


def _extract_simple_dot_features(patches_u8: np.ndarray) -> np.ndarray:
    """Extract interpretable local intensity + vertical gradient features at the 6 dot zones."""
    # Padded crop is (64, 48) with pad_x_frac=0.45, pad_y_frac=0.25 ->
    # cell box sits roughly at x in [11, 37], y in [11, 53].
    # Sample 6 zones around (left=11, right=37) x (top=11, mid=32, bot=53), radius 5 px.
    x_centers = (11, 36)
    y_centers = (11, 32, 53)
    feats = np.zeros((len(patches_u8), 24), dtype=np.float32)

    for idx, p in enumerate(patches_u8):
        pf = p.astype(np.float32) / 255.0
        pf = pf - float(pf.mean())
        gy = cv2.Sobel(pf, cv2.CV_32F, 0, 1, ksize=3)
        gx = cv2.Sobel(pf, cv2.CV_32F, 1, 0, ksize=3)
        col_vals: list[float] = []
        # Dot order: left col (1,2,3) then right col (4,5,6)
        for xc in x_centers:
            for yc in y_centers:
                y0, y1 = max(0, yc - 5), min(64, yc + 6)
                x0, x1 = max(0, xc - 5), min(48, xc + 6)
                zone = pf[y0:y1, x0:x1]
                z_gy = gy[y0:y1, x0:x1]
                z_gx = gx[y0:y1, x0:x1]
                # Top-half minus bottom-half brightness (captures highlight-top/shadow-bot)
                mid_y = zone.shape[0] // 2
                polarity = float(zone[:mid_y].mean() - zone[mid_y:].mean())
                col_vals.extend(
                    [
                        float(zone.mean()),
                        float(zone.std()),
                        polarity,
                        float(np.abs(z_gy).mean() + np.abs(z_gx).mean()),
                    ]
                )
        feats[idx] = np.asarray(col_vals, dtype=np.float32)
    return feats


def _render_error_montage(
    val_patches_u8: np.ndarray,
    val_targets: np.ndarray,
    val_probs: np.ndarray,
    val_meta: list[dict[str, Any]],
    error_indices: list[int],
    out_path: Path,
) -> None:
    if not error_indices:
        return
    tiles: list[np.ndarray] = []
    # Match CellCropConfig(pad_x_frac=0.45, pad_y_frac=0.25, output_size=(64, 48))
    # Box left/right ~ 0.45 / (1 + 2*0.45) * 48 = 11.37, 36.63
    # Box top/mid/bot ~ 0.25 / (1 + 2*0.25) * 64 = 10.67, 32.0, 53.33
    dot_xy = [
        (11, 11),
        (11, 32),
        (11, 53),
        (37, 11),
        (37, 32),
        (37, 53),
    ]
    scale = 4
    cw, ch = 48 * scale, 64 * scale  # 192 x 256 per panel

    for idx in error_indices:
        raw_gray = val_patches_u8[idx]
        left = cv2.cvtColor(
            cv2.resize(raw_gray, (cw, ch), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )
        right = left.copy()
        yt = val_targets[idx]
        yp = (val_probs[idx] >= 0.5).astype(np.int64)

        for d in range(6):
            cx, cy = dot_xy[d][0] * scale, dot_xy[d][1] * scale
            if yt[d] == 1 and yp[d] == 1:
                cv2.circle(right, (cx, cy), 10, (0, 220, 0), 2)
            elif yt[d] == 0 and yp[d] == 1:
                # False positive: red X
                cv2.line(right, (cx - 9, cy - 9), (cx + 9, cy + 9), (0, 0, 255), 3)
                cv2.line(right, (cx - 9, cy + 9), (cx + 9, cy - 9), (0, 0, 255), 3)
            elif yt[d] == 1 and yp[d] == 0:
                # False negative: yellow square
                cv2.rectangle(right, (cx - 10, cy - 10), (cx + 10, cy + 10), (0, 220, 255), 3)

        pair = np.hstack([left, right])
        banner = np.full((56, pair.shape[1], 3), 25, dtype=np.uint8)
        m = val_meta[idx]
        short_page = Path(m["page_id"]).name
        line1 = f"#{idx} {short_page} R{m['row']}C{m['col']}"
        line2 = f"GT:{''.join(map(str, yt.tolist()))} PR:{''.join(map(str, yp.tolist()))}"
        err_dots = [
            f"d{d+1}:{val_probs[idx][d]:.2f}"
            for d in range(6)
            if yt[d] != yp[d]
        ]
        line3 = "Err " + " ".join(err_dots)
        cv2.putText(banner, line1, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(banner, line2, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(banner, line3, (8, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 180, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([banner, pair]))

    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    blank = np.zeros_like(tiles[0])
    while len(tiles) < rows * cols:
        tiles.append(blank)
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    out_dir = Path("outputs/audit_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path("checkpoints/baseline_cnn/best_model.pt")
    hist_path = Path("logs/baseline_cnn/history.json")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    hist = json.loads(hist_path.read_text(encoding="utf-8"))

    # 1. Reproducibility & consistency check
    config_match = (
        _normalize_json_types(ckpt["model_config"]) == _normalize_json_types(hist["model_config"])
        and _normalize_json_types(ckpt["train_config"]) == _normalize_json_types(hist["train_config"])
        and ckpt["epoch"] == hist["best_epoch"]
    )

    rep = build_dsbi_splits("data/raw/dsbi/DSBI-master", mode="book_disjoint", val_fraction=0.2, seed=42)
    crop_cfg = CellCropConfig(sides=("recto",))
    train_ds = DSBICellDataset(rep.train_pages, config=crop_cfg)
    val_ds = DSBICellDataset(rep.val_pages, config=crop_cfg)

    train_u8, train_y, _ = _extract_raw_uint8_patches(train_ds)
    val_u8, val_y, val_meta = _extract_raw_uint8_patches(val_ds)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BrailleCellCNN(BrailleCNNConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_logits = _predict_cnn(model, val_u8, device)
    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    repro_metrics = compute_braille_metrics(
        val_logits, val_y, from_logits=True, metadata=val_meta, max_error_examples=20
    )

    logged = hist["final_val_metrics"]
    repro_exact_match = all(
        repro_metrics[k] == logged[k]
        for k in ("num_cells", "dot_precision", "dot_recall", "dot_f1", "dot_accuracy", "exact_cell_accuracy", "confusion_matrix")
    )

    # 2. Leakage checks
    train_hashes = {hashlib.sha256(p.tobytes()).hexdigest() for p in train_u8}
    val_hashes = [hashlib.sha256(p.tobytes()).hexdigest() for p in val_u8]
    cross_hash_dups = sum(1 for h in val_hashes if h in train_hashes)
    within_train_unique = len(train_hashes)
    within_val_unique = len(set(val_hashes))

    t_train = _patches_to_tensor(train_u8).flatten(1).to(device)
    t_val = _patches_to_tensor(val_u8).flatten(1).to(device)
    min_nn_l2 = torch.cdist(t_val, t_train, p=2).min(dim=1).values.cpu().numpy()

    leakage_report = {
        "page_overlap_train_val": rep.page_overlap_train_val,
        "page_overlap_train_test": rep.page_overlap_train_test,
        "page_overlap_val_test": rep.page_overlap_val_test,
        "book_overlap_train_val": list(rep.book_overlap_train_val),
        "exact_uint8_crop_sha256_overlap": cross_hash_dups,
        "train_unique_crop_hashes": within_train_unique,
        "train_total_crops": len(train_u8),
        "val_unique_crop_hashes": within_val_unique,
        "val_total_crops": len(val_u8),
        "nn_l2_val_to_train_min": round(float(min_nn_l2.min()), 4),
        "nn_l2_val_to_train_p5": round(float(np.percentile(min_nn_l2, 5)), 4),
        "nn_l2_val_to_train_median": round(float(np.median(min_nn_l2)), 4),
        "normalization_uses_val_stats": False,
        "pos_weight_uses_val_stats": False,
    }

    # 3. Independent baselines (fit ONLY on train)
    train_rates = train_y.mean(axis=0)  # shape (6,)
    majority_pred = (train_rates >= 0.5).astype(np.float32)
    maj_probs = np.broadcast_to(majority_pred, val_y.shape).copy()
    maj_metrics = compute_braille_metrics(maj_probs, val_y, from_logits=False)

    const_probs = np.broadcast_to(train_rates.astype(np.float32), val_y.shape).copy()
    const_bce = float(
        -np.mean(
            val_y * np.log(np.clip(const_probs, 1e-7, 1.0 - 1e-7))
            + (1 - val_y) * np.log(np.clip(1.0 - const_probs, 1e-7, 1.0 - 1e-7))
        )
    )
    const_thresh_metrics = compute_braille_metrics(const_probs, val_y, from_logits=False)

    # Simple 24-dim local dot-zone LogisticRegression baseline (fit on train only)
    x_tr_feat = _extract_simple_dot_features(train_u8)
    x_va_feat = _extract_simple_dot_features(val_u8)
    lr_probs_feat = np.zeros_like(val_probs)
    for d in range(6):
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(x_tr_feat, train_y[:, d])
        lr_probs_feat[:, d] = clf.predict_proba(x_va_feat)[:, 1]
    lr_feat_metrics = compute_braille_metrics(lr_probs_feat, val_y, from_logits=False)

    # Flattened 16x12 downsampled grayscale LogisticRegression baseline (fit on train only)
    x_tr_pix = np.stack([cv2.resize(p, (12, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0 for p in train_u8])
    x_va_pix = np.stack([cv2.resize(p, (12, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0 for p in val_u8])
    lr_probs_pix = np.zeros_like(val_probs)
    for d in range(6):
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(x_tr_pix, train_y[:, d])
        lr_probs_pix[:, d] = clf.predict_proba(x_va_pix)[:, 1]
    lr_pix_metrics = compute_braille_metrics(lr_probs_pix, val_y, from_logits=False)

    baselines = {
        "majority_class": {
            "train_majority_vector": majority_pred.astype(int).tolist(),
            "dot_precision": maj_metrics["dot_precision"],
            "dot_recall": maj_metrics["dot_recall"],
            "dot_f1": maj_metrics["dot_f1"],
            "exact_cell_accuracy": maj_metrics["exact_cell_accuracy"],
        },
        "constant_per_dot_prob": {
            "train_dot_probs": [round(float(x), 4) for x in train_rates],
            "val_bce_loss": round(const_bce, 4),
            "threshold_0_5_dot_f1": const_thresh_metrics["dot_f1"],
            "threshold_0_5_exact_cell_accuracy": const_thresh_metrics["exact_cell_accuracy"],
        },
        "logreg_24_dot_zone_features": {
            "dot_precision": lr_feat_metrics["dot_precision"],
            "dot_recall": lr_feat_metrics["dot_recall"],
            "dot_f1": lr_feat_metrics["dot_f1"],
            "exact_cell_accuracy": lr_feat_metrics["exact_cell_accuracy"],
            "confusion_matrix": lr_feat_metrics["confusion_matrix"],
        },
        "logreg_16x12_pixels": {
            "dot_precision": lr_pix_metrics["dot_precision"],
            "dot_recall": lr_pix_metrics["dot_recall"],
            "dot_f1": lr_pix_metrics["dot_f1"],
            "exact_cell_accuracy": lr_pix_metrics["exact_cell_accuracy"],
            "confusion_matrix": lr_pix_metrics["confusion_matrix"],
        },
    }

    # 4. Per-page error analysis & montage
    per_page: dict[str, dict[str, Any]] = {}
    pages_order = sorted({m["page_id"] for m in val_meta})
    for pid in pages_order:
        idxs = [i for i, m in enumerate(val_meta) if m["page_id"] == pid]
        pm = compute_braille_metrics(val_logits[idxs], val_y[idxs], from_logits=True)
        per_page[pid] = {
            "num_cells": pm["num_cells"],
            "dot_precision": pm["dot_precision"],
            "dot_recall": pm["dot_recall"],
            "dot_f1": pm["dot_f1"],
            "exact_cell_accuracy": pm["exact_cell_accuracy"],
            "confusion_matrix": pm["confusion_matrix"],
        }

    y_pred_bin = (val_probs >= 0.5).astype(np.int64)
    err_indices = np.where(np.any(y_pred_bin != val_y, axis=1))[0].tolist()
    err_details = []
    for idx in err_indices:
        err_details.append(
            {
                "index": idx,
                "metadata": val_meta[idx],
                "y_true": val_y[idx].tolist(),
                "y_pred": y_pred_bin[idx].tolist(),
                "probs": [round(float(x), 4) for x in val_probs[idx]],
            }
        )
    montage_path = out_dir / "error_cells_montage.png"
    _render_error_montage(val_u8, val_y, val_probs, val_meta, err_indices, montage_path)

    # 5. Controlled robustness checks on val_u8
    rng = np.random.default_rng(42)

    def _brightness(arr: np.ndarray, delta: float) -> np.ndarray:
        return np.clip(arr.astype(np.float32) + delta, 0.0, 255.0).astype(np.uint8)

    def _contrast(arr: np.ndarray, alpha: float) -> np.ndarray:
        out = np.empty_like(arr)
        for i, p in enumerate(arr):
            mu = float(p.mean())
            out[i] = np.clip(mu + alpha * (p.astype(np.float32) - mu), 0.0, 255.0).astype(np.uint8)
        return out

    def _noise(arr: np.ndarray, sigma: float) -> np.ndarray:
        n = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        return np.clip(arr.astype(np.float32) + n, 0.0, 255.0).astype(np.uint8)

    def _rotate(arr: np.ndarray, angle_deg: float) -> np.ndarray:
        out = np.empty_like(arr)
        mat = cv2.getRotationMatrix2D((24.0, 32.0), angle_deg, 1.0)
        for i, p in enumerate(arr):
            out[i] = cv2.warpAffine(p, mat, (48, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out

    def _shift(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
        out = np.empty_like(arr)
        mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
        for i, p in enumerate(arr):
            out[i] = cv2.warpAffine(p, mat, (48, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out

    perturbations = [
        ("clean", val_u8),
        ("brightness_-30", _brightness(val_u8, -30.0)),
        ("brightness_-15", _brightness(val_u8, -15.0)),
        ("brightness_+15", _brightness(val_u8, +15.0)),
        ("brightness_+30", _brightness(val_u8, +30.0)),
        ("contrast_0.6", _contrast(val_u8, 0.6)),
        ("contrast_0.8", _contrast(val_u8, 0.8)),
        ("contrast_1.2", _contrast(val_u8, 1.2)),
        ("contrast_1.4", _contrast(val_u8, 1.4)),
        ("gaussian_noise_sigma_5", _noise(val_u8, 5.0)),
        ("gaussian_noise_sigma_10", _noise(val_u8, 10.0)),
        ("gaussian_noise_sigma_20", _noise(val_u8, 20.0)),
        ("rotate_-3.0deg", _rotate(val_u8, -3.0)),
        ("rotate_-1.5deg", _rotate(val_u8, -1.5)),
        ("rotate_+1.5deg", _rotate(val_u8, +1.5)),
        ("rotate_+3.0deg", _rotate(val_u8, +3.0)),
        ("shift_x_-2px", _shift(val_u8, -2, 0)),
        ("shift_x_+2px", _shift(val_u8, +2, 0)),
        ("shift_y_-2px", _shift(val_u8, 0, -2)),
        ("shift_y_+2px", _shift(val_u8, 0, +2)),
    ]

    robustness: dict[str, dict[str, Any]] = {}
    for label, p_u8 in perturbations:
        logits_p = _predict_cnn(model, p_u8, device)
        pm = compute_braille_metrics(logits_p, val_y, from_logits=True)
        robustness[label] = {
            "dot_precision": round(pm["dot_precision"], 4),
            "dot_recall": round(pm["dot_recall"], 4),
            "dot_f1": round(pm["dot_f1"], 4),
            "exact_cell_accuracy": round(pm["exact_cell_accuracy"], 4),
            "confusion_matrix": pm["confusion_matrix"],
        }

    report = {
        "reproducibility": {
            "checkpoint_epoch": ckpt["epoch"],
            "history_best_epoch": hist["best_epoch"],
            "config_match": config_match,
            "exact_metric_match": repro_exact_match,
            "reproduced_metrics": {
                k: repro_metrics[k]
                for k in ("num_cells", "dot_precision", "dot_recall", "dot_f1", "dot_accuracy", "exact_cell_accuracy", "confusion_matrix", "per_dot")
            },
        },
        "leakage": leakage_report,
        "baselines": baselines,
        "per_page_val": per_page,
        "error_cells_count": len(err_details),
        "error_cells": err_details,
        "error_montage_path": str(montage_path),
        "robustness": robustness,
    }

    summary_path = out_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
