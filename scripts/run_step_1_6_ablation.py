"""Step 1.6 ablation runner: A (baseline), B (illumination norm), C (micro-shadow), D (combined)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dsbi import CellCropConfig, DSBICellDataset, build_dsbi_splits
from src.experiments import ExpBrailleCellDataset, ExpFeatureConfig, transform_patch_uint8
from src.models import BrailleCNNConfig, BrailleCellCNN
from src.training import TrainConfig, train_baseline_cnn
from src.training.metrics import compute_braille_metrics


BASELINE_CKPT = Path("checkpoints/baseline_cnn/best_model.pt")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _build_perturbations(val_u8: np.ndarray, seed: int = 42) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)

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

    return [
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
        ("gaussian_noise_sigma_15", _noise(val_u8, 15.0)),
        ("gaussian_noise_sigma_20", _noise(val_u8, 20.0)),
        ("rotate_-3deg", _rotate(val_u8, -3.0)),
        ("rotate_-2deg", _rotate(val_u8, -2.0)),
        ("rotate_-1deg", _rotate(val_u8, -1.0)),
        ("rotate_+1deg", _rotate(val_u8, +1.0)),
        ("rotate_+2deg", _rotate(val_u8, +2.0)),
        ("rotate_+3deg", _rotate(val_u8, +3.0)),
        ("shift_x_-2px", _shift(val_u8, -2, 0)),
        ("shift_x_-1px", _shift(val_u8, -1, 0)),
        ("shift_x_+1px", _shift(val_u8, +1, 0)),
        ("shift_x_+2px", _shift(val_u8, +2, 0)),
        ("shift_y_-2px", _shift(val_u8, 0, -2)),
        ("shift_y_+2px", _shift(val_u8, 0, +2)),
    ]


def _predict_variant(
    model: BrailleCellCNN,
    patches_u8: np.ndarray,
    feat_cfg: ExpFeatureConfig,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    feats = np.stack([transform_patch_uint8(p, feat_cfg) for p in patches_u8], axis=0)
    tensor = torch.from_numpy(np.ascontiguousarray(feats))
    logits_list: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            xb = tensor[start : start + batch_size].to(device)
            logits_list.append(model(xb).cpu())
    return torch.cat(logits_list, dim=0).numpy()


def _evaluate_model_full(
    model: BrailleCellCNN,
    feat_cfg: ExpFeatureConfig,
    perturbations: list[tuple[str, np.ndarray]],
    val_y: np.ndarray,
    val_meta: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    results: dict[str, Any] = {"perturbations": {}, "per_page_clean": {}}
    clean_logits: np.ndarray | None = None

    for name, p_u8 in perturbations:
        logits = _predict_variant(model, p_u8, feat_cfg, device)
        if name == "clean":
            clean_logits = logits
        m = compute_braille_metrics(logits, val_y, from_logits=True)
        results["perturbations"][name] = {
            "dot_precision": round(m["dot_precision"], 6),
            "dot_recall": round(m["dot_recall"], 6),
            "dot_f1": round(m["dot_f1"], 6),
            "exact_cell_accuracy": round(m["exact_cell_accuracy"], 6),
            "confusion_matrix": m["confusion_matrix"],
        }

    assert clean_logits is not None
    for pid in sorted({m["page_id"] for m in val_meta}):
        idxs = [i for i, m in enumerate(val_meta) if m["page_id"] == pid]
        pm = compute_braille_metrics(clean_logits[idxs], val_y[idxs], from_logits=True)
        results["per_page_clean"][pid] = {
            "num_cells": pm["num_cells"],
            "dot_precision": round(pm["dot_precision"], 6),
            "dot_recall": round(pm["dot_recall"], 6),
            "dot_f1": round(pm["dot_f1"], 6),
            "exact_cell_accuracy": round(pm["exact_cell_accuracy"], 6),
            "confusion_matrix": pm["confusion_matrix"],
        }
    return results


def main() -> None:
    baseline_hash_before = _sha256_file(BASELINE_CKPT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep = build_dsbi_splits("data/raw/dsbi/DSBI-master", mode="book_disjoint", val_fraction=0.2, seed=42)
    assert rep.page_overlap_train_val == 0
    assert rep.page_overlap_train_test == 0
    assert rep.page_overlap_val_test == 0
    assert rep.book_overlap_train_val == ()

    crop_cfg = CellCropConfig(sides=("recto",))
    base_val_ds = DSBICellDataset(rep.val_pages, config=crop_cfg)
    val_u8 = np.stack([base_val_ds._extract_patch(s) for s in base_val_ds.samples], axis=0)
    val_y = np.stack([np.asarray(s.dots, dtype=np.int64) for s in base_val_ds.samples], axis=0)
    val_meta = [
        {
            "page_id": s.page_id,
            "book_name": s.book_name,
            "side": s.side,
            "row": s.row,
            "col": s.col,
        }
        for s in base_val_ds.samples
    ]
    perturbations = _build_perturbations(val_u8, seed=42)

    all_results: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "baseline_checkpoint_sha256_before": baseline_hash_before,
        "variants": {},
    }

    # Variant A: Existing untouched baseline CNN
    ckpt_a = torch.load(BASELINE_CKPT, map_location="cpu", weights_only=True)
    model_a = BrailleCellCNN(BrailleCNNConfig(**ckpt_a["model_config"])).to(device)
    model_a.load_state_dict(ckpt_a["model_state_dict"])
    feat_a = ExpFeatureConfig(mode="raw_grayscale")
    eval_a = _evaluate_model_full(model_a, feat_a, perturbations, val_y, val_meta, device)
    all_results["variants"]["A_raw_grayscale_baseline"] = {
        "checkpoint": str(BASELINE_CKPT),
        "checkpoint_sha256": baseline_hash_before,
        "best_epoch": ckpt_a["epoch"],
        "in_channels": 1,
        "evaluation": eval_a,
    }
    print("Evaluated Variant A (untouched baseline). Clean CellAcc:", eval_a["perturbations"]["clean"]["exact_cell_accuracy"])

    # Variants B, C, D (pure representation ablation) + D_aug (combined + mild sensor-noise/contrast train aug)
    exp_specs = [
        ("B_illumination_norm", ExpFeatureConfig(mode="illumination_norm"), 0.0, 0.0, None),
        ("C_micro_shadow", ExpFeatureConfig(mode="micro_shadow"), 0.0, 0.0, None),
        ("D_combined", ExpFeatureConfig(mode="combined"), 0.0, 0.0, None),
        ("D_combined_noise_aug", ExpFeatureConfig(mode="combined"), 12.0, 20.0, (0.7, 1.3)),
    ]

    for key, f_cfg, n_aug, b_aug, c_aug in exp_specs:
        train_ds = ExpBrailleCellDataset(
            rep.train_pages,
            crop_config=crop_cfg,
            feature_config=f_cfg,
            noise_aug_std=n_aug,
            brightness_aug_range=b_aug,
            contrast_aug_range=c_aug,
            seed=42,
        )
        val_ds = ExpBrailleCellDataset(
            rep.val_pages,
            crop_config=crop_cfg,
            feature_config=f_cfg,
        )
        ckpt_dir = Path("checkpoints/exp_step_1_6") / key
        hist_path = Path("logs/exp_step_1_6") / key / "history.json"
        train_summary = train_baseline_cnn(
            train_ds,
            val_ds,
            model_config=BrailleCNNConfig(in_channels=f_cfg.num_channels),
            train_config=TrainConfig(
                epochs=30,
                batch_size=128,
                learning_rate=1e-3,
                weight_decay=1e-4,
                optimizer="adamw",
                use_pos_weight=True,
                early_stopping_patience=8,
                seed=42,
                checkpoint_dir=str(ckpt_dir),
                history_path=str(hist_path),
            ),
        )
        best_ckpt_path = Path(train_summary["best_checkpoint"])
        ckpt_exp = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
        model_exp = BrailleCellCNN(BrailleCNNConfig(**ckpt_exp["model_config"])).to(device)
        model_exp.load_state_dict(ckpt_exp["model_state_dict"])
        eval_exp = _evaluate_model_full(model_exp, f_cfg, perturbations, val_y, val_meta, device)

        all_results["variants"][key] = {
            "checkpoint": str(best_ckpt_path),
            "checkpoint_sha256": _sha256_file(best_ckpt_path),
            "best_epoch": train_summary["best_epoch"],
            "epochs_completed": train_summary["epochs_completed"],
            "elapsed_seconds": train_summary["elapsed_seconds"],
            "peak_gpu_memory_mib": train_summary["peak_gpu_memory_mib"],
            "in_channels": f_cfg.num_channels,
            "channel_names": list(f_cfg.channel_names),
            "train_aug": {"noise_std": n_aug, "brightness": b_aug, "contrast": c_aug},
            "evaluation": eval_exp,
        }
        print(
            f"Completed {key}: best_ep={train_summary['best_epoch']} "
            f"clean_F1={eval_exp['perturbations']['clean']['dot_f1']:.4f} "
            f"clean_CellAcc={eval_exp['perturbations']['clean']['exact_cell_accuracy']:.4f} "
            f"b+30={eval_exp['perturbations']['brightness_+30']['exact_cell_accuracy']:.4f} "
            f"c0.6={eval_exp['perturbations']['contrast_0.6']['exact_cell_accuracy']:.4f} "
            f"n10={eval_exp['perturbations']['gaussian_noise_sigma_10']['exact_cell_accuracy']:.4f} "
            f"n20={eval_exp['perturbations']['gaussian_noise_sigma_20']['exact_cell_accuracy']:.4f}"
        )

    baseline_hash_after = _sha256_file(BASELINE_CKPT)
    assert baseline_hash_before == baseline_hash_after, "Baseline checkpoint was modified!"
    all_results["baseline_checkpoint_sha256_after"] = baseline_hash_after

    summary_path = Path("logs/exp_step_1_6/ablation_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("Saved ablation summary:", summary_path)


if __name__ == "__main__":
    main()
