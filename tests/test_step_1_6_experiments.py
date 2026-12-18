"""Tests for Step 1.6 illumination normalization, micro-shadow features, and preservation checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dsbi import CellCropConfig, build_dsbi_splits
from src.experiments import (
    ExpBrailleCellDataset,
    ExpFeatureConfig,
    VALID_FEATURE_MODES,
    transform_patch_uint8,
)
from src.models import BrailleCNNConfig, BrailleCellCNN
from src.training.metrics import compute_braille_metrics


DSBI_ROOT = Path("data/raw/dsbi/DSBI-master")
BASELINE_CKPT = Path("checkpoints/baseline_cnn/best_model.pt")
ABLATION_SUMMARY = Path("logs/exp_step_1_6/ablation_summary.json")


@pytest.mark.parametrize("mode", VALID_FEATURE_MODES)
def test_feature_modes_output_shapes_and_finiteness(mode: str) -> None:
    cfg = ExpFeatureConfig(mode=mode)
    # Synthetic uneven-brightness embossed patch
    yy, xx = np.mgrid[0:64, 0:48].astype(np.float32)
    patch = np.clip(90.0 + 1.2 * xx + 25.0 * np.exp(-((xx - 16) ** 2 + (yy - 20) ** 2) / 18.0), 0, 255).astype(np.uint8)
    out = transform_patch_uint8(patch, cfg)
    assert out.shape == (cfg.num_channels, 64, 48)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()

    # Flat uniform patch must also remain finite (no divide-by-zero)
    flat = np.full((64, 48), 140, dtype=np.uint8)
    out_flat = transform_patch_uint8(flat, cfg)
    assert out_flat.shape == (cfg.num_channels, 64, 48)
    assert np.isfinite(out_flat).all()


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = a.ravel(), b.ravel()
    return float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-8))


def test_illumination_norm_reduces_brightness_and_contrast_drift() -> None:
    yy, xx = np.mgrid[0:64, 0:48].astype(np.float32)
    base = (
        120.0
        + 40.0 * np.exp(-((xx - 14) ** 2 + (yy - 16) ** 2) / 16.0)
        - 35.0 * np.exp(-((xx - 14) ** 2 + (yy - 22) ** 2) / 16.0)
    )
    u8_base = np.clip(np.round(base), 0, 255).astype(np.uint8)
    u8_bright = np.clip(np.round(base + 30.0), 0, 255).astype(np.uint8)
    u8_low_c = np.clip(np.round(120.0 + 0.6 * (base - 120.0)), 0, 255).astype(np.uint8)

    raw_cfg = ExpFeatureConfig(mode="raw_grayscale")
    ill_cfg = ExpFeatureConfig(mode="illumination_norm")
    comb_cfg = ExpFeatureConfig(mode="combined")

    # Brightness shift (+30): illumination_norm & combined keep cosine similarity high vs raw drift
    raw_cos_b = _cosine_sim(transform_patch_uint8(u8_base, raw_cfg), transform_patch_uint8(u8_bright, raw_cfg))
    ill_cos_b = _cosine_sim(transform_patch_uint8(u8_base, ill_cfg), transform_patch_uint8(u8_bright, ill_cfg))
    comb_cos_b = _cosine_sim(transform_patch_uint8(u8_base, comb_cfg), transform_patch_uint8(u8_bright, comb_cfg))
    assert ill_cos_b > raw_cos_b
    assert comb_cos_b > raw_cos_b

    # Contrast scaling (0.6x): raw shrinks feature std by ~40%, while illumination_norm/combined stay near 0%
    raw_base = transform_patch_uint8(u8_base, raw_cfg)
    raw_lowc = transform_patch_uint8(u8_low_c, raw_cfg)
    raw_std_drift = abs(float(raw_lowc.std()) - float(raw_base.std())) / float(raw_base.std())

    comb_base = transform_patch_uint8(u8_base, comb_cfg)
    comb_lowc = transform_patch_uint8(u8_low_c, comb_cfg)
    comb_std_drift = abs(float(comb_lowc.std()) - float(comb_base.std())) / float(comb_base.std())
    assert comb_std_drift < raw_std_drift
    assert _cosine_sim(comb_base, comb_lowc) > 0.98


@pytest.mark.skipif(
    not (DSBI_ROOT.exists() and BASELINE_CKPT.exists() and ABLATION_SUMMARY.exists()),
    reason="DSBI dataset or Step 1.6 ablation artifacts not present",
)
def test_baseline_preserved_and_experimental_checkpoints_reproducible() -> None:
    # 1. Baseline checkpoint hash unchanged vs recorded pre-experiment hash
    summary = json.loads(ABLATION_SUMMARY.read_text(encoding="utf-8"))
    actual_base_hash = hashlib.sha256(BASELINE_CKPT.read_bytes()).hexdigest().upper()
    assert actual_base_hash == summary["baseline_checkpoint_sha256_before"]
    assert actual_base_hash == summary["baseline_checkpoint_sha256_after"]

    # 2. Zero split leakage
    rep = build_dsbi_splits(DSBI_ROOT, mode="book_disjoint", val_fraction=0.2, seed=42)
    assert rep.page_overlap_train_val == 0
    assert rep.page_overlap_train_test == 0
    assert rep.page_overlap_val_test == 0
    assert rep.book_overlap_train_val == ()

    # 3. Verify experimental Variant D_combined_noise_aug reproduces clean validation metrics
    v_info = summary["variants"]["D_combined_noise_aug"]
    ckpt_path = Path(v_info["checkpoint"])
    assert ckpt_path.exists()
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest().upper() == v_info["checkpoint_sha256"]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = BrailleCellCNN(BrailleCNNConfig(**ckpt["model_config"])).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    val_ds = ExpBrailleCellDataset(
        rep.val_pages,
        crop_config=CellCropConfig(sides=("recto",)),
        feature_config=ExpFeatureConfig(mode="combined"),
    )
    imgs = torch.stack([val_ds[i]["image"] for i in range(len(val_ds))], dim=0)
    targets = torch.stack([val_ds[i]["target"] for i in range(len(val_ds))], dim=0)
    with torch.no_grad():
        logits = model(imgs)
    metrics = compute_braille_metrics(logits, targets, from_logits=True)
    logged_clean = v_info["evaluation"]["perturbations"]["clean"]
    assert round(metrics["dot_f1"], 6) == logged_clean["dot_f1"]
    assert round(metrics["exact_cell_accuracy"], 6) == logged_clean["exact_cell_accuracy"]
