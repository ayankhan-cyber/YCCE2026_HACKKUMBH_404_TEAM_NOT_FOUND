"""Unit and smoke tests for cell dataset, custom Braille CNN, metrics, and trainer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.dsbi import CellCropConfig, DSBICellDataset, build_dsbi_splits
from src.models import BrailleCNNConfig, BrailleCellCNN
from src.training import TrainConfig, compute_braille_metrics, train_baseline_cnn


DSBI_ROOT = Path("data/raw/dsbi/DSBI-master")


def test_braille_cnn_shapes_and_probabilities() -> None:
    cfg = BrailleCNNConfig(in_channels=1, channels=(16, 32, 64, 64), hidden_dim=64)
    model = BrailleCellCNN(cfg)
    x = torch.randn((4, 1, 64, 48))
    logits = model(x)
    probs = model.predict_proba(x)

    assert logits.shape == (4, 6)
    assert probs.shape == (4, 6)
    assert torch.isfinite(logits).all()
    assert bool((probs >= 0.0).all() and (probs <= 1.0).all())


def test_compute_braille_metrics_exact_and_errors() -> None:
    # 2 cells: first exact match, second has 1 FP (dot 2) and 1 FN (dot 6)
    probs = torch.tensor(
        [
            [0.9, 0.1, 0.8, 0.2, 0.1, 0.9],
            [0.9, 0.8, 0.1, 0.1, 0.1, 0.2],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [
            [1, 0, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )
    m = compute_braille_metrics(probs, targets, from_logits=False)
    assert m["num_cells"] == 2
    assert m["exact_cell_accuracy"] == pytest.approx(0.5)
    assert m["confusion_matrix"] == {"tn": 6, "fp": 1, "fn": 1, "tp": 4}
    assert m["dot_precision"] == pytest.approx(4 / 5)
    assert m["dot_recall"] == pytest.approx(4 / 5)
    assert len(m["false_positive_examples"]) == 1
    assert len(m["false_negative_examples"]) == 1


@pytest.mark.skipif(not DSBI_ROOT.exists(), reason="Extracted DSBI dataset not present")
def test_cell_dataset_extraction_and_smoke_training(tmp_path: Path) -> None:
    rep = build_dsbi_splits(DSBI_ROOT, mode="book_disjoint", val_fraction=0.2, seed=42)
    crop_cfg = CellCropConfig(sides=("recto",), output_size=(64, 48))

    # Use 1 train page and 1 val page for fast smoke test
    train_ds = DSBICellDataset(rep.train_pages[:1], config=crop_cfg)
    val_ds = DSBICellDataset(rep.val_pages[:1], config=crop_cfg)

    assert len(train_ds) > 0 and len(val_ds) > 0
    item = train_ds[0]
    assert item["image"].shape == (1, 64, 48)
    assert item["image"].dtype == torch.float32
    assert torch.isfinite(item["image"]).all()
    assert item["target"].shape == (6,)
    assert item["metadata"]["side"] == "recto"

    summary = train_baseline_cnn(
        train_ds,
        val_ds,
        model_config=BrailleCNNConfig(channels=(8, 16, 16, 16), hidden_dim=32),
        train_config=TrainConfig(
            epochs=2,
            batch_size=32,
            early_stopping_patience=2,
            seed=123,
            device="cpu",
            checkpoint_dir=str(tmp_path / "ckpts"),
            history_path=str(tmp_path / "history.json"),
        ),
    )
    assert summary["epochs_completed"] == 2
    assert (tmp_path / "ckpts" / "best_model.pt").exists()
    assert (tmp_path / "history.json").exists()
