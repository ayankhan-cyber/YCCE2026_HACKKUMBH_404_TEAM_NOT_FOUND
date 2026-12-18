"""Reproducible runner for training the custom DSBI 6-dot Braille CNN baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dsbi import CellCropConfig, DSBICellDataset, build_dsbi_splits
from src.models import BrailleCNNConfig
from src.training import TrainConfig, train_baseline_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom 6-dot Braille CNN baseline on DSBI.")
    parser.add_argument("--dataset-root", type=str, default="data/raw/dsbi/DSBI-master")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/baseline_cnn")
    parser.add_argument("--history-path", type=str, default="logs/baseline_cnn/history.json")
    args = parser.parse_args()

    split_report = build_dsbi_splits(
        Path(args.dataset_root),
        mode="book_disjoint",
        val_fraction=0.2,
        seed=args.seed,
    )
    assert split_report.page_overlap_train_val == 0
    assert split_report.page_overlap_train_test == 0
    assert split_report.page_overlap_val_test == 0
    assert split_report.book_overlap_train_val == ()

    crop_cfg = CellCropConfig(sides=("recto",))
    train_ds = DSBICellDataset(split_report.train_pages, config=crop_cfg)
    val_ds = DSBICellDataset(split_report.val_pages, config=crop_cfg)

    summary = train_baseline_cnn(
        train_ds,
        val_ds,
        model_config=BrailleCNNConfig(),
        train_config=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            early_stopping_patience=args.patience,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            history_path=args.history_path,
        ),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
