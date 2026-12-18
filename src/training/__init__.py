"""Training and evaluation utilities for custom Braille models."""

from src.training.metrics import compute_braille_metrics
from src.training.trainer import (
    TrainConfig,
    evaluate_model,
    resolve_device,
    set_global_seed,
    train_baseline_cnn,
)

__all__ = [
    "TrainConfig",
    "compute_braille_metrics",
    "evaluate_model",
    "resolve_device",
    "set_global_seed",
    "train_baseline_cnn",
]
