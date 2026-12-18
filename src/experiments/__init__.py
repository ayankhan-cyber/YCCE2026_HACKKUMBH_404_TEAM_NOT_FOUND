"""Step 1.6 experimental modules for illumination-invariant micro-shadow analysis."""

from src.experiments.exp_dataset import ExpBrailleCellDataset
from src.experiments.illumination_features import (
    VALID_FEATURE_MODES,
    ExpFeatureConfig,
    transform_patch_uint8,
)

__all__ = [
    "ExpBrailleCellDataset",
    "ExpFeatureConfig",
    "VALID_FEATURE_MODES",
    "transform_patch_uint8",
]
