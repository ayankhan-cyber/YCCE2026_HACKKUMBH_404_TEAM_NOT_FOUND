"""Experimental cell dataset wrapper and Step 1.6 ablation utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.dsbi.cell_dataset import CellCropConfig, DSBICellDataset
from src.dsbi.splits import DSBIPageRecord
from src.experiments.illumination_features import ExpFeatureConfig, transform_patch_uint8


class ExpBrailleCellDataset(Dataset[dict[str, Any]]):
    """Experimental cell dataset applying configurable Step 1.6 feature extraction."""

    def __init__(
        self,
        pages: Sequence[DSBIPageRecord],
        *,
        crop_config: CellCropConfig | None = None,
        feature_config: ExpFeatureConfig | None = None,
        noise_aug_std: float = 0.0,
        brightness_aug_range: float = 0.0,
        contrast_aug_range: tuple[float, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.crop_config = crop_config or CellCropConfig(sides=("recto",))
        self.feature_config = feature_config or ExpFeatureConfig(mode="combined")
        self.noise_aug_std = float(noise_aug_std)
        self.brightness_aug_range = float(brightness_aug_range)
        self.contrast_aug_range = contrast_aug_range
        self._rng = np.random.default_rng(seed)

        self._base = DSBICellDataset(pages, config=self.crop_config)
        self.samples = self._base.samples
        self._raw_patches = [self._base._extract_patch(s) for s in self._base.samples]

    def __len__(self) -> int:
        return len(self._base)

    def _apply_train_aug(self, patch_u8: np.ndarray) -> np.ndarray:
        if self.brightness_aug_range <= 0.0 and self.contrast_aug_range is None and self.noise_aug_std <= 0.0:
            return patch_u8
        arr = patch_u8.astype(np.float32)
        if self.contrast_aug_range is not None:
            alpha = float(self._rng.uniform(self.contrast_aug_range[0], self.contrast_aug_range[1]))
            mu = float(arr.mean())
            arr = mu + alpha * (arr - mu)
        if self.brightness_aug_range > 0.0:
            delta = float(self._rng.uniform(-self.brightness_aug_range, self.brightness_aug_range))
            arr = arr + delta
        if self.noise_aug_std > 0.0:
            sigma = float(self._rng.uniform(0.0, self.noise_aug_std))
            if sigma > 0.0:
                arr = arr + self._rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        return np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._base.samples[index]
        patch_u8 = self._apply_train_aug(self._raw_patches[index])
        feat = transform_patch_uint8(patch_u8, self.feature_config)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(feat)),
            "target": torch.tensor(sample.dots, dtype=torch.float32),
            "metadata": {
                "page_id": sample.page_id,
                "book_name": sample.book_name,
                "side": sample.side,
                "row": sample.row,
                "col": sample.col,
            },
        }

    def summary(self) -> dict[str, Any]:
        out = self._base.summary()
        out["feature_config"] = asdict(self.feature_config)
        return out
