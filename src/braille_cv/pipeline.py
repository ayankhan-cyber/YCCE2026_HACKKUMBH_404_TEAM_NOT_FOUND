"""End-to-end configurable image-processing pipeline for embossed Braille images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.braille_cv.config import PipelineConfig
from src.braille_cv.features import MicroShadowFeatures, extract_micro_shadow_features
from src.braille_cv.geometry import (
    PerspectiveResult,
    ResizeResult,
    correct_perspective,
    resize_aspect_preserving,
    to_grayscale,
)
from src.braille_cv.illumination import apply_clahe, normalize_illumination
from src.braille_cv.io import load_image
from src.braille_cv.visualization import render_debug_grid


@dataclass(frozen=True)
class PipelineResult:
    """Structured output holding intermediate stages and extracted micro-shadow features."""

    loaded_image: np.ndarray
    grayscale: np.ndarray
    perspective: PerspectiveResult
    resized: ResizeResult
    normalized: np.ndarray
    clahe: np.ndarray
    features: MicroShadowFeatures
    debug_grid: np.ndarray | None = None


class BrailleImagePipeline:
    """Modular, non-destructive CV preprocessing and micro-shadow feature pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def process(
        self,
        source: str | Path | np.ndarray,
        *,
        return_debug_grid: bool = False,
    ) -> PipelineResult:
        """Execute stages 1-7 (and optional stage 8 debug visualization).

        Stage order:
            1. Load & validate input (defensive copy; never mutates source).
            2. Convert to 2D uint8 grayscale.
            3. Apply configurable 4-point perspective correction in source coordinates.
            4. Resize while preserving aspect ratio.
            5. Normalize low-frequency illumination field.
            6. Apply CLAHE local contrast enhancement.
            7. Extract multi-directional gradient and local intensity micro-shadow features.
            8. Optionally render/save intermediate stage debug collage.
        """
        loaded = load_image(
            source,
            min_dim=self.config.min_dim,
            max_dim=self.config.max_dim,
        )
        gray = to_grayscale(loaded, color_space=self.config.input_color_space)
        perspective = correct_perspective(gray, self.config.perspective)
        resized = resize_aspect_preserving(perspective.image, self.config.resize)
        normalized = normalize_illumination(resized.image, self.config.illumination)
        clahe_img = apply_clahe(normalized, self.config.illumination)
        features = extract_micro_shadow_features(clahe_img, self.config.features)

        debug_grid: np.ndarray | None = None
        if return_debug_grid or self.config.visualization.save_path is not None:
            stages: dict[str, np.ndarray] = {
                "1_loaded": loaded,
                "2_grayscale": gray,
                "3_perspective": perspective.image,
                "4_resized": resized.image,
                "5_illumination_norm": normalized,
                "6_clahe": clahe_img,
                "7_grad_mag": features.channels["grad_magnitude"],
                "8_dog_response": features.channels["dog_response"],
                "9_local_std": features.channels["local_std"],
            }
            debug_grid = render_debug_grid(stages, self.config.visualization)

        return PipelineResult(
            loaded_image=loaded,
            grayscale=gray,
            perspective=perspective,
            resized=resized,
            normalized=normalized,
            clahe=clahe_img,
            features=features,
            debug_grid=debug_grid,
        )
