"""Modular image-processing foundation for lighting-invariant Braille analysis."""

from src.braille_cv.config import (
    FeatureConfig,
    IlluminationConfig,
    PerspectiveConfig,
    PipelineConfig,
    ResizeConfig,
    VisualizationConfig,
)
from src.braille_cv.features import MicroShadowFeatures, extract_micro_shadow_features
from src.braille_cv.geometry import (
    InvalidGeometryError,
    PerspectiveResult,
    ResizeResult,
    correct_perspective,
    order_quad_points,
    resize_aspect_preserving,
    to_grayscale,
)
from src.braille_cv.illumination import apply_clahe, normalize_illumination
from src.braille_cv.io import ImageLoadError, InvalidImageError, load_image, validate_image
from src.braille_cv.pipeline import BrailleImagePipeline, PipelineResult
from src.braille_cv.visualization import render_debug_grid

__all__ = [
    "BrailleImagePipeline",
    "FeatureConfig",
    "IlluminationConfig",
    "ImageLoadError",
    "InvalidGeometryError",
    "InvalidImageError",
    "MicroShadowFeatures",
    "PerspectiveConfig",
    "PerspectiveResult",
    "PipelineConfig",
    "PipelineResult",
    "ResizeConfig",
    "ResizeResult",
    "apply_clahe",
    "correct_perspective",
    "extract_micro_shadow_features",
    "load_image",
    "normalize_illumination",
    "order_quad_points",
    "render_debug_grid",
    "resize_aspect_preserving",
    "to_grayscale",
    "validate_image",
]
