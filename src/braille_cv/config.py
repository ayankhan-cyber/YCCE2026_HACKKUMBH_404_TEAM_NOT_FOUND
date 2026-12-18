"""Configurable parameters for the Braille image-processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


VALID_INTERPOLATIONS = {"auto", "nearest", "linear", "cubic", "area"}
VALID_BORDER_MODES = {"replicate", "constant", "reflect"}
VALID_ILLUMINATION_METHODS = {
    "gaussian_divide",
    "morphological_bg",
    "retinex_ssr",
    "none",
}
VALID_COLOR_SPACES = {"BGR", "RGB"}


@dataclass(frozen=True)
class ResizeConfig:
    """Configuration for aspect-ratio-preserving image resizing."""

    enabled: bool = True
    target_long_side: int | None = 1280
    target_short_side: int | None = None
    interpolation: str = "auto"
    pad_to_square: bool = False
    pad_value: int = 0

    def __post_init__(self) -> None:
        if self.interpolation not in VALID_INTERPOLATIONS:
            raise ValueError(
                f"Invalid interpolation '{self.interpolation}'. "
                f"Expected one of {sorted(VALID_INTERPOLATIONS)}."
            )
        if self.enabled and self.target_long_side is None and self.target_short_side is None:
            raise ValueError(
                "Either target_long_side or target_short_side must be set when resize is enabled."
            )
        if self.target_long_side is not None and self.target_short_side is not None:
            raise ValueError("Specify only one of target_long_side or target_short_side.")
        if self.target_long_side is not None and self.target_long_side <= 0:
            raise ValueError("target_long_side must be positive.")
        if self.target_short_side is not None and self.target_short_side <= 0:
            raise ValueError("target_short_side must be positive.")
        if not 0 <= self.pad_value <= 255:
            raise ValueError("pad_value must be in [0, 255].")


@dataclass(frozen=True)
class PerspectiveConfig:
    """Configuration for 4-point document perspective correction."""

    enabled: bool = False
    corners: tuple[tuple[float, float], ...] | None = None
    order_corners: bool = True
    output_size: tuple[int, int] | None = None
    border_mode: str = "replicate"
    border_value: int = 0

    def __post_init__(self) -> None:
        if self.border_mode not in VALID_BORDER_MODES:
            raise ValueError(
                f"Invalid border_mode '{self.border_mode}'. "
                f"Expected one of {sorted(VALID_BORDER_MODES)}."
            )
        if self.output_size is not None:
            w, h = self.output_size
            if w <= 0 or h <= 0:
                raise ValueError("output_size (width, height) must be positive.")
        if self.enabled:
            if self.corners is None or len(self.corners) != 4:
                raise ValueError(
                    "PerspectiveConfig.corners must contain 4 (x, y) points when enabled=True."
                )


@dataclass(frozen=True)
class IlluminationConfig:
    """Configuration for illumination normalization and local CLAHE enhancement."""

    method: str = "gaussian_divide"
    sigma: float = 35.0
    morph_kernel_size: int = 51
    eps: float = 1e-6
    clahe_enabled: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)

    def __post_init__(self) -> None:
        if self.method not in VALID_ILLUMINATION_METHODS:
            raise ValueError(
                f"Invalid illumination method '{self.method}'. "
                f"Expected one of {sorted(VALID_ILLUMINATION_METHODS)}."
            )
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive.")
        if self.morph_kernel_size < 3 or self.morph_kernel_size % 2 == 0:
            raise ValueError("morph_kernel_size must be an odd integer >= 3.")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")
        if self.clahe_clip_limit <= 0.0:
            raise ValueError("clahe_clip_limit must be positive.")
        tx, ty = self.clahe_tile_grid_size
        if tx <= 0 or ty <= 0:
            raise ValueError("clahe_tile_grid_size entries must be positive.")


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for directional micro-shadow and local intensity feature extraction."""

    gradient_kernel_size: int = 3
    directions_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
    local_stats_sigma: float = 5.0
    dog_sigmas: tuple[float, float] = (1.2, 3.6)
    morph_top_black_hat_size: int = 9
    normalize_channels: bool = False
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.gradient_kernel_size not in (-1, 1, 3, 5, 7):
            raise ValueError("gradient_kernel_size must be -1 (Scharr), 1, 3, 5, or 7.")
        if not self.directions_deg:
            raise ValueError("directions_deg must contain at least one angle.")
        if self.local_stats_sigma <= 0.0:
            raise ValueError("local_stats_sigma must be positive.")
        s_in, s_out = self.dog_sigmas
        if s_in <= 0.0 or s_out <= s_in:
            raise ValueError("dog_sigmas must satisfy 0 < sigma_inner < sigma_outer.")
        if self.morph_top_black_hat_size < 3 or self.morph_top_black_hat_size % 2 == 0:
            raise ValueError("morph_top_black_hat_size must be an odd integer >= 3.")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")


@dataclass(frozen=True)
class VisualizationConfig:
    """Configuration for multi-stage debug grid rendering."""

    max_panel_width: int = 420
    cols: int = 3
    colormap: str = "inferno"
    save_path: str | None = None

    def __post_init__(self) -> None:
        if self.max_panel_width <= 32:
            raise ValueError("max_panel_width must be > 32.")
        if self.cols <= 0:
            raise ValueError("cols must be positive.")


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration aggregating all image-processing stages."""

    input_color_space: str = "BGR"
    min_dim: int = 8
    max_dim: int = 20000
    resize: ResizeConfig = field(default_factory=ResizeConfig)
    perspective: PerspectiveConfig = field(default_factory=PerspectiveConfig)
    illumination: IlluminationConfig = field(default_factory=IlluminationConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    def __post_init__(self) -> None:
        if self.input_color_space.upper() not in VALID_COLOR_SPACES:
            raise ValueError(
                f"Invalid input_color_space '{self.input_color_space}'. "
                f"Expected one of {sorted(VALID_COLOR_SPACES)}."
            )
        if self.min_dim <= 0 or self.max_dim < self.min_dim:
            raise ValueError("Invalid min_dim/max_dim bounds.")
