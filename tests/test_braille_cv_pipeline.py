"""Synthetic pipeline tests for src.braille_cv (no dataset or model training)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.braille_cv import (
    BrailleImagePipeline,
    FeatureConfig,
    IlluminationConfig,
    ImageLoadError,
    InvalidGeometryError,
    InvalidImageError,
    PerspectiveConfig,
    PipelineConfig,
    ResizeConfig,
    VisualizationConfig,
    apply_clahe,
    correct_perspective,
    extract_micro_shadow_features,
    load_image,
    normalize_illumination,
    order_quad_points,
    resize_aspect_preserving,
    to_grayscale,
)


def _make_synthetic_embossed_sheet(
    width: int = 320,
    height: int = 240,
    *,
    light_angle_deg: float = 0.0,
) -> np.ndarray:
    """Create a synthetic grayscale image with uneven illumination and paired dot relief.

    Each synthetic embossed dot has a bright side and a dark shadow side along
    ``light_angle_deg``, strictly for software pipeline verification.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Smooth uneven illumination gradient across the sheet
    bg = 110.0 + 60.0 * (xx / float(width)) + 30.0 * (yy / float(height))
    img = bg.copy()

    dx = float(np.cos(np.deg2rad(light_angle_deg))) * 2.5
    dy = float(np.sin(np.deg2rad(light_angle_deg))) * 2.5

    centers = [(80, 70), (140, 70), (200, 70), (80, 140), (140, 140), (200, 140)]
    for cx, cy in centers:
        bright = np.exp(-(((xx - (cx - dx)) ** 2 + (yy - (cy - dy)) ** 2) / (2.0 * 3.0**2)))
        shadow = np.exp(-(((xx - (cx + dx)) ** 2 + (yy - (cy + dy)) ** 2) / (2.0 * 3.0**2)))
        img += 35.0 * bright - 35.0 * shadow

    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def test_image_loading_and_immutability(tmp_path: Path) -> None:
    gray = _make_synthetic_embossed_sheet(160, 120)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    snapshot = bgr.copy()

    loaded_arr = load_image(bgr)
    assert loaded_arr.shape == bgr.shape
    assert np.array_equal(loaded_arr, bgr)
    loaded_arr[0, 0, 0] ^= 0xFF
    assert np.array_equal(bgr, snapshot), "Original array must never be mutated."

    img_path = tmp_path / "synthetic.png"
    assert cv2.imwrite(str(img_path), bgr)
    loaded_file = load_image(img_path)
    assert loaded_file.shape == bgr.shape
    assert np.array_equal(loaded_file, bgr)


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        123,
        np.array([], dtype=np.uint8),
        np.zeros((16,), dtype=np.uint8),
        np.zeros((1, 16, 16, 3), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.uint8),
        np.zeros((32, 32, 2), dtype=np.uint8),
        np.zeros((32, 32, 5), dtype=np.uint8),
        np.zeros((32, 32), dtype=bool),
        np.array([[np.nan] * 16] * 16, dtype=np.float32),
        np.array([[np.inf] * 16] * 16, dtype=np.float32),
    ],
)
def test_invalid_image_arrays_rejected(bad_input: object) -> None:
    with pytest.raises(InvalidImageError):
        load_image(bad_input)  # type: ignore[arg-type]


def test_invalid_image_files_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.png"
    with pytest.raises(ImageLoadError):
        load_image(missing)

    dir_path = tmp_path / "folder"
    dir_path.mkdir()
    with pytest.raises(ImageLoadError):
        load_image(dir_path)

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ImageLoadError):
        load_image(empty_file)

    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not-a-valid-png-header")
    with pytest.raises(ImageLoadError):
        load_image(corrupt_file)


def test_grayscale_conversion_color_spaces_and_dtypes() -> None:
    bgr = np.zeros((32, 48, 3), dtype=np.uint8)
    bgr[:, :, 2] = 200  # High red in BGR
    gray_bgr = to_grayscale(bgr, color_space="BGR")
    gray_rgb = to_grayscale(bgr, color_space="RGB")
    assert gray_bgr.shape == (32, 48)
    assert gray_bgr.dtype == np.uint8
    assert gray_rgb.shape == (32, 48)
    # Red weight (~0.299) > Blue weight (~0.114)
    assert int(gray_bgr[0, 0]) > int(gray_rgb[0, 0])

    bgra = np.zeros((24, 24, 4), dtype=np.uint8)
    bgra[:, :, :3] = 128
    bgra[:, :, 3] = 255
    assert to_grayscale(bgra).shape == (24, 24)

    unit_float = np.full((20, 30), 0.5, dtype=np.float32)
    u8 = to_grayscale(unit_float)
    assert u8.dtype == np.uint8
    assert abs(int(u8[0, 0]) - 128) <= 1

    u16 = np.full((20, 30), 65535, dtype=np.uint16)
    assert int(to_grayscale(u16)[0, 0]) == 255


def test_resize_preserves_aspect_ratio_and_padding() -> None:
    img = np.zeros((300, 600, 3), dtype=np.uint8)
    cfg = ResizeConfig(target_long_side=300, pad_to_square=False)
    res = resize_aspect_preserving(img, cfg)
    assert res.image.shape == (150, 300, 3)
    assert res.resized_size == (300, 150)
    assert pytest.approx(res.scale_x, rel=1e-4) == 0.5
    assert pytest.approx(res.scale_y, rel=1e-4) == 0.5
    assert res.pad_offset == (0, 0)

    cfg_pad = ResizeConfig(target_long_side=200, pad_to_square=True, pad_value=17)
    res_pad = resize_aspect_preserving(img, cfg_pad)
    assert res_pad.image.shape == (200, 200, 3)
    assert res_pad.resized_size == (200, 100)
    assert res_pad.pad_offset == (0, 50)
    assert int(res_pad.image[0, 0, 0]) == 17


def test_perspective_correction_known_points_and_validation() -> None:
    # Build a crisp upright marker sheet (200x120) with distinct corner quadrants
    upright = np.full((120, 200), 40, dtype=np.uint8)
    upright[0:40, 0:60] = 220     # Top-left bright block
    upright[0:40, 140:200] = 160  # Top-right mid block
    upright[80:120, 140:200] = 240  # Bottom-right bright block

    src_rect = np.array(
        [[0.0, 0.0], [199.0, 0.0], [199.0, 119.0], [0.0, 119.0]],
        dtype=np.float32,
    )
    warped_corners = np.array(
        [[50.0, 30.0], [270.0, 45.0], [250.0, 190.0], [35.0, 175.0]],
        dtype=np.float32,
    )
    fwd_h = cv2.getPerspectiveTransform(src_rect, warped_corners)
    camera_view = cv2.warpPerspective(upright, fwd_h, (320, 240), flags=cv2.INTER_NEAREST)

    # Supply unordered corners to also test automatic corner ordering
    unordered = (
        tuple(warped_corners[2]),
        tuple(warped_corners[0]),
        tuple(warped_corners[3]),
        tuple(warped_corners[1]),
    )
    cfg = PerspectiveConfig(
        enabled=True,
        corners=unordered,
        order_corners=True,
        output_size=(200, 120),
    )
    res = correct_perspective(camera_view, cfg)
    assert res.image.shape == (120, 200)
    assert res.output_size == (200, 120)
    assert res.homography.shape == (3, 3)

    # Verify recovered corner regions match expected intensities
    assert res.image[15, 25] > 190
    assert res.image[15, 175] > 130
    assert res.image[100, 175] > 210
    assert res.image[100, 25] < 70

    # Collinear and coincident corners must fail safely
    with pytest.raises(InvalidGeometryError):
        order_quad_points(((0.0, 0.0), (50.0, 0.0), (100.0, 0.0), (150.0, 0.0)))
    with pytest.raises(InvalidGeometryError):
        order_quad_points(((10.0, 10.0), (10.0, 10.0), (50.0, 10.0), (50.0, 50.0)))


@pytest.mark.parametrize(
    "method",
    ["gaussian_divide", "morphological_bg", "retinex_ssr", "none"],
)
def test_illumination_normalization_and_clahe_stability(method: str) -> None:
    # 1. Flat constant image must remain finite and stable
    flat = np.full((64, 64), 120, dtype=np.uint8)
    cfg = IlluminationConfig(method=method, sigma=12.0, morph_kernel_size=15)
    norm_flat = normalize_illumination(flat, cfg)
    assert norm_flat.shape == flat.shape
    assert norm_flat.dtype == np.float32
    assert np.isfinite(norm_flat).all()
    assert float(norm_flat.min()) >= 0.0 and float(norm_flat.max()) <= 1.0

    # 2. Unevenly lit embossed sheet should retain dot contrast while reducing background drift
    sheet = _make_synthetic_embossed_sheet(240, 180)
    norm_sheet = normalize_illumination(sheet, cfg)
    assert norm_sheet.shape == sheet.shape
    assert np.isfinite(norm_sheet).all()

    clahe_out = apply_clahe(norm_sheet, cfg)
    assert clahe_out.shape == sheet.shape
    assert clahe_out.dtype == np.uint8
    assert int(clahe_out.min()) >= 0 and int(clahe_out.max()) <= 255
    assert float(clahe_out.std()) > 0.0


def test_micro_shadow_directional_features_and_flat_stability() -> None:
    feat_cfg = FeatureConfig(
        gradient_kernel_size=3,
        directions_deg=(0.0, 45.0, 90.0, 135.0),
        local_stats_sigma=4.0,
        dog_sigmas=(1.0, 3.0),
        morph_top_black_hat_size=7,
    )

    # Flat image -> zero gradients/top-hats, finite z-score
    flat = np.full((64, 64), 128, dtype=np.uint8)
    flat_feats = extract_micro_shadow_features(flat, feat_cfg)
    assert flat_feats.feature_map.dtype == np.float32
    assert flat_feats.feature_map.shape[:2] == (64, 64)
    assert flat_feats.feature_map.shape[2] == len(flat_feats.channel_names)
    assert np.isfinite(flat_feats.feature_map).all()
    assert np.allclose(flat_feats.channels["grad_magnitude"], 0.0, atol=1e-6)

    # Synthetic horizontal lighting (0 deg) should produce stronger 0 deg abs gradient than 90 deg
    sheet_0 = _make_synthetic_embossed_sheet(160, 120, light_angle_deg=0.0)
    feats_0 = extract_micro_shadow_features(sheet_0, feat_cfg)
    assert np.isfinite(feats_0.feature_map).all()
    energy_0 = float(feats_0.channels["grad_abs_deg_0"].mean())
    energy_90 = float(feats_0.channels["grad_abs_deg_90"].mean())
    assert energy_0 > energy_90

    # Both highlight (white_tophat) and shadow (black_hat) peaks should be present
    assert float(feats_0.channels["white_tophat"].max()) > 0.0
    assert float(feats_0.channels["black_hat"].max()) > 0.0


def test_end_to_end_pipeline_and_debug_visualization(tmp_path: Path) -> None:
    sheet_gray = _make_synthetic_embossed_sheet(320, 240)
    sheet_bgr = cv2.cvtColor(sheet_gray, cv2.COLOR_GRAY2BGR)
    snapshot = sheet_bgr.copy()

    debug_out = tmp_path / "debug_grid.png"
    cfg = PipelineConfig(
        resize=ResizeConfig(target_long_side=160),
        perspective=PerspectiveConfig(
            enabled=True,
            corners=((10.0, 10.0), (310.0, 15.0), (305.0, 225.0), (15.0, 220.0)),
        ),
        illumination=IlluminationConfig(method="gaussian_divide", sigma=15.0),
        features=FeatureConfig(),
        visualization=VisualizationConfig(max_panel_width=240, cols=3, save_path=str(debug_out)),
    )
    pipeline = BrailleImagePipeline(cfg)
    result = pipeline.process(sheet_bgr, return_debug_grid=True)

    # Original input preserved
    assert np.array_equal(sheet_bgr, snapshot)
    # Output spatial alignment across stages 4-7
    h, w = result.resized.image.shape[:2]
    assert max(h, w) == 160
    assert result.normalized.shape == (h, w)
    assert result.clahe.shape == (h, w)
    assert result.features.feature_map.shape[:2] == (h, w)
    assert np.isfinite(result.features.feature_map).all()

    # Debug collage generated and saved cleanly
    assert result.debug_grid is not None
    assert result.debug_grid.ndim == 3 and result.debug_grid.shape[2] == 3
    assert result.debug_grid.dtype == np.uint8
    assert debug_out.exists() and debug_out.stat().st_size > 0
