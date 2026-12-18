# STEP 1.6 — Illumination-Invariant Micro-Shadow Feature Engineering & Robustness Report

**Branch:** `member-3-model`  
**Date:** 2026-12-18  
**Untouched Baseline Checkpoint:** `checkpoints/baseline_cnn/best_model.pt` (`SHA-256: 5E5D81E32F82DEAC7E8A87DA0FDFDECEA02E88803392AAFC2A68D66D2EC245A9`)  
**Experimental Runner:** `scripts/run_step_1_6_ablation.py`  
**Ablation Summary Artifact (Gitignored):** `logs/exp_step_1_6/ablation_summary.json`

---

## 1. Architecture & Preprocessing Changes

All experimental components live in `src/experiments/` (`illumination_features.py`, `exp_dataset.py`) while keeping `src/models/braille_cnn.py`, `src/dsbi/cell_dataset.py`, `src/training/trainer.py`, and `checkpoints/baseline_cnn/best_model.pt` completely preserved.

### 1.1 Illumination Normalization (`ExpFeatureConfig.mode="illumination_norm"`)
1. Gentle noise stabilization (`gaussian_filter` with `pre_smooth_sigma = 0.75`) to suppress single-pixel noise without erasing 8–14 px dot domes.
2. Background illumination estimation (`bg = gaussian_filter(img_s, sigma=9.0)`) and safe background division (`0.5 * img_s / max(bg, eps)`).
3. Mild adaptive local contrast enhancement via OpenCV CLAHE (`clipLimit = 1.5`, `tileGridSize = (4, 4)`).
4. Local Contrast Normalization (`lcn = (work - local_mean) / max(local_std, 0.02)` with `lcn_sigma = 8.0`) followed by stable patch-level z-score standardization clipped to `[-5.0, 5.0]`.

### 1.2 Micro-Shadow Feature Stack (10 Channels)
Computed via `scipy.ndimage.gaussian_filter` directional/multi-scale derivatives and local relief descriptors:
1. `base_intensity`
2. `grad_x_fine` ($\sigma = 1.0$, horizontal derivative)
3. `grad_y_fine` ($\sigma = 1.0$, vertical derivative — highlight/shadow polarity)
4. `grad_mag_fine` ($\sqrt{g_x^2 + g_y^2}$)
5. `grad_x_coarse` ($\sigma = 2.0$, noise-robust horizontal derivative)
6. `grad_y_coarse` ($\sigma = 2.0$, noise-robust vertical derivative)
7. `dir_45_mid` ($45^\circ$ directional derivative, $\sigma = 1.5$)
8. `dir_135_mid` ($135^\circ$ directional derivative, $\sigma = 1.5$)
9. `dog_relief` (Difference-of-Gaussians $\sigma_{\text{in}}=1.1, \sigma_{\text{out}}=3.2$)
10. `local_texture_std` (local standard deviation at $\sigma = 3.0$)

### 1.3 Experimental Model Configurations
All variants share the exact `BrailleCellCNN` architecture (`channels=(32, 64, 128, 128)`, `AdaptiveAvgPool2d((3, 2))`, `hidden_dim=128`, `dropout=0.25`), `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=128`, `seed=42`, `BCEWithLogitsLoss(pos_weight=train_pos_weight)`, book-disjoint `train` (`7,309` recto cells) / `val` (`2,757` recto cells), with `test.txt` (`88` pages) untouched:
- **A (`A_raw_grayscale_baseline`)**: 1-ch raw `(x/255 - 0.5)/0.5` (existing untouched `best_model.pt`, epoch 14).
- **B (`B_illumination_norm`)**: 1-ch illumination normalization (`best_epoch = 8`, `160.77 s`, `351.44 MiB` peak VRAM).
- **C (`C_micro_shadow`)**: 10-ch micro-shadow features without illumination normalization (`best_epoch = 2`, `110.62 s`, `365.27 MiB` peak VRAM).
- **D (`D_combined`)**: 10-ch illumination normalization + contrast-standardized micro-shadow features (`best_epoch = 15`, `541.79 s`, `365.28 MiB` peak VRAM).
- **D+ (`D_combined_noise_aug`)**: Same 10-ch pipeline as D, trained with mild random training-only perturbations (`noise_std <= 12`, `brightness ±20`, `contrast [0.7, 1.3]`; `best_epoch = 6`, `330.63 s`, `365.28 MiB` peak VRAM).

---

## 2. Clean Validation & Ablation Summary (`val = 2,757` Recto Cells)

| Variant | In Ch | Best Ep | Dot Precision | Dot Recall | Dot F1 | Exact Cell Acc | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **A** Raw Grayscale (Baseline) | `1` | `14` | `0.9992` | `0.9997` | `0.9994` | `0.9971` | `9412 / 6 / 2 / 7122` |
| **B** Illumination Norm | `1` | `8` | `0.9986` | `0.9996` | `0.9991` | `0.9953` | `9408 / 10 / 3 / 7121` |
| **C** Micro-Shadow Only | `10` | `2` | `0.9992` | `0.9997` | `0.9994` | `0.9971` | `9412 / 6 / 2 / 7122` |
| **D** Combined (Norm + Micro-Shadow) | `10` | `15` | `0.9986` | `0.9989` | `0.9987` | `0.9935` | `9408 / 10 / 8 / 7116` |
| **D+** Combined + Mild Noise/Photo Aug | `10` | `6` | `0.9985` | `0.9993` | `0.9989` | `0.9942` | `9407 / 11 / 5 / 7119` |

### Per-Page Clean Exact Cell Accuracy

| Page | Cells | A | B | C | D | D+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OPD+1.jpg` | `413` | `0.9976` | `0.9927` | `0.9976` | `0.9976` | `0.9976` |
| `OPD+2.jpg` | `428` | `0.9953` | `0.9953` | `0.9953` | `0.9907` | `0.9836` |
| `OPD+3.jpg` | `410` | `0.9951` | `0.9951` | `0.9951` | `0.9951` | `0.9976` |
| `SYF+3.jpg` | `469` | `0.9936` | `0.9915` | `0.9936` | `0.9872` | `0.9872` |
| `SYF+4.jpg` | `545` | `1.0000` | `0.9982` | `1.0000` | `1.0000` | `1.0000` |
| `SYF+5.jpg` | `492` | `1.0000` | `0.9980` | `1.0000` | `0.9898` | `0.9980` |

---

## 3. Controlled Robustness Comparison (`dot_f1 / exact_cell_accuracy`)

*(Diagnostic transformations only — not a substitute for real-world multi-directional lighting experiments.)*

| Perturbation | A (Baseline) | B (Illum Norm) | C (Micro-Shadow) | D (Combined) | D+ (Combined+Aug) |
| --- | --- | --- | --- | --- | --- |
| `clean` | `0.9994 / 0.9971` | `0.9991 / 0.9953` | `0.9994 / 0.9971` | `0.9987 / 0.9935` | `0.9989 / 0.9942` |
| `brightness_-30` | `0.9992 / 0.9960` | `0.9982 / 0.9909` | `0.9992 / 0.9956` | `0.9976 / 0.9880` | `0.9980 / 0.9898` |
| `brightness_-15` | `0.9994 / 0.9975` | `0.9985 / 0.9920` | `0.9994 / 0.9967` | `0.9983 / 0.9917` | `0.9980 / 0.9898` |
| `brightness_+15` | `0.9972 / 0.9866` | `0.9992 / 0.9956` | `0.9987 / 0.9931` | `0.9989 / 0.9946` | `0.9987 / 0.9931` |
| **`brightness_+30`** | `0.9678 / 0.8730` | **`0.9991 / 0.9953`** | `0.9871 / 0.9434` | **`0.9990 / 0.9949`** | **`0.9989 / 0.9946`** |
| **`contrast_0.6`** | `0.9692 / 0.8741` | **`0.9989 / 0.9942`** | `0.9784 / 0.9097` | **`0.9988 / 0.9942`** | **`0.9987 / 0.9931`** |
| `contrast_0.8` | `0.9982 / 0.9913` | `0.9992 / 0.9960` | `0.9983 / 0.9920` | `0.9990 / 0.9949` | `0.9988 / 0.9938` |
| `contrast_1.2` | `0.9992 / 0.9956` | `0.9985 / 0.9920` | `0.9994 / 0.9967` | `0.9978 / 0.9888` | `0.9980 / 0.9898` |
| `contrast_1.4` | `0.9989 / 0.9946` | `0.9982 / 0.9909` | `0.9986 / 0.9927` | `0.9975 / 0.9877` | `0.9978 / 0.9888` |
| `gaussian_noise_sigma_5` | `0.9990 / 0.9949` | `0.9972 / 0.9855` | `0.9988 / 0.9938` | `0.9976 / 0.9877` | `0.9992 / 0.9960` |
| **`gaussian_noise_sigma_10`** | `0.8874 / 0.5822` | `0.8981 / 0.6130` | **`0.9830 / 0.9231`** | **`0.9848 / 0.9267`** | **`0.9987 / 0.9935`** |
| **`gaussian_noise_sigma_15`** | `0.4577 / 0.0733` | `0.3324 / 0.0355` | `0.6581 / 0.2648` | **`0.8973 / 0.6065`** | **`0.9968 / 0.9840`** |
| **`gaussian_noise_sigma_20`** | `0.2194 / 0.0160` | `0.0307 / 0.0004` | `0.0934 / 0.0040` | `0.6220 / 0.1795` | **`0.9916 / 0.9597`** |
| `rotate_-3deg` | `0.9992 / 0.9960` | `0.9982 / 0.9913` | `0.9992 / 0.9960` | `0.9988 / 0.9942` | `0.9982 / 0.9906` |
| `rotate_-2deg` | `0.9992 / 0.9960` | `0.9988 / 0.9942` | `0.9993 / 0.9964` | `0.9987 / 0.9938` | `0.9986 / 0.9927` |
| `rotate_-1deg` | `0.9993 / 0.9964` | `0.9987 / 0.9931` | `0.9994 / 0.9971` | `0.9987 / 0.9935` | `0.9989 / 0.9942` |
| `rotate_+1deg` | `0.9994 / 0.9967` | `0.9988 / 0.9938` | `0.9994 / 0.9967` | `0.9989 / 0.9946` | `0.9986 / 0.9927` |
| `rotate_+2deg` | `0.9994 / 0.9967` | `0.9989 / 0.9942` | `0.9993 / 0.9964` | `0.9988 / 0.9938` | `0.9986 / 0.9927` |
| `rotate_+3deg` | `0.9994 / 0.9967` | `0.9989 / 0.9942` | `0.9993 / 0.9964` | `0.9988 / 0.9938` | `0.9984 / 0.9917` |
| `shift_x_-2px` | `0.9983 / 0.9917` | `0.9973 / 0.9866` | `0.9988 / 0.9938` | `0.9963 / 0.9815` | `0.9950 / 0.9753` |
| `shift_x_-1px` | `0.9992 / 0.9956` | `0.9985 / 0.9920` | `0.9994 / 0.9971` | `0.9980 / 0.9898` | `0.9975 / 0.9873` |
| `shift_x_+1px` | `0.9994 / 0.9971` | `0.9990 / 0.9949` | `0.9994 / 0.9967` | `0.9990 / 0.9949` | `0.9989 / 0.9946` |
| `shift_x_+2px` | `0.9994 / 0.9971` | `0.9988 / 0.9938` | `0.9989 / 0.9946` | `0.9986 / 0.9927` | `0.9987 / 0.9935` |
| `shift_y_-2px` | `0.9985 / 0.9924` | `0.9977 / 0.9884` | `0.9978 / 0.9891` | `0.9970 / 0.9855` | `0.9964 / 0.9819` |
| `shift_y_+2px` | `0.9994 / 0.9967` | `0.9982 / 0.9913` | `0.9991 / 0.9953` | `0.9980 / 0.9898` | `0.9982 / 0.9909` |

---

## 4. Key Ablation Insights & Failure Cases

1. **Illumination Normalization (`B`, `D`, `D+`)**: Eliminates the `+30` brightness collapse (`0.8730 -> 0.9949–0.9953`) and `0.6x` contrast collapse (`0.8741 -> 0.9942`).
2. **Micro-Shadow Derivatives (`C`, `D`, `D+`)**: Multi-scale Gaussian derivatives dramatically improve `sigma=10` noise resilience (`0.5822 -> 0.9231` in C, `0.9267` in D) by low-pass smoothing pixel-level noise while keeping dot shadow edges.
3. **Synergy + Mild Augmentation (`D+`)**: Combining illumination normalization + micro-shadow features + mild training noise/photometric augmentation (`D_combined_noise_aug`) sustains `0.9935` exact cell accuracy at `sigma=10`, `0.9840` at `sigma=15`, and `0.9597` at `sigma=20` (vs. `0.0160` for raw baseline A).
4. **Failure / Trade-off Cases**:
   - Clean accuracy trades off slightly (`0.9971` in A/C vs. `0.9935` in D and `0.9942` in D+), mainly from `OPD+2` (`0.9836` in D+ vs `0.9953` in A) where faint low-relief dots and creases are slightly blurred by `pre_smooth_sigma=0.75`.
   - `shift_x_-2px` drops slightly more on D+ (`0.9753` vs `0.9917` on A) because no spatial shift augmentation was included during training.

---

## 5. Limitations

- **No Real-World Multi-Angle Lighting Proof Yet:** All perturbations are synthetic on DSBI flatbed scans; rotated illumination angles (e.g., side-lit vs. top-lit smartphone photos) have not been empirically tested until a multi-angle camera dataset (e.g., Angelina or captured samples) is evaluated.
- **CPU Preprocessing Cost:** On-the-fly SciPy filtering in `ExpBrailleCellDataset.__getitem__` makes 10-channel epochs slower than raw tensor loading (`~330–541 s` vs `~44 s`); caching precomputed features for static configs would speed training significantly.
- **Untouched Test Set:** `test.txt` (`88` pages) remains reserved and completely untouched.

---

## 6. Reproducibility Instructions

```powershell
# Run full Step 1.6 ablation (preserves checkpoints/baseline_cnn/best_model.pt)
.\.venv\Scripts\python.exe scripts\run_step_1_6_ablation.py

# Run static compilation & full test suite with warnings as errors
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
.\.venv\Scripts\python.exe -W error -m pytest
```

## 7. Technical Verdict

**PASS** — Original baseline (`best_model.pt`) is byte-identical (`SHA-256: 5E5D81E3...`), zero train/val/test leakage occurred, and the Step 1.6 experimental pipeline (`D_combined` and `D_combined_noise_aug`) delivers large, quantified robustness gains across bright shifts (`+12.2 pp`), low contrast (`+11.9–12.0 pp`), and Gaussian noise (`+34.5 pp` at `sigma=10` purely from features; `+94.4 pp` at `sigma=20` with mild training augmentation).
