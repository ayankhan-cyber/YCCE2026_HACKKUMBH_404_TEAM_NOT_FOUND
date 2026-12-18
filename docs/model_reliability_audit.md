# ED-03 Braille Buddy — Independent Model Validation & Reliability Audit

**Audit Date:** 2026-12-18  
**Branch:** `member-3-model`  
**Audited Checkpoint:** `checkpoints/baseline_cnn/best_model.pt` (epoch `14`, untouched)  
**Audit Script:** `scripts/audit_baseline_cnn.py`  
**Audit Artifacts (Gitignored):** `outputs/audit_baseline/audit_summary.json`, `outputs/audit_baseline/error_cells_montage.png`

---

## 1. Reproducibility & Checkpoint Consistency

Reloaded `checkpoints/baseline_cnn/best_model.pt` and recreated the book-disjoint validation dataset (`val_pages = 6`, `2,757` recto cells) from scratch:
- **Checkpoint / Log Consistency:** `epoch = 14 == history.best_epoch`; normalized `model_config` and `train_config` match identically (`torch.save` stores Python tuples whereas JSON round-trips tuples as lists).
- **Exact Metric Match:** Every validation metric reproduced to full floating-point precision:
  - `num_cells`: `2,757`
  - `dot_precision`: `0.9991582491582491`
  - `dot_recall`: `0.9997192588433464`
  - `dot_f1`: `0.9994386752736457`
  - `dot_accuracy`: `0.9995163825414097`
  - `exact_cell_accuracy`: `0.9970982952484585` (`2,749 / 2,757`)
  - `confusion_matrix`: `TN = 9,412`, `FP = 6`, `FN = 2`, `TP = 7,122`

---

## 2. Leakage Audit Findings

- **Split Isolation:** `page_overlap_train_val = 0`, `page_overlap_train_test = 0`, `page_overlap_val_test = 0`, `book_overlap_train_val = []` (`train`: `Massage`, `Math`; `val`: `Ordinary Printed Document`, `Shaver Yang Fengting`; `test.txt` `88` pages untouched).
- **Crop-Level Duplicate & Distance Check:**
  - `train` unique crop SHA-256 hashes: `7,309 / 7,309`
  - `val` unique crop SHA-256 hashes: `2,757 / 2,757`
  - Exact `train` ↔ `val` uint8 crop SHA-256 overlap: **`0`**
  - Nearest-neighbor L2 distance (`val -> train`, flattened normalized `3,072`-dim patches): `min = 2.3136`, `p5 = 3.0261`, `median = 4.3261`, `max = 7.6682`.
- **Recto/Verso Relationship:** Confirmed `sides=("recto",)` excludes verso cells (`0` conflicting polarity annotations).
- **Preprocessing & Class Weight Isolation:** Normalization uses fixed constants `(x / 255.0 - 0.5) / 0.5` and `BCEWithLogitsLoss(pos_weight=...)` uses training split counts only (`0` validation statistics touched during training).

---

## 3. Independent Baselines (Fit on `train` Only)

| Model / Baseline (Fit Strictly on `train = 7,309`) | Dot Precision | Dot Recall | Dot F1 | Exact 6-Dot Cell Acc |
| --- | ---: | ---: | ---: | ---: |
| Majority-class (`[0, 0, 0, 0, 1, 0]`) | `0.4266` | `0.1651` | `0.2380` | `0.0326` |
| Constant per-dot `train` probs (`BCE = 0.6843`, thresh `0.5`) | `0.4266` | `0.1651` | `0.2380` | `0.0326` |
| `LogisticRegression` on `16x12` grayscale pixels | `0.9991` | `0.9074` | `0.9510` | `0.8720` |
| `LogisticRegression` on `24` local dot-zone features | `0.9987` | `0.9930` | `0.9958` | `0.9801` |
| **`BrailleCellCNN` (from scratch)** | **`0.9992`** | **`0.9997`** | **`0.9994`** | **`0.9971`** |

**Interpretation:** Even a 24-feature linear model (`LogisticRegression`) reaches `98.01%` exact cell accuracy because DSBI's flatbed-scanned `200 dpi` pages have consistent directional scanner lighting and oracle `(v_lines, h_lines)` dot-center alignment. The custom CNN reduces errors from `59` dot errors (`50 FN, 9 FP`) down to `8` dot errors (`2 FN, 6 FP`).

---

## 4. Per-Page Error Analysis & Confusion Matrices

### 4.1 Per-Page Validation Metrics

| Validation Page | Cells | Dot Precision | Dot Recall | Dot F1 | Exact Cell Acc | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Ordinary Printed Document/OPD+1.jpg` | `413` | `0.9990` | `1.0000` | `0.9995` | `0.9976` | `1445 / 1 / 0 / 1032` |
| `Ordinary Printed Document/OPD+2.jpg` | `428` | `1.0000` | `0.9980` | `0.9990` | `0.9953` | `1582 / 0 / 2 / 984` |
| `Ordinary Printed Document/OPD+3.jpg` | `410` | `0.9979` | `1.0000` | `0.9990` | `0.9951` | `1501 / 2 / 0 / 957` |
| `Shaver Yang Fengting/SYF+3.jpg` | `469` | `0.9977` | `1.0000` | `0.9988` | `0.9936` | `1536 / 3 / 0 / 1275` |
| `Shaver Yang Fengting/SYF+4.jpg` | `545` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1767 / 0 / 0 / 1503` |
| `Shaver Yang Fengting/SYF+5.jpg` | `492` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1581 / 0 / 0 / 1371` |

### 4.2 Per-Dot Confusion Matrices (`val = 2,757` cells)

| Dot | TP | FP | FN | TN | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1405` | `0` | `0` | `1352` | `1.0000` | `1.0000` | `1.0000` |
| 2 | `1357` | `0` | `0` | `1400` | `1.0000` | `1.0000` | `1.0000` |
| 3 | `1240` | `1` | `0` | `1516` | `0.9992` | `1.0000` | `0.9996` |
| 4 | `1065` | `0` | `0` | `1692` | `1.0000` | `1.0000` | `1.0000` |
| 5 | `1175` | `4` | `1` | `1577` | `0.9966` | `0.9991` | `0.9979` |
| 6 | `880` | `1` | `1` | `1875` | `0.9989` | `0.9989` | `0.9989` |

### 4.3 Visual Inspection of All 8 Misclassified Cells
Inspected `outputs/audit_baseline/error_cells_montage.png`:
- **6 False Positives** (`#197 OPD+1 R14C8 d5=0.99`, `#902 OPD+3 R5C14 d6=0.97`, `#915 OPD+3 R6C12 d5=1.00`, `#1334 SYF+3 R8C26 d3=0.84`, `#1411 SYF+3 R12C12 d5=0.89`, `#1710 SYF+3 R27C28 d5=1.00`): visual crops show strong overlapping verso bleed-through shadows or local paper bumps near dots 5/6/3.
- **2 False Negatives** (`#428 OPD+2 R3C13 d6=0.35`, `#840 OPD+2 R13C4 d5=0.12`): `#428` dot 6 has very faint embossment relief; `#840` dot 5 is partially masked by a dark horizontal crease/bleed-through band.

---

## 5. Controlled Perturbation Robustness Checks (Validation Split)

*(Note: Synthetic patch perturbations diagnose sensitivity to scale/noise/alignment only; they do **not** establish real-world multi-directional lighting invariance.)*

| Perturbation | Dot Precision | Dot Recall | Dot F1 | Exact Cell Acc | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | --- |
| `clean` | `0.9992` | `0.9997` | `0.9994` | `0.9971` | `9412 / 6 / 2 / 7122` |
| `brightness_-30` | `0.9990` | `0.9993` | `0.9992` | `0.9960` | `9411 / 7 / 5 / 7119` |
| `brightness_-15` | `0.9992` | `0.9997` | `0.9994` | `0.9975` | `9412 / 6 / 2 / 7122` |
| `brightness_+15` | `0.9994` | `0.9949` | `0.9972` | `0.9866` | `9414 / 4 / 36 / 7088` |
| `brightness_+30` | `0.9997` | `0.9378` | `0.9678` | `0.8731` | `9416 / 2 / 443 / 6681` |
| `contrast_0.6` | `0.9997` | `0.9405` | `0.9692` | `0.8741` | `9416 / 2 / 424 / 6700` |
| `contrast_0.8` | `0.9994` | `0.9969` | `0.9982` | `0.9913` | `9414 / 4 / 22 / 7102` |
| `contrast_1.2` | `0.9986` | `0.9997` | `0.9992` | `0.9956` | `9408 / 10 / 2 / 7122` |
| `contrast_1.4` | `0.9983` | `0.9996` | `0.9989` | `0.9946` | `9406 / 12 / 3 / 7121` |
| `gaussian_noise_sigma_5` | `0.9990` | `0.9990` | `0.9990` | `0.9949` | `9411 / 7 / 7 / 7117` |
| `gaussian_noise_sigma_10` | `0.9995` | `0.7979` | `0.8874` | `0.5822` | `9415 / 3 / 1440 / 5684` |
| `gaussian_noise_sigma_20` | `1.0000` | `0.1195` | `0.2134` | `0.0131` | `9418 / 0 / 6273 / 851` |
| `rotate_-3.0deg` | `0.9990` | `0.9994` | `0.9992` | `0.9960` | `9411 / 7 / 4 / 7120` |
| `rotate_-1.5deg` | `0.9992` | `0.9994` | `0.9993` | `0.9964` | `9412 / 6 / 4 / 7120` |
| `rotate_+1.5deg` | `0.9992` | `0.9996` | `0.9994` | `0.9967` | `9412 / 6 / 3 / 7121` |
| `rotate_+3.0deg` | `0.9992` | `0.9996` | `0.9994` | `0.9967` | `9412 / 6 / 3 / 7121` |
| `shift_x_-2px` | `0.9985` | `0.9982` | `0.9983` | `0.9917` | `9407 / 11 / 13 / 7111` |
| `shift_x_+2px` | `0.9990` | `0.9999` | `0.9994` | `0.9971` | `9411 / 7 / 1 / 7123` |
| `shift_y_-2px` | `0.9987` | `0.9983` | `0.9985` | `0.9924` | `9409 / 9 / 12 / 7112` |
| `shift_y_+2px` | `0.9989` | `0.9999` | `0.9994` | `0.9967` | `9410 / 8 / 1 / 7123` |

---

## 6. Limitations & Recommendations

1. **Fragility Under Bright Shifts, Low Contrast & Noise:** Because the baseline CNN takes raw fixed-scale grayscale `(x / 255 - 0.5) / 0.5`, exact cell accuracy drops sharply under `brightness_+30` (`87.31%`), `contrast_0.6` (`87.41%`), and `gaussian_noise_sigma_10/20` (`58.22%` / `1.31%`). Integrating illumination normalization + CLAHE + directional micro-shadow features (`src/braille_cv/`) and intensity/noise augmentations is recommended next.
2. **Oracle Crop Assumption:** Clean `99.71%` accuracy relies on DSBI's ground-truth `(v_lines, h_lines)` coordinates and fixed flatbed-scanner lighting; shift tests (`-2 px`) show minor sensitivity (`99.17%`), and real camera photos with arbitrary lighting angles remain untested.
3. **Test Split Preserved:** `test.txt` (`88` pages) remains completely untouched for final evaluation.
