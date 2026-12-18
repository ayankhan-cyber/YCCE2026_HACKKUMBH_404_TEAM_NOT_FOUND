# ED-03 Braille Buddy — Custom 6-Dot Braille CNN Baseline

**Branch:** `member-3-model`  
**Dataset:** DSBI (`data/raw/dsbi/DSBI-master/`, book-disjoint `train`/`val` from `train.txt`; `test.txt` untouched)  
**Weight Initialization:** Random Kaiming/Xavier initialization from scratch (zero pretrained OCR weights)

---

## 1. Phase 1 Pre-Training Audit Summary

- **Coordinate Alignment:** Verified visually and numerically that DSBI `v_lines` / `h_lines` lie in the de-skewed image coordinate frame (`deskew_dsbi_image`) and pass directly through dot centers (`0` degenerate cell boxes across all `228` annotation files).
- **Fractional Patch Padding:** Because `v_lines`/`h_lines` bisect dot centers, crops use `pad_x_frac = 0.45` and `pad_y_frac = 0.25` around `(x_left, y_top, x_right, y_bottom)` (with `BORDER_REPLICATE` clamping near edges) resized to `(64, 48)` (`H x W`).
- **Recto vs. Verso & Identical Image Pairs:**
  - `9` training pages and `6` validation pages have identical `+recto.jpg` and `+verso.jpg` SHA-256 hashes because both sides share identical de-skew rotation angles. These are **not** duplicate cell samples—`recto` and `verso` use distinct interleaved `(v_lines, h_lines)` grids.
  - Visually inspected crops confirm **recto** dots are convex embossments (bright-top, dark-bottom), while **verso** dots are concave reverse-side pits (dark-top, bright-bottom) that also appear inside recto cell backgrounds as bleed-through negatives.
  - **Baseline Scope Decision:** The unconditioned raised-dot CNN baseline trains and validates strictly on **recto** cells (`sides=("recto",)`), preventing contradictory convex-vs-concave dot supervision while directly evaluating rejection of verso bleed-through.

---

## 2. Dataset Sample Counts & Class Balance (Recto Only)

| Split | Books | Pages (Non-Empty Recto) | Cells | Per-Dot Positive Counts (`1..6`) | Per-Dot Positive Rates (`1..6`) |
| --- | --- | --- | --- | --- | --- |
| `train` | `Massage` (`3,722`), `Math` (`3,587`) | `19` (`M+2` empty) | `7,309` | `[3552, 3239, 2877, 3093, 4126, 2579]` | `[0.4860, 0.4432, 0.3936, 0.4232, 0.5645, 0.3529]` |
| `val` | `Ordinary Printed Document` (`1,251`), `Shaver Yang Fengting` (`1,506`) | `6` | `2,757` | `[1405, 1357, 1240, 1065, 1176, 881]` | `[0.5096, 0.4922, 0.4498, 0.3863, 0.4266, 0.3196]` |
| `test` | All 7 DSBI books (`test.txt`) | Untouched (`88` pages) | Untouched | Untouched | Untouched |

- **Leakage Checks:** `page_overlap_train_val = 0`, `page_overlap_train_test = 0`, `page_overlap_val_test = 0`, `book_overlap_train_val = ()`.
- **Class Imbalance Handling:** `BCEWithLogitsLoss(pos_weight=...)` computed strictly from `train` positive rates: `[1.0577, 1.2566, 1.5405, 1.3631, 0.7714, 1.8340]`.

---

## 3. Model Architecture (`BrailleCellCNN`)

- **Source:** `src/models/braille_cnn.py` (`339,814` trainable parameters)
- **Input:** Normalized grayscale cell image `(1, 64, 48)` (`(pixel / 255.0 - 0.5) / 0.5`)
- **Feature Extractor:** 4 `Conv2d(3x3, pad=1, bias=False) -> BatchNorm2d -> ReLU` blocks with widths `(32, 64, 128, 128)` and `MaxPool2d(2)` after blocks 1–3 (`64x48 -> 8x6`).
- **Cell-Aligned Pooling:** `AdaptiveAvgPool2d((3, 2))` preserving the 3 vertical rows × 2 horizontal dot columns.
- **Classifier Head:** `Flatten(768) -> Linear(768, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 6)` raw logits (`torch.sigmoid` at inference).

---

## 4. Training Configuration & GPU Usage

- **Seed:** `42` (Python, NumPy, PyTorch, deterministic cuDNN)
- **Optimizer:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `batch_size = 128`
- **Schedule & Early Stopping:** Max `30` epochs, `patience = 8` on validation dot F1; completed `22` epochs in `43.92 s`, best checkpoint at **epoch 14**.
- **Hardware:** `NVIDIA GeForce RTX 5050 Laptop GPU` (`cuda`), peak allocated memory `349.13 MiB`.
- **Artifacts (Gitignored):** `checkpoints/baseline_cnn/best_model.pt`, `checkpoints/baseline_cnn/last_model.pt`, `logs/baseline_cnn/history.json`.

---

## 5. Validation Results (Epoch 14 Best Checkpoint, `threshold = 0.5`)

- **Validation Loss:** `0.00253`
- **Dot-Level Precision:** `0.9992` (`7122 / 7128`)
- **Dot-Level Recall:** `0.9997` (`7122 / 7124`)
- **Dot-Level F1:** `0.9994`
- **Dot-Level Accuracy:** `0.9995`
- **Exact 6-Dot Cell Accuracy:** `0.9971` (`2749 / 2757` cells; `8` misclassified cells total)
- **Dot Confusion Matrix:** `TN = 9,412`, `FP = 6`, `FN = 2`, `TP = 7,122`

| Dot | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1405 | 0 | 0 | 1352 | 1.0000 | 1.0000 | 1.0000 |
| 2 | 1357 | 0 | 0 | 1400 | 1.0000 | 1.0000 | 1.0000 |
| 3 | 1240 | 1 | 0 | 1516 | 0.9992 | 1.0000 | 0.9996 |
| 4 | 1065 | 0 | 0 | 1692 | 1.0000 | 1.0000 | 1.0000 |
| 5 | 1175 | 4 | 1 | 1577 | 0.9966 | 0.9991 | 0.9979 |
| 6 | 880 | 1 | 1 | 1875 | 0.9989 | 0.9989 | 0.9989 |

- **Observed Error Cases:** `6` false-positive dot predictions (`OPD+1` row 14 col 8; `OPD+3` rows 5–6; `SYF+3` rows 8, 12, 27 — predominantly dot 5) and `2` false-negative dot predictions (`OPD+2` row 3 col 13 dot 6; `OPD+2` row 13 col 4 dot 5).

---

## 6. Limitations

1. **No Lighting-Invariance Claim Yet:** DSBI is captured on a flatbed scanner (`HP LaserJet Pro MFP M226dn`) under fixed directional lamp geometry; multi-directional camera lighting and shadow invariance have **not** been tested yet.
2. **Oracle Grid Crops:** Crops rely on ground-truth `(v_lines, h_lines)` coordinates; end-to-end cell/grid localization without ground-truth grids is not yet implemented.
3. **Recto-Only Baseline:** Verso cells have inverted concave polarity and were excluded from unconditioned baseline training.
4. **Small Book-Disjoint Validation Size:** Only `2` training books (`Massage`, `Math`) and `2` validation books (`OPD`, `SYF`, `6` pages) exist in `train.txt`; `test.txt` remains untouched for final evaluation.

---

## 7. Reproduction Commands

```powershell
# Train & evaluate custom baseline CNN on book-disjoint DSBI recto split
.\.venv\Scripts\python.exe scripts\train_baseline_cnn.py --epochs 30 --batch-size 128 --lr 0.001 --patience 8 --seed 42

# Run static compilation & full test suite
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
.\.venv\Scripts\python.exe -W error -m pytest
```
