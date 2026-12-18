# ED-03 Braille Buddy — Dataset Handoff & Structural Audit

**Audit Date:** 2026-12-18  
**Branch:** `member-3-model`  
**Repository:** `C:\Users\Dell\YCCE2026_HACKKUMBH_404_TEAM_NOT_FOUND`

---

## 1. Dataset Availability Summary

| Dataset | Status | Exact Local Path | Archive / Folder Size |
| --- | --- | --- | --- |
| DSBI Dataset | **EXTRACTED & AUDITED** | `data/raw/dsbi/DSBI-master/` (source: `C:\Users\Dell\Downloads\DSBI-master.zip`) | Archive: `383,739,376` bytes (`365.96 MiB`)<br>Extracted: `385,989,999` bytes (`368.11 MiB`) |
| Angelina Braille Images Dataset | **NOT FOUND** | N/A | N/A |

---

## 2. DSBI Dataset Extraction & Integrity Audit

### 2.1 Archive Safety Checks (`C:\Users\Dell\Downloads\DSBI-master.zip`)
- **Existence & Size:** Verified (`383,739,376` bytes compressed; `385,989,999` bytes uncompressed across `586` zip entries: `576` files + `10` directory entries).
- **Security Checks:** `0` path-traversal (`..`) or absolute-path entries, `0` symlinks, `0` executable/script files (`.exe`, `.bat`, `.ps1`, `.sh`, `.dll`, etc.).
- **CRC Check:** `zipfile.ZipFile.testzip()` passed with zero corrupted entries.
- **Extraction:** Extracted intact without overwriting or modifying source files into `data/raw/dsbi/DSBI-master/`.

### 2.2 Directory Structure
```text
data/raw/dsbi/DSBI-master/
├── README.md
├── train.txt                                      (26 training page paths)
├── test.txt                                       (88 test page paths)
├── figures/
│   └── Braille dots arrangement within one Braille cell.jpg
└── data/
    ├── Fundamentals of Massage/                   (100 files: 20 pages)
    ├── Massage/                                   (102 files: 20 pages + M+7-盲文.txt, M+9-盲文.txt)
    ├── Math/                                      (160 files: 32 pages)
    ├── Ordinary Printed Document/                 (30 files: 6 pages)
    ├── Shaver Yang Fengting/                      (30 files: 6 pages)
    ├── The Second Volume of Ninth Grade Chinese Book 1/  (100 files: 20 pages)
    └── The Second Volume of Ninth Grade Chinese Book 2/  (50 files: 10 pages)
```

### 2.3 Measured File & Image Counts
- **Total Files:** `576` (`343` `.jpg`, `232` `.txt`, `1` `README.md`)
- **Image Breakdown (`343` RGB JPEGs):**
  - `114` original scanned page images (`<Book>/<Prefix>+<Page>.jpg`)
  - `114` de-skewed recto images (`*+recto.jpg`)
  - `114` de-skewed verso images (`*+verso.jpg`)
  - `1` diagram image (`figures/Braille dots arrangement within one Braille cell.jpg`, `222x225`)
- **Dimensions & Color Mode:**
  - All `343` images are `RGB`.
  - Original scanned pages (`114`) and zero-skew rotated images share `(1700, 2338)` (`123` files); rotated/de-skewed page images span `(1694, 2332)` through `(1764, 2384)` due to affine rotation bounds.
- **Corrupt / Unreadable Images:** `0` (all `343` images passed `PIL.Image.verify()` and `cv2.imread()`).
- **Duplicates:**
  - Duplicate filenames: `0`
  - Cross-page duplicate image hashes: `0`
  - Within-page identical SHA-256 pairs (`*+recto.jpg` == `*+verso.jpg`): `90` pairs (`87` with identical recto/verso skew angles; `3` with matching output bytes despite angle difference/empty side).

### 2.4 Annotation Format, Splits & Raised-Verso Labels
- **Pairing:** `114/114` `+recto.jpg` and `114/114` `+verso.jpg` have matching `.txt` files (`0` missing). All `228` annotation files passed strict format and parity checks (`0` parse errors).
- **Annotation Schema (`*+recto.txt`, `*+verso.txt`):**
  - Line 1: Skew angle (degrees, float; `+` clockwise, `-` anticlockwise).
  - Line 2: Space-separated x-coordinates of vertical dot-column grid lines (even count).
  - Line 3: Space-separated y-coordinates of horizontal dot-row grid lines (multiple of 3).
  - Lines 4+: `row_idx col_idx d1 d2 d3 d4 d5 d6` (`1`-indexed cell row/col + 6 binary dot indicators `0`/`1`).
- **Double-Sided & Raised-Verso Availability:** **Available.**
  - **Recto (`*+recto.txt`):** `110` non-empty (`45,725` cells, `122,117` active dots); `4` empty (`FM+14`, `M+2`, `SVNGCB1+2`, `SVNGCB2+2`).
  - **Verso (`*+verso.txt`):** `110` non-empty (`45,718` cells, `122,120` active dots); `4` empty (`FM+13`, `M+1`, `SVNGCB1+1`, `SVNGCB2+1`).
- **Auxiliary Files:** `data/Massage/M+7-盲文.txt` (`26` lines) and `data/Massage/M+9-盲文.txt` (`27` lines) contain Braille ASCII text.
- **Splits (`train.txt` / `test.txt`):**
  - `train.txt`: `26` pages (`Massage`: 10, `Math`: 10, `Ordinary Printed Document`: 3, `Shaver Yang Fengting`: 3).
  - `test.txt`: `88` pages (`Fundamentals of Massage`: 20, `Massage`: 10, `Math`: 22, `Ordinary Printed Document`: 3, `Shaver Yang Fengting`: 3, `Chinese Book 1`: 20, `Chinese Book 2`: 10).
  - Validation split: **Not provided** (must be carved out from `train.txt` at page/book level without data leakage).
  - *(Note: `DSBI-master/README.md` contains minor documentation discrepancies—listing `20` test pages for `Chinese Book 2` instead of the `10` actual files present, and summarizing `4` verso-dot pages whereas `110` `+verso.txt` files actually contain verso cell annotations and `4` are empty.)*

---

## 3. Angelina Braille Images Dataset Audit

- **Status:** **NOT FOUND** locally (checked workspace `data/`, `Downloads`, `Desktop`, `Documents`, `OneDrive`, and `BRAILLE BUDDY`).
- Image counts, folder structure, annotation schemas, and integrity remain unverified until transferred from teammates into `data/raw/angelina/`.

---

## 4. Repository & `.gitignore` Status

- Prepared directories: `data/raw/`, `data/interim/`, `data/processed/`.
- Verified via `git check-ignore -v`: `data/`, `data/raw/dsbi/`, `data/interim/`, and `data/processed/` are completely ignored by Git.
- Branch remains `member-3-model`; original files and source code untouched; no commits or pushes made.

---

## 5. Decoder, Loader & Split Verification (`src/dsbi/`)

- **Annotation Decoder (`src/dsbi/decoder.py`):**
  - Parses skew angle, even-count `v_lines`, multiple-of-3 `h_lines`, and 1-indexed `(row, col, d1..d6)` cell records without mutating original values.
  - Verified 6-dot order against `figures/Braille dots arrangement within one Braille cell.jpg` and `M+7-盲文.txt`: `dots[0..2]` = left column top-to-bottom (`1, 2, 3`), `dots[3..5]` = right column top-to-bottom (`4, 5, 6`).
  - Verified `deskew_dsbi_image` (`cv2.getRotationMatrix2D(center, +skew_angle_deg, 1.0)` with C-style integer canvas truncation) aligns original scans to the de-skewed annotation frame (`FM+1.jpg` -> `(2361, 1732)`, MAE `0.76` vs `FM+1+recto.jpg`).
  - Four upstream annotation files contain non-increasing line pairs (`FM+15+recto.txt`, `FM+16+recto.txt`, `SVNGCB2+1+recto.txt`, `FM+14+verso.txt`); decoder preserves original values and records warnings when `strict_monotonic=False`, or raises `DSBIAnnotationError(file:line)` when `strict_monotonic=True`.
- **Dataset & DataLoader (`src/dsbi/dataset.py`):**
  - `DSBIDataset` yields `{"image", "annotation", "side", "metadata"}` for recto and verso samples, supporting `"original"`, `"deskewed"`, and `"original_deskewed"` image modes and configurable transforms.
- **Leakage-Safe Splits (`src/dsbi/splits.py`):**
  - Default `book_disjoint` split (seed `42`, `val_fraction=0.2`): `train_pages=20` (`Massage`, `Math`), `val_pages=6` (`Ordinary Printed Document`, `Shaver Yang Fengting`), `test_pages=88` (all 7 books).
  - Zero page-level leakage across `train`/`val`/`test`, zero `train`/`val` book overlap, and explicit reporting of upstream `train.txt` vs `test.txt` 4-book overlap.
- **Debug Visualization (`src/dsbi/visualization.py`):**
  - `visualize_dsbi_sample` overlays cell grid lines and active dots with distinct recto (green) vs. verso (magenta/orange) styling; sample outputs verified in gitignored `outputs/dsbi_debug/`.

---

## 6. Missing Requirements & Recommended Next Action

1. **Missing Dataset:** Obtain **Angelina Braille Images Dataset** from teammates and extract into `data/raw/angelina/`.
2. **Next Step (Upon Approval):** Design dot-cell cropping / patch extraction and multi-directional lighting / micro-shadow feature experiments using `src/braille_cv/` and `src/dsbi/`.
