# EVAL_REPORT â€” ED-03 Lighting-Invariant Embossed Braille Recognition

## 1. Track & team
- Track: **ED-03** (HackKumbh 2026) Â· Team: **404 Not Found** Â· Seed: **42** (all runs; extra seed 7 for variance)
- Freeze commit: `5474c26 (tag ed03-freeze; the model, pipeline and evaluation code are frozen there, later commits only touch report text/tooling)` Â· Offline: yes (no network call at run time) Â· Pretrained weights: **none** (DotNet trained from random init, `src/train.py`, logs in `logs/<run>/`)

## 2. Dataset & split hygiene
- Datasets: Angelina Braille Images (phone photos, cell-box labels) + DSBI (double-sided scans, exact recto/verso dot labels).
- Splits fixed up-front by `python -m src.dataset --audit` (seed 42), stored in `data/splits/{train,dev,blind}.json`. Duplicate photographs of one page (label 6-gram overlap) and whole DSBI books stay inside one split.
- **Blind** = Angelina official `uploaded` test pages + 2 held-out DSBI books. Never used for training, early stopping, threshold calibration or model selection (`src.evaluate` refuses the blind split without `--final`; it was run exactly once, after the freeze of all choices).
- Model selection (best epoch, which of the ablation variants ships, the detector peak threshold) uses **dev only** (`logs/<run>/metrics.csv`, `checkpoints/<run>/threshold.json`; the final run is named in `checkpoints/FINAL`).
- Caveats: Angelina labels cells not dots, so Angelina dot ground-truth is derived from boxes with a layout fitted on *train* pages (Â±~0.15 pitch noise). CER references are decoded from the GT masks with the same English Grade-1 table; Angelina books are Russian text, so CER there measures mask-sequence agreement, not English meaning.

## 3. Quantitative results

**Dev split** (pages: 55)

| System | dot P | dot R | dot F1 | cell F1 (IoUâ‰¥0.5 & mask) | CER | verso FPR |
|---|---|---|---|---|---|---|
| **Ours (DotNet + grid + decode)** | 97.8% | 96.1% | 96.9% | 69.2% | 33.0% | 0.26% |
| &nbsp;&nbsp;â†³ angelina only | 96.8% | 96.3% | 96.6% | 56.5% | 47.0% | n/a |
| &nbsp;&nbsp;â†³ dsbi only | 99.5% | 95.7% | 97.5% | 88.6% | 11.3% | 0.26% |
| Baseline: adaptive threshold, raw gray | 52.0% | 77.3% | 62.2% | â€“ | â€“ | â€“ |
| Baseline: Hough circles, raw gray | 56.8% | 7.2% | 12.8% | â€“ | â€“ | â€“ |

**Blind split** (run once, final)

| System | dot P | dot R | dot F1 | cell F1 (IoUâ‰¥0.5 & mask) | CER | verso FPR |
|---|---|---|---|---|---|---|
| **Ours** | 66.4% | 63.2% | 64.8% | 60.8% | 51.3% | 5.91% |
| &nbsp;&nbsp;â†³ angelina only | 41.5% | 36.9% | 39.1% | 33.4% | 69.9% | n/a |
| &nbsp;&nbsp;â†³ dsbi only | 93.9% | 96.6% | 95.2% | 89.0% | 14.4% | 5.91% |

Baselines are scored on the first 25 dev pages at the same preprocessing scale (no flattening). Cell F1 requires IoUâ‰¥0.5 with a labelled cell **and** equal 6-bit mask; CER is micro-averaged Levenshtein over page text (spaces/newlines included).

### Lighting-rotation robustness (dev)

| Condition | dot F1 |
|---|---|
| real photos rotated 0Â° (light direction rotated relative to page) | 98.2% |
| real photos rotated 90Â° (light direction rotated relative to page) | 96.5% |
| real photos rotated 180Â° (light direction rotated relative to page) | 97.2% |
| real photos rotated 270Â° (light direction rotated relative to page) | 97.8% |
| synthetic relight: light from top | 99.7% |
| synthetic relight: light from right | 99.5% |
| synthetic relight: light from bottom | 99.7% |
| synthetic relight: light from left | 99.5% |
| synthetic relight: oblique 30deg | 100.0% |

Max F1 drop across real rotations: **1.8%**; across synthetic light directions: **0.4%**. Synthetic relighting renders GT dots with `src/synth.py` (a physical-ish Lambertian model) and is an *addition* to, not a substitute for, the real-photo numbers.

## 4. Ablations & failure analysis (dev)

| Variant | dot F1 | cell F1 | CER | verso FPR |
|---|---|---|---|---|
| **Final model** (`ab_no_verso_head`: 8-ch features + polarity, dents as negatives) | 96.9% | 69.2% | 33.0% | 0.26% |
| Final model, seed 7 | 97.0% | 70.2% | 32.6% | 0.38% |
| + explicit verso-dent head (`main`, retrained) | 93.4% | 65.9% | 39.6% | 0.21% |
| + explicit verso-dent head, seed 7 | 94.0% | 64.9% | 38.6% | 0.14% |
| Raw gray input in the light frame (no micro-shadow channels; **retrained**) | 95.3% | 66.9% | 37.7% | 0.29% |
| No polarity (|.| features; **retrained**) | 92.2% | 63.0% | 41.6% | 0.22% |
| Final model, no illumination flattening (inference only) | 95.3% | 68.3% | 34.4% | 0.88% |
| Final model, polarity rejection cue off (inference only) | 96.5% | 68.1% | 34.9% | 0.70% |

Seed variance, final model (page-level dev): dot F1 0.9692 / 0.9699 (seed 42 / 7), cell F1 0.6922 / 0.7022.

Seed variance, explicit-verso-head model (page-level dev): dot F1 0.9340 / 0.9397 (seed 42 / 7), cell F1 0.6594 / 0.6492.

### Design iterations (dev, honest history)

Each row is a full retrain; numbers were produced by the pipeline version of that time, so only the rotation columns are comparable across rows. v1 looked best upright but collapsed when the same photos were rotated (i.e. the flashlight came from another side relative to the page) -- the failure that motivated v2-v4.

| Detector version | page dot F1 | real photos rotated 0/90/180/270° (dot F1) | max drop |
|---|---|---|---|
| v1: upright-biased augmentation (±14°, 20% 90° turns) | 98.0% | 99.6% / 87.2% / 29.1% / 84.8% | 70.5% |
| v2: 70% arbitrary-rotation augmentation | 95.8% | 99.0% / 66.7% / 41.9% / 67.1% | 57.1% |
| v3: light-frame rotation, *crop-level* light estimate | 90.2% | 76.0% / 86.0% / 88.4% / 79.3% | 12.3% |
| v4: light-frame rotation, page-level light estimate + sign search | 93.4% | 83.3% / 86.7% / 78.8% / 84.2% | 7.9% |
| v4 + dents as plain negatives = **final** | 96.9% | 98.2% / 96.5% / 97.2% / 97.8% | 1.8% |

### Stress tests (dev photos perturbed, GT transformed with them; dot F1)

| Perturbation | P | R | F1 |
|---|---|---|---|
| clean | 98.2% | 95.5% | 96.9% |
| blur_sigma2 | 97.1% | 97.4% | 97.2% |
| blur_sigma4 | 90.0% | 73.8% | 81.1% |
| dark_x0.25 | 97.0% | 95.7% | 96.4% |
| gradient_light | 98.2% | 95.9% | 97.0% |
| rotate_12deg | 98.9% | 94.1% | 96.4% |
| rotate_90deg | 97.0% | 95.3% | 96.1% |
| curved_page_30px | 98.4% | 95.8% | 97.1% |
| jpeg_q15 | 92.5% | 96.1% | 94.2% |

### Failure analysis
- **Micro-shadow features vs raw gray**: with the page rotated into the light frame, raw gray is only ~1.6 dot-F1 points behind the 8 hand-built channels (see table), so most of the lighting robustness comes from the light-frame canonicalisation (light estimate = micro-shadow gradient statistics), not from the extra channels. Dropping polarity costs more than dropping the raw-gray channels' derivatives.
- **Explicit verso head hurt on dev** (hypothesis, not isolated: dents are unlabeled in Angelina photos, so a head trained mostly from DSBI scans may fire on or suppress real dots there); treating dents as plain negatives gave the best dev score, so that variant ships. Dev verso FPR is ~0.3% either way.
- **Grid, not detection, limits text accuracy**: on dense Angelina pages dot F1 is ~1.0 but cell F1 is low, because line tracking merges/splits lines when perspective makes the line pitch vary strongly over the page (the page quad is rejected when it touches the frame edge, so no rectification happens). DSBI scans (flat) reach the high cell F1 / low CER shown above.
- **Blind generalisation gap**: DSBI blind books behave like dev, but the *official Angelina test photos* (`uploaded`, varied web-sourced phone photos) score far lower than dev Angelina pages. We checked that this is not an image-size/EXIF/scale mismatch (dot pitch 7-18 px, same range as train) and did **not** tune anything on the blind split; the likely cause is the small and homogeneous training photo set (248 pages from a handful of cameras/lighting set-ups). Adding the team's own phone photos (Phase 9) to training is the obvious fix.
- DSBI blind verso FPR is higher than on dev (one blind book has strong back-side relief); an explicit verso head did not fix this on dev, so it was not adopted.


Known failure modes are listed in README â†’ *Known issues* (row-lock errors on sparse lines, Angelina GT noise, page outline fallback on flat scans).

## 5. Hardware & runtime

- Machine: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, Windows 11, GPU: NVIDIA GeForce RTX 5050 Laptop GPU; torch 2.14.1+cu130
- Model: DotNet, 1.18 M params, random init Â· training of the final model: 20 epochs Ã— 150 it Ã— bs 24, 18 min on the GPU above
- Inference: 1.62 s/page end-to-end (dev average, incl. image decode, GPU)

## 6. Reproduce
```
pip install -r requirements.txt
python -m src.dataset --audit            # splits (seed 42)
python -m src.train --seed 42 --run ab_no_verso_head --no-verso-head --epochs 20 --workers 3   # final model, from scratch
echo ab_no_verso_head > checkpoints/FINAL
python -m src.evaluate --calibrate        # dev-only threshold (uses checkpoints/FINAL)
python -m src.evaluate --split dev --full --seed 42
python -m src.evaluate --input <photo.jpg> --seed 42   # single image -> text
```
