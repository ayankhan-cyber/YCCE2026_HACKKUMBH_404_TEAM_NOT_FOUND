# Accuracy update (dev split only; blind split untouched)

> **Correction (stricter decoding):** unknown dot patterns used to decode to a shared placeholder, so two *different* wrong
> cells compared equal. They now decode to their own braille glyph. Re-measured on dev with the same checkpoint:
> overall CER **21.4%** (was reported 20.8%), WER 31.8%, Angelina CER 30.1%, DSBI CER 8.0%. Tables below that say 20.8% /
> 29.4% / 7.6% are the pre-correction values; `logs/eval/dev_final_strict_decode.json` is the current measurement.

All numbers: `python -m src.evaluate --split dev` (seed 42, 55 pages = 36 Angelina photos + 19 DSBI scans), JSON in `logs/eval/`.
Final checkpoint: `checkpoints/FINAL` = `ab_no_verso_head` (selected on dev overall CER).

## Before / after (final checkpoint, grid changes only)
| Dev metric | Before (frozen grid) | After |
|---|---|---|
| Overall CER | 33.0% | **20.8%** |
| Overall WER | 36.0% (new metric, new grid v1) | **31.4%** |
| Overall character accuracy (1-CER) | 67.0% | **79.2%** |
| Overall cell exact F1 | 69.2% | **83.0%** |
| Exact-page accuracy | 0% | 0% |
| Dot F1 | 96.9% | 96.9% (unchanged: detector not retrained) |
| Verso false-positive rate | 0.26% | 0.26% |
| DSBI CER / WER | 11.3% / n.a. | **7.6% / 16.9%** |
| Angelina CER / WER | n.a. | **29.4% / 45.1%** |

Changes (both in `src/grid.py`): (1) per-line row lock = densest 3-row window, page lattice only for ambiguous lines
(fixed whole-line row shifts on DSBI); (2) adaptive line-tracking strip width chosen by line purity (fixed several text
lines being merged into one on tilted / dense Angelina pages). `src/evaluate.py` gained WER, char accuracy, exact-page.

## Detector candidates (dev, same grid)
| Checkpoint | Overall CER | WER | Angelina CER | DSBI CER | DSBI WER | Dot F1 | Verso FPR |
|---|---|---|---|---|---|---|---|
| `ab_no_verso_head` (**FINAL**) | **20.8%** | 31.4% | **29.4%** | 7.6% | 16.9% | 96.9% | 0.26% |
| `dsbi_focus` (DSBI sampled 3x, thr 0.3) | 21.5% | **29.6%** | 33.3% | **3.4%** | **7.3%** | **97.2%** | **0.08%** |
| `balanced` (equal sampling) | 21.6% | 31.2% | 30.9% | 7.3% | 13.7% | 97.2% | 1.9% |

`dsbi_focus` is the better choice when the input is DSBI-style scans (`python -m src.evaluate --ckpt checkpoints/dsbi_focus/best.pt`);
it is not the default because it is worse on Angelina photos and not better on overall CER.

## Remaining errors (honest)
- No page is decoded perfectly: exact-page accuracy is 0%. 100% accuracy is not supported by any measurement.
- Dense, perspective-distorted Angelina pages: cell boxes are offset by up to half a cell even with perfect dots.
- `IMG_20190715_123542` (detector failure: 14 of 543 true dots found) and the `62143454...` page (353 false dots).
- Angelina labels are derived from cell boxes, so Angelina numbers carry label noise.
- Stock images with strong perspective / large domed dots (alphabet chart, close-ups) are outside the training domain:
  the model finds few or no dots on them. They have no labels and were NOT trained on or scored.
