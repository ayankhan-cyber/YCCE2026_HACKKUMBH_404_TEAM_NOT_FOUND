# Model accuracy report (dev split unless stated)

Reproduce: `python -m src.evaluate --split dev --out logs/eval/dev_current.json` (seed 42; the blind split needs `--final` and was run once on the first release, never for selection).

## Before / after (final checkpoint `ab_no_verso_head`, same detector weights)
| Metric (dev, 55 pages) | First release | Current |
|---|---|---|
| Dot precision / recall / F1 | 97.8 / 96.1 / 96.9 % | same (detector unchanged) |
| Missed-dot rate | 3.9 % | 3.9 % |
| Cell exact F1 | 69.2 % | **83.0 %** |
| CER (strict decoding) | 33.0 % | **21.4 %** |
| Character accuracy (1-CER) | 67.0 % | **78.6 %** |
| WER | not measured | **31.8 %** |
| Exact-page accuracy | 0 % | 0 % |
| Verso false-positive rate | 0.26 % | 0.26 % |
| DSBI only: CER / WER | 11.3 % / n.a. | 8.0 % / 17.4 % |
| Angelina only: CER / WER | n.a. | 30.1 % / 45.6 % |

Grid fixes (src/grid.py): window-based row lock; adaptive line-tracking strip width. Decoder: unknown cells no longer share one placeholder (stricter, honest CER).

## Detector experiments (dev, same grid; logs/eval/*.json)
| Checkpoint | Overall CER | WER | Angelina CER | DSBI CER | Dot F1 | Verso FPR |
|---|---|---|---|---|---|---|
| `ab_no_verso_head` (**final**, selected on dev CER) | 21.4 % | 31.8 % | 30.1 % | 8.0 % | 96.9 % | 0.26 % |
| `dsbi_focus` (DSBI sampled 3x, thr 0.3) | 21.5 % | 29.6 % | 33.3 % | 3.4 % | 97.2 % | 0.08 % |
| `balanced` (equal sampling) | 21.6 % | 31.2 % | 30.9 % | 7.3 % | 97.2 % | 1.9 % |
Earlier ablations (raw gray, no polarity, verso head, rotation variants) are in `EVAL_REPORT.md`.
Training: `python -m src.train --seed 42 --run <name> --no-verso-head [--dsbi-weight W] --epochs 30 --workers 3` (RTX 5050 Laptop GPU, ~1 min/epoch). Checkpoints, per-epoch CSV logs, thresholds in `checkpoints/<run>/`, `logs/<run>/`.

## Honest limits
- 100 % accuracy is not supported: exact-page accuracy is 0 %.
- Dev is optimistic for unseen books (see dataset audit); blind (first release, frozen pipeline): dot F1 64.8 %, CER 51.3 %, official Angelina test photos dot F1 39.1 %.
- No new labelled dataset was found, so no new supervised data was added. Retraining with more of the same data only moved DSBI vs Angelina trade-offs.
- Images with strong perspective, large domed dots or very low resolution (stock photos) are outside the training domain (few or no dots found).
