# Dataset quality audit

Run: `python outputs/leak.py`-style audit (hash + group overlap), splits in `data/splits/*.json`, annotations in `data/processed/annotations.json` (444 pages).

## Split composition (pages)
| Split | Pages | Angelina | DSBI | Source groups |
|---|---|---|---|---|
| train | 311 | 248 | 63 | 15 |
| dev | 55 | 36 | 19 | 10 |
| blind | 78 | 50 | 28 | 3 (held-out sources) |

## Findings
1. **Blind is source-disjoint.** train/blind and dev/blind share 0 source groups (blind = Angelina official `uploaded/test2` pages + 2 held-out DSBI books).
2. **Dev is page-split inside the same books as train.** 9 of dev's 10 source groups also appear in train. Pages are distinct (no duplicates) but share paper, camera and lighting.
   **Consequence: dev numbers are optimistic for unseen books.** The blind result (measured once on the first release) is the honest generalisation estimate; see `EVAL_REPORT.md`.
3. **No near-duplicate pages across splits**: 0 cross-split pairs under a 32x32 blurred difference hash (Hamming <= 60/1024). (A first 9x8 hash gave 454 false pairs because text pages look alike at that size; discarded as too coarse.)
4. **Angelina dot labels are derived from cell boxes** (layout fitted on train), so Angelina dot/cell metrics contain label noise. DSBI labels are exact dots.
5. **Class balance**: dots are ~1-2% of pixels (centre-heat-map loss with positive weighting is used); negatives include 44 non-braille Angelina photos and verso dents (dents are trained as plain negatives).
6. **External phone photos** (`data/external/brailletools_phone/`) are unlabeled, outside all splits and never trained on.

## Not done / not possible
Re-splitting dev by book would need retraining all candidates; recommended for the next iteration. Correcting labels was not attempted (no independent ground truth).
