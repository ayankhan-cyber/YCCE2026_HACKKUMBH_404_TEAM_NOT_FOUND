# ED-03 — Lighting-Invariant Embossed Braille Recognition (HackKumbh 2026, Team 404 Not Found)

Reads white-on-white embossed Braille from one smartphone photo of a double-sided page,
under arbitrary flashlight direction, and outputs English text + audio for teacher verification.

**Status: Phase 0 (setup & data audit) complete.** Later phases are added incrementally.

## Hard-rule compliance (so far)
- No pretrained Braille OCR weights / third-party Braille OCR APIs. The detector will be trained **from random init** (Phase 3); scripts, logs, curves and checkpoints are committed.
- Splits are fixed up front in `data/splits/*.json` (seed 42); the **blind** split is never used for training, thresholds or model selection.
- Seeds: `src.utils.set_seed` (python, numpy, torch), default 42.
- Fully offline at run time.

## Setup
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Windows (use .venv/bin/pip on Linux/macOS)
```
Place the raw datasets (not committed, ~600 MB) at:
```
data/raw/angelina/AngelinaDataset/   # https://github.com/IlyaOvodov/AngelinaDataset
data/raw/dsbi/DSBI-master/           # https://github.com/yeluo1994/DSBI
```

## Phase 0 — data audit
```
python -m src.dataset --audit      # builds data/processed/annotations.json + data/splits/*.json, prints stats
python -m pytest -q tests          # split-hygiene tests
```

### Unified annotation format
One record per page: `cells: [{bbox:[x0,y0,x1,y1] px, mask: 0..63, dots: [[x,y]]|null}]`, optional `verso_cells`
(DSBI), source/group/split metadata. Mask bit *i* = Braille dot *i+1* (dots 1–3 left column, 4–6 right).

### Data findings that shape the design
| Finding | Handling |
|---|---|
| DSBI dot order was undocumented in the README | Verified empirically on image pixels: column-major (standard numbering) |
| `DSBI/Massage - Copy` is byte-identical to `Massage` | Excluded (would leak across splits) |
| 4 DSBI pages have an **empty recto annotation**, 4 more an empty verso annotation | Empty recto pages excluded (unlabeled ≠ blank); empty verso = "unknown" |
| Angelina has the same page photographed with different cameras | Duplicate clusters (label 6-gram overlap) are kept within one split |
| DSBI verso labels live in the mirrored verso image frame | Registered to the recto frame in Phase 4 |
| DSBI images are flatbed scans, Angelina are phone photos | Both used; scans give verso supervision, photos give realism. Real micro-shadow photos from the team's own phone are added in Phase 9 |

### Splits (seed 42)
| split | pages | composition |
|---|---|---|
| train | 311 | Angelina books/handwritten (204) + not_braille negatives (44) + DSBI Massage, Math, Shaver, Ordinary (63) |
| dev | 55 | Angelina books/handwritten (36) + DSBI "Ninth Grade Chinese Book 1" (19) |
| blind | 78 | Angelina official `uploaded` test (50) + DSBI "Fundamentals of Massage" (19) + "Ninth Grade Chinese Book 2" (9) |

DSBI is split **by book** (cross-book generalisation, no same-book leakage).
