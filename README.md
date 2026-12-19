# ED-03 — Lighting-Invariant Embossed Braille Recognition (HackKumbh 2026, Team 404 Not Found)

Reads white-on-white embossed Braille from one smartphone photo of a double-sided page,
under arbitrary flashlight direction, and outputs English text + audio for teacher verification.

**Status: all phases (0-9) implemented.** Numbers live in [EVAL_REPORT.md](EVAL_REPORT.md) (generated from `logs/`).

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


## Results at a glance (dev split; details, ablations and the one-shot blind run in [EVAL_REPORT.md](EVAL_REPORT.md))
| | dot F1 | cell F1 (IoU>=0.5 + exact mask) | CER | recto/verso FPR |
|---|---|---|---|---|
| dev (55 pages: 36 Angelina photos + 19 DSBI scans) | 96.9% | 83.0% | 21.4% | 0.26% |
| dev, DSBI scans only | 97.5% | 94.0% | 8.0% | 0.26% |
| dev, Angelina photos only | 96.6% | 76.2% | 30.1% | n/a |
| blind (78 pages; **frozen first-release pipeline, measured once before the grid updates below**) | 64.8% | 60.8% | 51.3% | 5.9% |
| blind, DSBI books only | 95.2% | 89.0% | 14.4% | 5.9% |
| blind, official Angelina test photos only | 39.1% | 33.4% | 69.9% | n/a |

Grid updates since the blind run (window-based row lock, adaptive line tracking) were selected on dev only; see [ACCURACY_UPDATE.md](ACCURACY_UPDATE.md) for before/after on every metric. The blind split was not re-run.

Lighting robustness (dev, real photos rotated 0/90/180/270 deg): dot F1 98.2 / 96.5 / 97.2 / 97.8 %. Baselines on raw gray: adaptive threshold 62.2%, Hough circles 12.8% dot F1.
**Honest summary**: dot detection is strong and light-direction-robust on dev; text accuracy is limited by grid reconstruction on dense, perspective-distorted pages, and generalisation to the official Angelina test photos is poor (see failure analysis). Train on the team's own phone photos (Phase 9) to close that gap.

## Braille language (decoder)
The UI has a **Braille language** selector: English Grade 1, Indian languages (Bharati Braille, romanised or Devanagari), or raw braille cells. Switching it re-decodes the detected cells instantly. Bharati uses the standard cell set for Hindi/Marathi/Sanskrit consonants, vowels, matras and virama; Tamil/Malayalam/etc. share the cells but need their own letter tables (not included). Unknown cells are shown as the braille glyph, never hidden.

## Streamlit app and Gemini assistant (optional)

```powershell
.venv\Scripts\python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```
`streamlit_app.py` runs the same trained pipeline (upload, processing stages, detected cells, editable text, audio) plus an Assistant tab.
The assistant explains results and answers Braille questions. It never reads the photo and never replaces recognition; it receives
only the decoded text and a numeric summary. To enable Gemini copy `.env.example` to `.env` (git-ignored) and set `GEMINI_API_KEY`.
Without a key, or when Gemini is rate-limited or offline, a local rule-based explanation is shown instead.

## Quick start (offline after the first install)
```
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt     # Linux/macOS: .venv/bin/pip
python run_app.py                                                           # teacher UI -> http://127.0.0.1:8000
python -m src.pipeline photo.jpg --overlay out.jpg                          # CLI: photo -> text
python -m src.evaluate --input photo.jpg --seed 42                          # same, via the evaluation entry point
```
Everything (model, datasets, TTS) is local. `checkpoints/main/best.pt` is the committed from-scratch detector.

## Method (one paragraph per stage)
| Stage | File | Idea |
|---|---|---|
| Preprocess | `src/preprocess.py` | largest-quadrilateral page detection + perspective deskew (graceful full-frame fallback, flagged), dot-pitch estimate by autocorrelation -> fixed scale (10 px pitch), large-kernel background division + CLAHE |
| Micro-shadow | `src/shadow.py` | light azimuth from doubled-angle gradient statistics (axis is reliable, sign from dipole skew is not); 8 channels in the *light frame*: gray, DoG x2, light-aligned gradients, matched dipole pair, relief map (leaky integral of shading along the light axis; raised = +, dent = -), local-contrast-normalised |
| Light-frame canonicalisation | `src/pipeline.py` (`Detector`), `src/dotdata.py` | the page is **rotated so the light axis points along +x** before the CNN sees it, both in training (page-level light estimate carried through each augmentation) and at inference; both light signs are tried and the more confident hypothesis wins. This is what makes real photos lit from other directions work (see the design-iteration table in EVAL_REPORT: without it, rotated real photos collapse) |
| Detector | `src/model.py`, `src/train.py` | 1.2 M-param U-Net-lite, **random init**, CenterNet-style stride-2 heat-maps (recto dots, optional explicit verso-dent class, sub-pixel offsets); focal loss; augmentation in `src/augment.py` (rotation, perspective, bow, lighting gradients, synthetic relit pages from `src/synth.py` mixed with real photos). The shipped checkpoint (`checkpoints/FINAL` -> `ab_no_verso_head`) was **selected on dev**: dents are plain negatives (no explicit verso head) -- the explicit-head variant scored lower on dev, see ablations |
| Verso rejection | `src/verso.py` | cues: (a) detector never fires on dents because they are trained as negatives, (b) optional verso head, (c) page-relative relief polarity. Metric: recto-verso false-positive rate on DSBI dev pages |
| Grid | `src/grid.py` | skew search, strip-wise line tracking (follows bowed lines), dot-row phase baseline + local running-median refinement, page-wide row-lattice snapping, per-line column lattice with pitch/phase least squares and drift removal -> 2x3 cells, 6-bit masks, confidence = dot scores x absent-slot heat evidence x lattice residual |
| Decode | `src/decode.py` | mask -> U+2800+mask -> English (Liblouis `en-us-g1.ctb` if importable, else built-in Grade-1 table with capital/number indicators) |
| Audio | `src/audio.py` | offline pyttsx3 (SAPI5 / espeak), WAV for the web player |
| UI | `app/` | FastAPI + plain HTML/JS, large high-contrast layout, confidence-coloured overlay, editable text, low-confidence list that jumps to the cell |

## Reproduce training / evaluation
```
python -m src.dataset --audit
./run_ablations.sh      # main + 3 ablations + 2nd seed (sequential; ~2 h on one consumer GPU)
./run_extra.sh          # 2nd seed of the dev-selected final model
./run_eval.sh           # dev calibration + evaluation of every run + stress tests (FORCE=1 to redo)
python -m src.evaluate --split blind --final --out logs/eval/blind_main.json   # ONCE, at the very end
python -m src.report --sha <freeze-commit>                                      # -> EVAL_REPORT.md
python -m pytest -q tests
```
Training logs: `logs/<run>/metrics.csv`, `loss_curve.png`, `train.log`, `config.json`; checkpoints in `checkpoints/<run>/{best,last}.pt`.

## Known issues
- On sparse lines (titles, few dots) the top/bottom dot-row ambiguity is resolved from the page-wide line lattice (needs >=3 unambiguous lines); otherwise the densest 3-row window is used and a sparse line can shift by one row.
- Angelina dot-level ground truth is derived from cell boxes (layout fitted on train), so Angelina dot/cell numbers carry label noise; DSBI numbers are exact.
- Page orientation: `auto_orient` (UI default) tries 0/90/180/270 deg using lattice fit and English letter statistics; it is not used in the benchmark numbers.
- Grade-2 (contracted) Braille is not decoded unless Liblouis is installed and configured; Grade-1 only is evaluated.
- Real micro-shadow photos from the team's phone (Phase 9) should be added in `data/raw/own/`; run `python -m src.pipeline <photo>` to check them.
