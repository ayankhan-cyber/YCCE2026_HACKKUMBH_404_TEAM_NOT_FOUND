# Additional dataset research

Searched (web, July-Dec 2026 snapshot): GitHub, Hugging Face, Kaggle, Roboflow Universe, Mendeley Data, arXiv/CVF papers.
Only metadata and license fields that are publicly visible were read. Nothing behind a login or access control was fetched.

## Already integrated (the project's training data)
| Dataset | Source | Content | License status |
|---|---|---|---|
| Angelina Braille Images Dataset | github.com/IlyaOvodov/AngelinaDataset (Ovodov, ICCVW 2021) | ~240 smartphone photos (double-sided books, handwritten, negatives), cell labels (LabelMe/CSV) | **No licence file upstream**; authors ask for citation |
| DSBI | github.com/yeluo1994/DSBI (Li et al., arXiv:1811.10893) | 114 double-sided scans, recto + verso dots + cells | **No licence file upstream**; citation requested |

Both were already in `data/raw/`. Their missing licence means redistribution terms are unpublished; we use them for research/training and cite the papers (`brailletools/dataset` documents the same situation).

## Newly discovered
| Candidate | Source / licence (verified) | Content | Decision |
|---|---|---|---|
| `brailletools/dataset` sample images | github.com/brailletools/dataset, **BSD-3-Clause** (LICENSE.md present) | 10 real phone photos of embossed English braille pages (single-sided, ~3024x4032) | **Downloaded** to `data/external/brailletools_phone/`. **No labels**, so used only as a qualitative unseen-smartphone check, never for training or any metric |
| Mendeley "Dataset Multi Braille Characters" | data.mendeley.com/datasets/s4pmywvwbc, **CC BY 4.0** (API `data_licence`) | 9,777 jpg single/multi-character crops from scanned books, Roboflow augmentations (3 copies per source) | **Not downloaded**: direct file URLs returned HTTP 403 and access controls are not bypassed. Also crop-level (no pages, no dot coordinates), with heavy augmentation duplicates |
| HF `satwikapaul/braille_dataset_2`, `braille_data3`, `test_braille` | HF card `openrail`; upstream Roboflow "Braille Translator" states **CC BY 4.0** (README.dataset.txt) | Per-letter folders of single-character crops, Roboflow augmentations (`rot`, `dim`) | **Not integrated**: classification crops without dot coordinates; the two licence statements differ (openrail vs CC BY) and need clarifying; augmented near-duplicate copies |
| Roboflow Universe `brailledataset/braille_dataset` and others | CC BY 4.0 shown on the project pages | 948-image detection sets (character boxes) | **Not integrated**: downloads need an account/API key; character boxes, not dot-level; origin of images not verified |
| HF Spaces `snoop2head/braille-detection` | demo Space (code/examples) | not a labelled dataset | Not usable |
| HF `Violet-yo/Chinese-Braille-Dataset-10per-Tone` | text-only parquet; images not released | text | Not usable |

## Conclusion
No additional **dot-annotated, real-photo, double-sided** dataset with a clear open licence exists publicly beyond Angelina and DSBI.
The new CC BY sets are character-level crops, which do not train the page-level dot detector, so none was added to training.
The practical way to improve smartphone generalisation is labelled photos from the team's own phones (see `docs/model_accuracy_report.md`).

## Limitations of this research
Searches are not exhaustive; Kaggle pages could not be checked directly (no Kaggle braille dataset surfaced in searches). No near-duplicate analysis was needed for rejected sets.
