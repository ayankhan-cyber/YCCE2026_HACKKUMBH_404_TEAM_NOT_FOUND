# Lighting robustness report

Method: micro-shadow features in a *light frame* (page rotated so the estimated light axis points +x; both light signs tried), 8-channel input (relief/polarity), page-level illumination flattening. No pretrained models.

## Measured (dev, dot F1; `logs/eval/dev_ab_no_verso_head.json`, `logs/stress_dev.json`)
| Condition | Dot F1 |
|---|---|
| Real photos rotated 0 / 90 / 180 / 270 deg | 98.2 / 96.5 / 97.2 / 97.8 % |
| Synthetic relight: top / right / bottom / left / oblique 30 deg | 99.7 / 99.5 / 99.7 / 99.5 / 99.96 % |
| Clean | 96.9 % |
| Blur sigma 2 / 4 | 97.2 / 81.1 % |
| Darkened x0.25 | 96.4 % |
| Gradient lighting | 97.0 % |
| Rotated 12 deg / 90 deg | 96.4 / 96.1 % |
| Curved page (30 px) | 97.1 % |
| JPEG quality 15 | 94.3 % |

Synthetic relight scores are higher than clean because the relight is applied to already-clean scans; treat them as a sanity check, not a real-world estimate.

## Not measured
- No labelled real photos under controlled flashlight directions exist in the data; multi-image photometric stereo was not implemented (optional in the brief).
- Unseen real phone photos (`data/external/brailletools_phone/`, 10 English pages, no labels): dots and cells are found on all 10 (417-1172 cells, 20-56 lines), but with no ground truth no accuracy figure is claimed. Several are decoded to readable words with the Grade-2 option (e.g. "instead of needing to precode them in").
- Strong perspective / stock images: poor (few or zero dots).
