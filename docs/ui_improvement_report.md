# UI improvement report

Existing APIs (`/predict`, `/tts`, `/metrics`) are unchanged in behaviour; additions are backward compatible (`script` form field defaults to English Grade 1).

## Added
- **Dashboard**: tiles (dot F1, cell F1, character accuracy, CER, WER, exact-page), model status (checkpoint, size, threshold, decoder, epochs), recent recognitions (stored only in the browser's localStorage).
- **Scanner**: drag-and-drop zone, thumbnail preview, Braille language selector (English G1 / G2 experimental / Bharati romanised / Devanagari / raw cells; switching re-decodes instantly via `POST /decode`), error messages for non-images.
- **Results**: Detected cells / Original photo toggle, zoom 100-400 %, confidence legend, low-confidence table, editable text, Copy, Download .txt, offline Read Aloud (existing).
- **Model performance**: precision, recall, F1, missed-dot rate, CER, WER, verso FPR; real training curve (dev F1 and loss per epoch from `logs/<run>/metrics.csv`); detector candidate table; dataset page counts. All values come from `GET /api/performance`, which reads logs/eval files; nothing is hardcoded.
- Fixed the header badge, which read stale first-release numbers (now `logs/eval/dev_current.json`).

## Verified in a real browser (Chrome, http://127.0.0.1:8001)
Page load without console errors; dashboard tiles populated from real files; uploaded `IMG_3160.jpeg` through the file input -> 593 cells / 24 lines in 6.7 s; recent-activity entry saved; switching to Grade 2 re-decoded the text; Original toggle hid boxes; zoom set to 200 %; performance tiles, chart (2 series), candidate table (4 models) and dataset table rendered. Mobile layout was not tested on a device (the sidebar hides below 820 px via CSS).

## Not done
Sidebar scroll-spy highlighting; before/after slider (a toggle is provided instead); photometric multi-image mode.
