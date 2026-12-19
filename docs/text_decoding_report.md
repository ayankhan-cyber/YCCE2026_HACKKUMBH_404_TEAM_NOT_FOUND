# Text decoding report

Pipeline: page detect + deskew -> illumination flatten -> DotNet heat-maps -> verso rejection -> grid (skew, line tracking, row lock, column lattice) -> 2x3 cells (mask 0-63, confidence) -> decoder.

## Grid improvements (measured, dev)
1. **Row lock**: the densest 3-row window per line fixes the row lattice; the page-wide line lattice only resolves ambiguous sparse lines. DSBI cell F1 88.6 -> 93.4 %.
2. **Adaptive line tracking**: strip width 30/20/14/10 pitches, widest strip whose lines stay clean (line purity). Merged lines (5-8 text lines in one) are fixed on tilted/dense pages. Overall CER 26.8 -> 20.8 % (20.8 -> 21.4 % after the stricter decoder below).

## Decoders (UI selector, `src/decode.py`)
| Mode | Notes |
|---|---|
| English Grade 1 | default; scores in the reports |
| English Grade 2 (experimental) | pure Python, offline; wordsigns, strong/lower groupsigns, 2-cell contractions (-tion/-ment/-ful/-ound...). Liblouis is not installable here (no wheel for this Python; a guessed-package install was blocked). Not scored on dev (dev data is Russian/Chinese braille); checked on unit tests and visually on real English phone photos |
| Indian languages (Bharati) romanised / Devanagari | Hindi/Marathi/Sanskrit consonants, vowels, matras, virama, anusvara, visarga. Tamil/Malayalam letter tables not included |
| Raw braille cells | lossless |
Unknown cells are shown as their braille glyph, never replaced by a guess. Capital/number indicators handled in Grade 1.

## Uncertain characters
Each cell carries a confidence (min over slots, discounted by lattice residual). The UI shows high/medium/low, lists low-confidence cells in a table, and the text is editable for teacher verification.

## Known remaining errors
Cell boxes offset by up to half a cell on dense perspective pages; DSBI/Angelina are not English, so English-decoded dev text is a transliteration (CER is computed against the same transliteration of ground-truth masks). Word boundaries come from empty cells; paragraph breaks are line breaks only.
