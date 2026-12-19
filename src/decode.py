"""Phase 5 -- bitmask (0..63) -> Unicode Braille -> English.

Bit i of the mask is dot i+1, so ``chr(0x2800 + mask)`` is the Unicode Braille cell directly.
Liblouis (``louis``) is used when importable (Grade 1: en-us-g1.ctb); otherwise a pure-Python
Grade-1 (uncontracted) decoder with capital / number indicators is used. Both paths run offline.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

CAPITAL, NUMBER = 32, 60  # dot 6 ; dots 3456
_LETTERS = {1: "a", 3: "b", 9: "c", 25: "d", 17: "e", 11: "f", 27: "g", 19: "h", 10: "i", 26: "j",
            5: "k", 7: "l", 13: "m", 29: "n", 21: "o", 15: "p", 31: "q", 23: "r", 14: "s", 30: "t",
            37: "u", 39: "v", 58: "w", 45: "x", 61: "y", 53: "z"}
_DIGITS = {1: "1", 3: "2", 9: "3", 25: "4", 17: "5", 11: "6", 27: "7", 19: "8", 10: "9", 26: "0"}
_PUNCT = {2: ",", 6: ";", 18: ":", 50: ".", 22: "!", 38: "?", 36: "-", 4: "'", 52: '"', 54: ")", 35: "/", 44: "*"}


def to_unicode(mask: int) -> str:
    """0..63 -> U+2800 + mask."""
    return chr(0x2800 + (int(mask) & 63))


def _lookup_decode(masks: list[int | None]) -> str:
    """Grade-1 decode of one line. ``None`` = empty cell (space)."""
    out: list[str] = []
    cap = capword = num = False
    prev_cap = False
    for m in masks:
        if m is None or m == 0:
            out.append(" ")
            cap = capword = num = prev_cap = False
            continue
        if m == CAPITAL:
            if prev_cap:
                capword = True
            cap, prev_cap = True, True
            continue
        prev_cap = False
        if m == NUMBER:
            num = True
            continue
        if num and m in _DIGITS:
            out.append(_DIGITS[m])
            continue
        if m in _LETTERS:
            num = False
            ch = _LETTERS[m]
            out.append(ch.upper() if (cap or capword) else ch)
            cap = False
            continue
        num = False
        out.append(_PUNCT.get(m, to_unicode(m)))  # unknown -> the braille cell itself (lossless)
    return "".join(out)


_louis = None
try:  # optional
    import louis as _louis  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    _louis = None


def backend() -> str:
    """Name of the active decoder ('liblouis' or 'lookup')."""
    return "liblouis" if _louis is not None else "lookup"


def decode_line(masks: list[int | None]) -> str:
    """Decode one text line (``None`` entries are spaces)."""
    if _louis is not None:
        try:
            uni = "".join(" " if (m is None or m == 0) else to_unicode(m) for m in masks)
            return _louis.backTranslateString(["en-us-g1.ctb"], uni)
        except Exception as e:  # tables missing etc.
            log.warning("liblouis failed (%s); using lookup fallback", e)
    return _lookup_decode(masks)


# ---------------------------------------------------------------------------------------------- Bharati (Indian)
# Bharati Braille is script-neutral: one cell set for Hindi/Marathi/Sanskrit/Tamil/Malayalam/... Masks are dot bitmasks.
# (roman, devanagari independent vowel, devanagari matra)
_BH_VOWEL = {1: ("a", "\u0905", ""), 28: ("\u0101", "\u0906", "\u093e"), 10: ("i", "\u0907", "\u093f"),
             20: ("\u012b", "\u0908", "\u0940"), 37: ("u", "\u0909", "\u0941"), 51: ("\u016b", "\u090a", "\u0942"),
             17: ("e", "\u090f", "\u0947"), 12: ("ai", "\u0910", "\u0948"), 21: ("o", "\u0913", "\u094b"),
             42: ("au", "\u0914", "\u094c")}
_BH_CONS = {5: ("k", "\u0915"), 40: ("kh", "\u0916"), 27: ("g", "\u0917"), 35: ("gh", "\u0918"), 44: ("\u1e45", "\u0919"),
            9: ("c", "\u091a"), 33: ("ch", "\u091b"), 26: ("j", "\u091c"), 52: ("jh", "\u091d"), 18: ("\u00f1", "\u091e"),
            62: ("\u1e6d", "\u091f"), 58: ("\u1e6dh", "\u0920"), 43: ("\u1e0d", "\u0921"), 63: ("\u1e0dh", "\u0922"),
            60: ("\u1e47", "\u0923"), 30: ("t", "\u0924"), 57: ("th", "\u0925"), 25: ("d", "\u0926"), 46: ("dh", "\u0927"),
            29: ("n", "\u0928"), 15: ("p", "\u092a"), 22: ("ph", "\u092b"), 3: ("b", "\u092c"), 24: ("bh", "\u092d"),
            13: ("m", "\u092e"), 61: ("y", "\u092f"), 23: ("r", "\u0930"), 7: ("l", "\u0932"), 39: ("v", "\u0935"),
            41: ("\u015b", "\u0936"), 47: ("\u1e63", "\u0937"), 14: ("s", "\u0938"), 19: ("h", "\u0939"),
            56: ("\u1e37", "\u0933")}
_BH_VIRAMA, _BH_ANUSVARA, _BH_VISARGA = 8, 48, 32
_BH_PUNCT = {2: ",", 50: ".", 38: "?", 22: "!", 18 + 0: None}
SCRIPTS = ("english", "english-g2", "bharati-roman", "bharati-devanagari", "braille")


def _bharati_decode(masks: list[int | None], dev: bool) -> str:
    """Bharati Braille -> romanised text (ISO-style) or Devanagari. Unknown cells stay as braille glyphs."""
    out: list[str] = []
    cons_open = False          # previous symbol was a consonant carrying the inherent 'a'
    for m in masks:
        if m is None or m == 0:
            out.append(" ")
            cons_open = False
            continue
        if m in _BH_CONS:
            r, d = _BH_CONS[m]
            out.append(d if dev else r + "a")
            cons_open = True
        elif m == _BH_VIRAMA and cons_open:
            out.append("\u094d" if dev else "")
            if not dev and out and out[-1] == "" and len(out) >= 2:
                out.pop()
                out[-1] = out[-1][:-1]          # drop the inherent a
            cons_open = False
        elif m in _BH_VOWEL:
            r, d, mt = _BH_VOWEL[m]
            if cons_open:
                if dev:
                    out.append(mt)
                else:
                    out[-1] = out[-1][:-1] + r
            else:
                out.append(d if dev else r)
            cons_open = False
        elif m == _BH_ANUSVARA:
            out.append("\u0902" if dev else "\u1e43")
            cons_open = False
        elif m == _BH_VISARGA:
            out.append("\u0903" if dev else "\u1e25")
            cons_open = False
        else:
            out.append(_BH_PUNCT.get(m) or to_unicode(m))
            cons_open = False
    return "".join(out)


# ---------------------------------------------------------------------------------------------- English Grade 2 (basic)
# Pure-Python, offline, deterministic subset of contracted English braille (UEB-style): alphabetic wordsigns, strong
# contractions and groupsigns with the standard position rules. EXPERIMENTAL: no Liblouis; rare contractions and
# context-dependent cases are left as the braille glyph rather than guessed.
_G2_WORD = {3: "but", 9: "can", 25: "do", 17: "every", 11: "from", 27: "go", 19: "have", 26: "just", 5: "knowledge",
            7: "like", 13: "more", 29: "not", 15: "people", 31: "quite", 23: "rather", 14: "so", 30: "that", 37: "us",
            39: "very", 58: "will", 45: "it", 61: "you", 53: "as", 47: "and", 63: "for", 55: "of", 46: "the", 62: "with",
            33: "child", 41: "shall", 57: "this", 49: "which", 51: "out", 12: "still", 34: "enough", 22: "were",
            38: "his", 52: "was", 20: "in", 6: "be"}
_G2_STRONG = {33: "ch", 41: "sh", 57: "th", 49: "wh", 51: "ou", 42: "ow", 43: "ed", 59: "er", 28: "ar", 12: "st",
              44: "ing", 20: "in", 34: "en", 47: "and", 63: "for", 55: "of", 46: "the", 62: "with"}
_G2_MID = {2: "ea", 6: "bb", 18: "cc", 22: "ff", 54: "gg"}     # lower groupsigns, only between two letters
_G2_END_PUNCT = {2: ",", 6: ";", 18: ":", 50: ".", 22: "!", 38: "?", 52: '"', 36: "-", 4: "'", 54: '"'}
_G2_LETTER_MASKS = set(_LETTERS)
# two-cell contractions: prefix cell (dots 56 / 46 / 5 / 45 / 456) + letter cell
_P56, _P46, _P5, _P45, _P456 = 48, 40, 16, 24, 56
_G2_PREFIX = {}
for _pre, _tab in ((_P56, {"e": "ence", "l": "ful", "n": "tion", "s": "ness", "t": "ment", "y": "ity"}),
                   (_P46, {"d": "ound", "e": "ance", "n": "sion", "s": "less", "t": "ount"}),
                   (_P5, {"d": "day", "e": "ever", "f": "father", "h": "here", "k": "know", "m": "mother", "n": "name",
                          "o": "one", "p": "part", "q": "question", "r": "right", "s": "some", "t": "time", "u": "under",
                          "w": "work", "y": "young", "th": "through", "wh": "where", "ou": "ought", "ch": "character",
                          "the": "there"}),
                   (_P45, {"u": "upon", "the": "these", "th": "those", "wh": "whose", "w": "word"}),
                   (_P456, {"c": "cannot", "h": "had", "m": "many", "s": "spirit", "w": "world", "the": "their"})):
    _inv = {v: k for k, v in {**{c: ch for c, ch in _LETTERS.items()}, 33: "ch", 41: "sh", 57: "th", 49: "wh", 51: "ou",
                               46: "the", 62: "with"}.items()}
    for _k, _v in _tab.items():
        if _k in _inv:
            _G2_PREFIX[(_pre, _inv[_k])] = _v


def _g2_word(w: list[int]) -> str:
    """Decode one space-delimited run of cells."""
    cap = capword = False
    i = 0
    cells = list(w)
    out: list[str] = []
    lead: list[str] = []
    while cells and cells[0] == CAPITAL:
        if cap:
            capword = True
        cap = True
        cells.pop(0)
    # trailing punctuation
    tail: list[str] = []
    while cells and len(cells) > 1 and cells[-1] in _G2_END_PUNCT and cells[-1] not in _G2_LETTER_MASKS and not (
            cells[-1] in _G2_MID and len(cells) > 2 and cells[-2] in _G2_LETTER_MASKS and False):
        tail.insert(0, _G2_END_PUNCT[cells.pop()])
        if len(tail) >= 2:
            break
    if not cells:
        return "".join(tail)
    if cells[0] == NUMBER:
        return "".join(_DIGITS.get(m, to_unicode(m)) for m in cells[1:]) + "".join(tail)
    if len(cells) == 1:
        m = cells[0]
        t = _G2_WORD.get(m) or _LETTERS.get(m) or _PUNCT.get(m) or to_unicode(m)
        if m in _G2_WORD and m not in (47, 63, 55, 46, 62):
            t = _G2_WORD[m]
        elif m in (47, 63, 55, 46, 62):
            t = _G2_WORD[m]
        return (t.upper() if cap else t) + "".join(tail)
    n = len(cells)
    skip = False
    for k, m in enumerate(cells):
        if skip:
            skip = False
            continue
        first, last = k == 0, k == n - 1
        if k + 1 < n and (m, cells[k + 1]) in _G2_PREFIX:
            out.append(_G2_PREFIX[(m, cells[k + 1])])
            skip = True
            continue
        prev_l = k > 0 and (cells[k - 1] in _G2_LETTER_MASKS or cells[k - 1] in _G2_STRONG)
        next_l = k + 1 < n and (cells[k + 1] in _G2_LETTER_MASKS or cells[k + 1] in _G2_STRONG)
        if m in _G2_LETTER_MASKS:
            out.append(_LETTERS[m])
        elif m in _G2_MID and prev_l and next_l:
            out.append(_G2_MID[m])
        elif m == 50 and first and n > 2:
            out.append("dis")
        elif m == 18 and first and n > 2:
            out.append("con")
        elif m in _G2_STRONG and not (m == 44 and first):
            out.append(_G2_STRONG[m])
        elif m in _PUNCT and (first or last):
            out.append(_PUNCT[m])
        else:
            out.append(to_unicode(m))
    txt = "".join(out)
    if capword:
        txt = txt.upper()
    elif cap:
        txt = txt[:1].upper() + txt[1:]
    return txt + "".join(tail)


def _g2_decode(masks: list[int | None]) -> str:
    words: list[list[int]] = [[]]
    for m in masks:
        if m is None or m == 0:
            words.append([])
        else:
            words[-1].append(int(m))
    return " ".join(_g2_word(w) if w else "" for w in words)


def decode_line_script(masks: list[int | None], script: str = "english") -> str:
    if script == "bharati-roman":
        return _bharati_decode(masks, False)
    if script == "bharati-devanagari":
        return _bharati_decode(masks, True)
    if script == "english-g2":
        return _g2_decode(masks)
    if script == "braille":
        return "".join(" " if (m is None or m == 0) else to_unicode(m) for m in masks)
    return decode_line(masks)


def decode_lines(lines: list[list[int | None]], script: str = "english") -> str:
    """Decode several lines separated by newlines. ``script``: one of ``SCRIPTS``."""
    return "\n".join(decode_line_script(l, script) for l in lines)


def char_for(mask: int) -> str:
    """Single-cell display character (context-free), used for per-cell overlays."""
    if mask == 0:
        return " "
    return _LETTERS.get(mask) or _PUNCT.get(mask) or {CAPITAL: "^", NUMBER: "#"}.get(mask, to_unicode(mask))
