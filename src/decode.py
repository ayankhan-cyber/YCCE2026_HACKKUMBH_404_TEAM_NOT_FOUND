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
SCRIPTS = ("english", "bharati-roman", "bharati-devanagari", "braille")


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


def decode_line_script(masks: list[int | None], script: str = "english") -> str:
    if script == "bharati-roman":
        return _bharati_decode(masks, False)
    if script == "bharati-devanagari":
        return _bharati_decode(masks, True)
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
