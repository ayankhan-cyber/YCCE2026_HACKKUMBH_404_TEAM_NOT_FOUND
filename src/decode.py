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
        out.append(_PUNCT.get(m, "?" if False else "\u25a1"))  # unknown -> placeholder box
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


def decode_lines(lines: list[list[int | None]]) -> str:
    """Decode several lines separated by newlines."""
    return "\n".join(decode_line(l) for l in lines)


def char_for(mask: int) -> str:
    """Single-cell display character (context-free), used for per-cell overlays."""
    if mask == 0:
        return " "
    return _LETTERS.get(mask) or _PUNCT.get(mask) or {CAPITAL: "^", NUMBER: "#"}.get(mask, "\u25a1")
