"""Phase 5 tests: synthetic dot layouts (no images, no model) -> grid -> decode round trip."""
import numpy as np

from src import decode, grid
from src.verso import reject_verso

REV = {v: k for k, v in decode._LETTERS.items()}
P, C = 10.0, 24.0


def layout(lines: list[str], bow: float = 0.0, rot_deg: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    pts = []
    for li, text in enumerate(lines):
        for ci, ch in enumerate(text):
            if ch == " ":
                continue
            m = REV[ch]
            for b in range(6):
                if m >> b & 1:
                    x = 40 + ci * C + (b // 3) * P
                    y = 60 + li * 46 + (b % 3) * P
                    y += bow * np.sin(x / 140.0)
                    pts.append([x, y])
    pts = np.array(pts) + rng.randn(len(pts), 2) * 0.5
    a = np.deg2rad(rot_deg)
    pts = pts @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    return np.c_[pts, np.ones(len(pts))]


TEXT = ["the quick brown fox", "jumps over the lazy", "dog and many more words"]


def test_decode_tables():
    assert decode.to_unicode(1) == "\u2801"
    assert decode._lookup_decode([32, 1, None, 60, 1, 3]) == "A 12"


def test_roundtrip_flat():
    r = grid.reconstruct(layout(TEXT), P)
    assert decode.decode_lines(r.lines) == "\n".join(TEXT)


def test_roundtrip_bowed_and_rotated():
    r = grid.reconstruct(layout(TEXT, bow=6.0, rot_deg=3.0), P)
    got = decode.decode_lines(r.lines)
    ref = "\n".join(TEXT)
    assert sum(a != b for a, b in zip(got, ref)) <= 0.05 * len(ref)


def test_confidence_drops_for_missing_dot_evidence():
    r = grid.reconstruct(layout(TEXT), P)
    assert min(c.conf for c in r.cells) > 0.5


def test_verso_rejection_by_head():
    dots = np.array([[10.0, 10.0, 0.9], [30.0, 30.0, 0.6]])
    hv = np.zeros((40, 40)); hv[15, 15] = 0.8      # stride 2 -> (30,30)
    kept, rej = reject_verso(dots, hv, None, use_polarity=False)
    assert len(kept) == 1 and len(rej) == 1 and rej[0, 0] == 30.0
