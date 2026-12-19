"""Phase 5 -- from detected dots to Braille cells on a (possibly bowed) page.

Pipeline (all in the scale-normalised "flat" frame, dot pitch ~10 px):
  1. global skew search (y-histogram sharpness)            -> rotate points to ~horizontal rows
  2. line tracking: vertical-gap clustering in x-strips, tracks linked strip to strip, so a
     *bowed* line is followed locally rather than assumed straight
  3. per line: robust polynomial baseline m(x) of the middle dot row; row = round((y-m)/pitch)
  4. per line: column lattice {phi + k*c, phi + k*c + pitch}; c from a page-wide comb search, then
     per-line least squares + running-median drift removal (handles horizontal compression / bow)
  5. cells -> 6-bit mask (bit = dot-1; dots 1-3 left column top-down, 4-6 right), confidence from the
     dot scores, absent-slot heat-map evidence and lattice residual.
Nothing here is keyed to any image: it only uses the detected dot coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import os

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Cell:
    """One reconstructed cell (coordinates in the *input* point frame)."""

    line: int
    k: int
    mask: int
    bbox: list[float]
    conf: float
    resid: float
    dots: list[list[float]] = field(default_factory=list)
    slot_conf: list[float] = field(default_factory=list)


@dataclass
class GridResult:
    cells: list[Cell]
    lines: list[list[int | None]]      # per line: masks with None for empty cells (spaces)
    line_cells: list[list[int]]        # per line: index into ``cells`` (or -1 for a space)
    pitch: float
    cell_pitch: float
    angle_deg: float
    quality: float                     # mean normalised residual (lower = better lattice fit)
    debug: dict = field(default_factory=dict)


def estimate_pitch(pts: np.ndarray, default: float) -> float:
    """Median nearest-neighbour distance (within-cell dot pitch), clipped to +-35% of ``default``."""
    if len(pts) < 8:
        return default
    d = cKDTree(pts).query(pts, k=2)[0][:, 1]
    p = float(np.median(d))
    return p if 0.65 * default <= p <= 1.35 * default else default


def _rot(pts: np.ndarray, a: float, c0: np.ndarray) -> np.ndarray:
    ca, sa = np.cos(a), np.sin(a)
    return (pts - c0) @ np.array([[ca, -sa], [sa, ca]]).T


def _unrot(q: np.ndarray, a: float, c0: np.ndarray) -> np.ndarray:
    ca, sa = np.cos(a), np.sin(a)
    return q @ np.array([[ca, sa], [-sa, ca]]).T + c0


def find_skew(pts: np.ndarray, pitch: float, lim: float = 40.0) -> float:
    """Rotation (radians) that makes dot rows horizontal: maximise sharpness of the y histogram."""
    c0 = pts.mean(0)
    best, arg = -1.0, 0.0
    for deg in list(np.arange(-lim, lim + 0.01, 1.0)):
        q = _rot(pts, np.deg2rad(deg), c0)
        h = np.histogram(q[:, 1], bins=max(int(np.ptp(q[:, 1]) / (pitch * 0.5)), 4))[0].astype(float)
        s = (h ** 2).sum()
        if s > best:
            best, arg = s, deg
    for deg in np.arange(arg - 1, arg + 1.01, 0.1):
        q = _rot(pts, np.deg2rad(deg), c0)
        h = np.histogram(q[:, 1], bins=max(int(np.ptp(q[:, 1]) / (pitch * 0.5)), 4))[0].astype(float)
        s = (h ** 2).sum()
        if s > best:
            best, arg = s, deg
    return float(np.deg2rad(arg))


def track_lines(q: np.ndarray, pitch: float, strip: float = 30.0) -> np.ndarray:
    """Line id per point (rotated frame). Local clustering per x-strip, linked across strips."""
    n = len(q)
    lid = -np.ones(n, int)
    xmin, xmax = q[:, 0].min(), q[:, 0].max()
    edges = np.arange(xmin, xmax + strip * pitch, strip * pitch * 0.5)  # 50% overlap strips
    tracks: list[dict] = []  # each: xs, ys (centre samples)
    seg_of: dict[tuple[int, int], int] = {}
    for si, x0 in enumerate(edges):
        idx = np.where((q[:, 0] >= x0) & (q[:, 0] < x0 + strip * pitch))[0]
        if len(idx) < 6:
            continue
        o = idx[np.argsort(q[idx, 1])]
        ys = q[o, 1]
        cuts = np.where(np.diff(ys) > 1.2 * pitch)[0]
        parts = np.split(o, cuts + 1)
        groups = [parts[0]]
        for g_ in parts[1:]:   # a text line spans 3 dot rows (<= ~2 pitches): re-join fragments caused by a sparse middle row,
            if q[g_[-1], 1] - q[groups[-1][0], 1] <= 2.6 * pitch:   # but never two lines (their union spans >= 4 pitches)
                groups[-1] = np.concatenate([groups[-1], g_])
            else:
                groups.append(g_)
        for g in groups:
            if len(g) < 4:
                continue
            cy, cx = float(np.median(q[g, 1])), float(np.median(q[g, 0]))
            # match to the track whose recent centre is closest in y
            best, bj = 1.6 * pitch, -1
            for j, t in enumerate(tracks):
                dy = abs(np.interp(cx, t["xs"], t["ys"]) - cy) if len(t["xs"]) > 1 else abs(t["ys"][-1] - cy)
                near = min(abs(np.array(t["xs"]) - cx)) < 1.5 * strip * pitch
                if near and dy < best:
                    best, bj = dy, j
            if bj < 0:
                tracks.append({"xs": [cx], "ys": [cy]})
                bj = len(tracks) - 1
            else:
                o2 = np.argsort(tracks[bj]["xs"] + [cx])
                tracks[bj]["xs"] = list(np.array(tracks[bj]["xs"] + [cx])[o2])
                tracks[bj]["ys"] = list(np.array(tracks[bj]["ys"] + [cy])[o2])
            for i in g:
                if lid[i] < 0 or abs(q[i, 1] - cy) < abs(q[i, 1] - np.interp(q[i, 0], tracks[lid[i]]["xs"], tracks[lid[i]]["ys"])
                                                          if len(tracks[lid[i]]["xs"]) > 1 else 1e9):
                    lid[i] = bj
    if not tracks:
        return np.zeros(n, int)
    # attach leftovers to the nearest track curve
    for i in np.where(lid < 0)[0]:
        d = [abs(np.interp(q[i, 0], t["xs"], t["ys"]) - q[i, 1]) for t in tracks]
        lid[i] = int(np.argmin(d))
    # merge fragments of one line: non-overlapping x range, similar y at the joint
    changed = True
    while changed:
        changed = False
        for a in range(len(tracks)):
            for b in range(len(tracks)):
                if a == b or not tracks[a]["xs"] or not tracks[b]["xs"]:
                    continue
                if tracks[a]["xs"][-1] < tracks[b]["xs"][0] and abs(tracks[a]["ys"][-1] - tracks[b]["ys"][0]) < 0.9 * pitch \
                        and tracks[b]["xs"][0] - tracks[a]["xs"][-1] < 60 * pitch:
                    tracks[a]["xs"] += tracks[b]["xs"]
                    tracks[a]["ys"] += tracks[b]["ys"]
                    tracks[b] = {"xs": [], "ys": []}
                    lid[lid == b] = a
                    changed = True
    # order lines top to bottom
    ids = [j for j, t in enumerate(tracks) if t["xs"]]
    ids.sort(key=lambda j: np.mean(tracks[j]["ys"]))
    remap = {j: r for r, j in enumerate(ids)}
    return np.array([remap.get(int(l), 0) for l in lid])


def _line_purity(q: np.ndarray, lid: np.ndarray, p: float) -> float:
    """Fraction of dots lying within one line band (|y - smooth fit| <= 1.3 pitch). Merged text lines score low."""
    ok = 0
    for l in np.unique(lid):
        ii = np.where(lid == l)[0]
        if len(ii) < 6:
            ok += len(ii)
            continue
        x, y = q[ii, 0], q[ii, 1]
        f = _polyfit_robust(x, y, 2 if len(ii) >= 24 else 1)
        ok += int((np.abs(y - f(x)) <= 1.3 * p).sum())
    return ok / max(len(lid), 1)


def track_lines_adaptive(q: np.ndarray, p: float) -> np.ndarray:
    """Line tracking with the widest x-strip whose lines stay clean: on tilted / keystoned pages the line angle varies
    across the page and a wide strip blends neighbouring lines, so narrower strips are tried."""
    best_lid, best_s = None, -1.0
    for strip in (30.0, 20.0, 14.0, 10.0):
        lid = track_lines(q, p, strip)
        s = _line_purity(q, lid, p)
        if best_lid is None or s > best_s + 0.01:
            best_lid, best_s = lid, s
        if s >= 0.985:
            break
    return best_lid


def _polyfit_robust(x: np.ndarray, y: np.ndarray, deg: int, iters: int = 3, k: float = 0.45) -> np.ndarray:
    deg = int(min(deg, max(len(x) // 12, 0)))
    w = np.ones(len(x), bool)
    co = np.array([np.median(y)])
    for _ in range(iters):
        if w.sum() < deg + 2:
            break
        xs = (x[w] - x.mean()) / (np.ptp(x) + 1e-6)
        co = np.polyfit(xs, y[w], deg)
        res = np.abs(y - np.polyval(co, (x - x.mean()) / (np.ptp(x) + 1e-6)))
        w = res < k * 10 + np.median(res)
    xm, xr = x.mean(), np.ptp(x) + 1e-6
    return lambda xx: np.polyval(co, (np.asarray(xx) - xm) / xr)  # type: ignore[return-value]


def _phase_baseline(x: np.ndarray, y: np.ndarray, p: float):
    """Baseline of the dot-row lattice from the circular phase of y mod pitch (unbiased by which rows are used)."""
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    z = np.exp(2j * np.pi * ys / p)
    win = min(max(15, len(x) // 6), len(x)) | 1
    win = win if win <= len(x) else win - 2
    k = np.ones(max(win, 1))
    num = np.convolve(z, k, "same")
    den = np.convolve(np.ones(len(z)), k, "same")
    ph = np.unwrap(np.angle(num / den)) * p / (2 * np.pi)
    ph += p * np.round((np.median(ys) - np.median(ph)) / p)
    return lambda xx: np.interp(xx, xs, ph)


def _local_baseline(x: np.ndarray, y: np.ndarray, m_fn, p: float):
    """Refine a global baseline with a running median of the residuals (follows bow / wrinkles)."""
    o = np.argsort(x)
    xs = x[o]
    for _ in range(2):
        row = np.clip(np.round((y - m_fn(x)) / p), -1, 1)
        e = (y - row * p - m_fn(x))[o]
        win = max(9, len(x) // 8) | 1
        med = np.array([np.median(e[max(0, i - win // 2): i + win // 2 + 1]) for i in range(len(x))])
        med = np.clip(med, -0.45 * p, 0.45 * p)
        m_fn = (lambda xx, _f=m_fn, _xs=xs, _m=med: _f(xx) + np.interp(xx, _xs, _m))
    return m_fn


def _comb_score(x: np.ndarray, phi: float, c: float, p: float, sig: float) -> float:
    k = np.round((x - phi) / c)
    best = np.full(len(x), 1e9)
    for dk in (-1, 0, 1):
        for col in (0, 1):
            best = np.minimum(best, np.abs(x - (phi + (k + dk) * c + col * p)))
    return float(np.exp(-(best / sig) ** 2).sum())


def _global_cell_pitch(xs_by_line: list[np.ndarray], p: float) -> float:
    cands = np.arange(2.0 * p, 3.05 * p, 0.02 * p)
    tot = np.zeros(len(cands))
    for x in xs_by_line:
        if len(x) < 6:
            continue
        for ci, c in enumerate(cands):
            tot[ci] += max(_comb_score(x, phi, c, p, 0.18 * p) for phi in np.arange(0, c, 0.1 * p))
    return float(cands[int(np.argmax(tot))])


USE_VITERBI = os.environ.get("GRID_VITERBI", "1") == "1"


def _viterbi_cols(x: np.ndarray, p: float, c: float, sig: float = float(os.environ.get("GRID_SIG", "0.3")), max_n: int = 4):
    """Assign dots of one line to (cell index k, column 0/1) from *local* column gaps only.

    1-D cluster the x positions into dot columns, then run a Viterbi over the columns with label L/R:
    a step to the next column of ``n`` cells later with labels (a -> b) is expected at  n*c + (b - a)*p
    (n = 0 only for L -> R, i.e. the two columns of one cell).  Local gaps follow perspective drift
    automatically, unlike a single global lattice."""
    o = np.argsort(x)
    xs = x[o]
    cid = np.zeros(len(x), int)
    cur, mean, n = 0, xs[0], 1
    for i in range(1, len(xs)):
        if xs[i] - mean > 0.4 * p:
            cur += 1; mean, n = xs[i], 1
        else:
            n += 1; mean += (xs[i] - mean) / n
        cid[o[i]] = cur
    ncl = cur + 1
    X = np.array([x[cid == j].mean() for j in range(ncl)])
    INF = 1e9
    cost = np.zeros((ncl, 2)); back = np.zeros((ncl, 2), int); step = np.zeros((ncl, 2), int)
    for j in range(1, ncl):
        dx = X[j] - X[j - 1]
        for b in (0, 1):
            best = (INF, 0, 0)
            for a in (0, 1):
                for nn in range(0 if (a == 0 and b == 1) else 1, max_n + 1):
                    v = cost[j - 1, a] + ((dx - (nn * c + (b - a) * p)) / (sig * p)) ** 2
                    if v < best[0]:
                        best = (v, a, nn)
            cost[j, b], back[j, b], step[j, b] = best
    lab = np.zeros(ncl, int)
    lab[-1] = int(np.argmin(cost[-1]))
    for j in range(ncl - 1, 0, -1):
        lab[j - 1] = back[j, lab[j]]
    k = np.zeros(ncl, int)
    for j in range(1, ncl):
        k[j] = k[j - 1] + step[j, lab[j]]
    return k[cid], lab[cid]


def _slot_xy(x_cell: float, m: float, p: float) -> list[tuple[float, float]]:
    """Expected slot centres of dots 1..6 for a cell whose left column is at ``x_cell`` and mid row at ``m``."""
    return [(x_cell + (i // 3) * p, m + ((i % 3) - 1) * p) for i in range(6)]


def reconstruct(pts: np.ndarray, pitch: float = 10.0, heat: np.ndarray | None = None, heat_stride: int = 2,
                cell_pitch: float | None = None, deskew: bool = True) -> GridResult:
    """Dots (N,>=2[,score]) -> cells/lines. ``heat``: optional recto probability map (h,w) at ``heat_stride``."""
    pts = np.asarray(pts, np.float64)
    if pts.ndim != 2 or len(pts) < 4:
        return GridResult([], [], [], pitch, cell_pitch or 2.4 * pitch, 0.0, 1.0)
    sc = pts[:, 2] if pts.shape[1] > 2 else np.ones(len(pts))
    xy = pts[:, :2]
    p = estimate_pitch(xy, pitch)
    c0 = xy.mean(0)
    ang = find_skew(xy, p) if deskew else 0.0
    q = _rot(xy, ang, c0)
    lid = track_lines_adaptive(q, p)
    nl = int(lid.max()) + 1
    xs_by_line = [q[lid == l, 0] for l in range(nl)]
    c = cell_pitch or _global_cell_pitch([x for x in xs_by_line if len(x) >= 12] or xs_by_line, p)

    # --- stage 1: middle-row baseline per line. The phase baseline fixes the row lattice only modulo one pitch, so
    #     the window of 3 consecutive rows holding most dots is taken as rows 0..2; lines where several windows tie
    #     (sparse lines using only 1-2 rows) are ambiguous and are resolved from the page-wide line lattice.
    base: dict[int, tuple] = {}
    for l in range(nl):
        ii = np.where(lid == l)[0]
        if len(ii) < 2:
            continue
        x, y = q[ii, 0], q[ii, 1]
        m_fn = _phase_baseline(x, y, p)
        raw = np.round((y - m_fn(x)) / p).astype(int)
        lo, hi = raw.min(), raw.max()
        cnt = np.array([(raw == v).sum() for v in range(lo - 2, hi + 3)])
        win = np.array([cnt[i:i + 3].sum() for i in range(len(cnt) - 2)])      # window starting at raw row lo-2+i
        cands = [lo - 2 + i for i in np.where(win >= win.max() - max(1, int(0.02 * len(raw))))[0]]
        k0 = lo - 2 + int(np.argmax(win))
        base[l] = (m_fn, k0 + 1, sorted(set((c_ + 1) for c_ in cands)), len(cands) > 1 and win.max() == len(raw) and len(set(cands)) > 1)
    base_fn: dict[int, object] = {l: (lambda xx, _f=v[0], _s=v[1]: _f(xx) + _s * p) for l, v in base.items()}
    sure = [l for l, v in base.items() if not v[3]]
    amb = [l for l, v in base.items() if v[3]]
    if len(sure) >= 3 and amb:
        mm_s = np.array([float(base_fn[l](np.median(q[lid == l, 0]))) for l in sure])
        d = np.diff(np.sort(mm_s)); d = d[d > 2.5 * p]
        if len(d) >= 2:
            L = float(np.median(d[d <= 1.25 * np.percentile(d, 25)]))
            T0 = float(np.angle(np.mean(np.exp(2j * np.pi * mm_s / L))) / (2 * np.pi) * L)
            for l in amb:
                m_fn, sh0, cs, _ = base[l]
                mx = float(m_fn(np.median(q[lid == l, 0])))
                sh = min(cs, key=lambda s_: abs(((mx + s_ * p - T0 + L / 2) % L) - L / 2))
                base_fn[l] = (lambda xx, _f=m_fn, _s=sh: _f(xx) + _s * p)

    cells: list[Cell] = []
    lines_mask: list[list[int | None]] = []
    lines_idx: list[list[int]] = []
    resids: list[float] = []
    dbg_lines = []
    for l in range(nl):
        ii = np.where(lid == l)[0]
        if len(ii) < 2:
            lines_mask.append([]); lines_idx.append([])
            continue
        x, y = q[ii, 0], q[ii, 1]
        m_fn = base_fn[l]
        m_fn = _local_baseline(x, y, m_fn, p)
        row = np.clip(np.round((y - m_fn(x)) / p), -1, 1).astype(int) + 1
        ry = (y - m_fn(x)) - (row - 1) * p
        # --- columns: phase search then drift-corrected lattice fit
        cl = c
        phi = max(np.arange(0, cl, 0.05 * p), key=lambda f: _comb_score(x, f, cl, p, 0.18 * p))
        drift = np.zeros(len(x))
        for _ in range(4):
            xc = x - drift
            k = np.round((xc - phi) / cl)
            cand = []
            for dk in (-1, 0, 1):
                for col in (0, 1):
                    cand.append((np.abs(xc - (phi + (k + dk) * cl + col * p)), k + dk, np.full(len(x), col)))
            D = np.stack([a for a, _, _ in cand]); K = np.stack([b for _, b, _ in cand]); C = np.stack([cc for _, _, cc in cand])
            j = D.argmin(0)
            kk, col = K[j, np.arange(len(x))].astype(int), C[j, np.arange(len(x))].astype(int)
            rx = x - (phi + kk * cl + col * p)
            if len(x) >= 24:   # per-line pitch + phase least squares, then slowly varying drift
                A = np.stack([np.ones(len(x)), kk], 1)
                sol = np.linalg.lstsq(A, x - col * p, rcond=None)[0]
                if 0.85 * c <= sol[1] <= 1.15 * c:
                    phi, cl = float(sol[0]), float(sol[1])
                rx = x - (phi + kk * cl + col * p)
                o = np.argsort(x)
                win = max(15, len(x) // 6) | 1
                med = np.array([np.median(rx[o][max(0, i - win // 2): i + win // 2 + 1]) for i in range(len(x))])
                drift = np.zeros(len(x)); drift[o] = med
            else:
                drift = np.full(len(x), np.median(rx))
        rx = x - drift - (phi + kk * cl + col * p)
        xl_map: dict[int, float] = {}
        if USE_VITERBI and len(x) >= 4:
            kk, col = _viterbi_cols(x, p, cl if len(x) >= 24 else c)
            drift = np.zeros(len(x))
            xl_map = {int(kv_): float(np.median((x - col * p)[kk == kv_])) for kv_ in np.unique(kk)}
            rx = x - np.array([xl_map[int(kv_)] for kv_ in kk]) - col * p
        # --- assemble cells
        by_k: dict[int, list[int]] = {}
        for t in range(len(x)):
            by_k.setdefault(int(kk[t]), []).append(t)
        line_cells: list[int] = []
        masks: list[int | None] = []
        ks = sorted(by_k)
        prev = None
        for kv in ks:
            if prev is not None:
                gap = min(kv - prev - 1, 3)
                masks += [None] * gap
                line_cells += [-1] * gap
            prev = kv
            slot_best: dict[int, int] = {}
            for t in by_k[kv]:
                s = int(col[t]) * 3 + int(row[t])
                if s not in slot_best or sc[ii[t]] > sc[ii[slot_best[s]]]:
                    slot_best[s] = t
            mask = sum(1 << s for s in slot_best)
            xl = xl_map[kv] if xl_map else phi + kv * cl + float(np.median(drift[by_k[kv]]))
            xm_ = float(np.median(x[by_k[kv]]))
            mm = float(m_fn(xm_))
            res = float(np.sqrt(np.mean([(rx[t] / p) ** 2 + (ry[t] / p) ** 2 for t in slot_best.values()])))
            resids.append(res)
            slot_conf = []
            for s in range(6):
                if s in slot_best:
                    slot_conf.append(float(sc[ii[slot_best[s]]]))
                elif heat is not None:
                    sx, sy = _slot_xy(xl, mm, p)[s]
                    px, py = _unrot(np.array([[sx, sy]]), ang, c0)[0]
                    xi, yi = int(np.clip(px / heat_stride, 0, heat.shape[1] - 1)), int(np.clip(py / heat_stride, 0, heat.shape[0] - 1))
                    slot_conf.append(float(1.0 - np.clip(heat[max(yi - 1, 0):yi + 2, max(xi - 1, 0):xi + 2].max() * 1.6, 0, 1)))
                else:
                    slot_conf.append(1.0)
            conf = float(min(slot_conf) * (0.5 + 0.5 * np.mean(slot_conf)) / (1.0 + (res / 0.35) ** 2))
            # box convention of the two datasets' labels (2.0 x ~3.0 pitches around the dot block; DSBI centred,
            # Angelina ~0.15 pitch toward top-left) -- a compromise fixed on the DEV split
            x0b, x1b, y0b, y1b = xl - 0.55 * p, xl + 1.45 * p, mm - 1.6 * p, mm + 1.4 * p
            corners = np.array([[x0b, y0b], [x1b, y0b], [x1b, y1b], [x0b, y1b]])
            cc = _unrot(corners, ang, c0)
            bbox = [float(cc[:, 0].min()), float(cc[:, 1].min()), float(cc[:, 0].max()), float(cc[:, 1].max())]
            dots = _unrot(np.stack([x[list(slot_best.values())], y[list(slot_best.values())]], 1), ang, c0).tolist()
            cells.append(Cell(l, kv, mask, bbox, conf, res, dots, slot_conf))
            masks.append(mask)
            line_cells.append(len(cells) - 1)
        lines_mask.append(masks)
        lines_idx.append(line_cells)
        dbg_lines.append({"line": l, "n_dots": int(len(ii)), "cell_pitch": float(cl), "phi": float(phi),
                          "baseline": _unrot(np.stack([np.sort(x), m_fn(np.sort(x))], 1), ang, c0).tolist()[::max(1, len(x) // 40)]})
    quality = float(np.mean(resids)) if resids else 1.0
    return GridResult(cells, lines_mask, lines_idx, p, c, float(np.rad2deg(ang)), quality,
                      {"lines": dbg_lines, "n_lines": nl})
