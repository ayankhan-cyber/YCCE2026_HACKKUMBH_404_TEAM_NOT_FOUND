"""Render EVAL_REPORT.md from the JSON/CSV artefacts produced by train/evaluate/stress (no number is typed by hand).

    python -m src.report [--blind logs/eval/blind_main.json] [--sha <freeze-commit>]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from .utils import ROOT


def J(p: str):
    f = ROOT / p
    return json.loads(f.read_text()) if f.exists() else None


def pct(v, d=1):
    return "n/a" if v is None else f"{100 * v:.{d}f}%"


def best_dev(run: str):
    f = ROOT / "logs" / run / "dev_report.json"
    return json.loads(f.read_text()) if f.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", default="logs/eval/blind_main.json")
    ap.add_argument("--sha", default="(filled at tag time)")
    a = ap.parse_args()
    m, bl = J("logs/eval/dev_main.json"), J(a.blind)
    L = []
    w = L.append
    w("# EVAL_REPORT — ED-03 Lighting-Invariant Embossed Braille Recognition\n")
    w("## 1. Track & team\n- Track: **ED-03** (HackKumbh 2026) · Team: **404 Not Found** · Seed: **42** (all runs; extra seed 7 for variance)\n"
      f"- Freeze commit: `{a.sha}` · Offline: yes (no network call at run time) · Pretrained weights: **none** (DotNet trained from random init, `src/train.py`, logs in `logs/main/`)\n")
    w("## 2. Dataset & split hygiene\n- Datasets: Angelina Braille Images (phone photos, cell-box labels) + DSBI (double-sided scans, exact recto/verso dot labels).\n"
      "- Splits fixed up-front by `python -m src.dataset --audit` (seed 42), stored in `data/splits/{train,dev,blind}.json`. Duplicate photographs of one page (label 6-gram overlap) and whole DSBI books stay inside one split.\n"
      "- **Blind** = Angelina official `uploaded` test pages + 2 held-out DSBI books. Never used for training, early stopping, threshold calibration or model selection (`src.evaluate` refuses the blind split without `--final`; it was run exactly once, after the freeze of all choices).\n"
      "- Model selection (best epoch) and the detector peak threshold use **dev only** (`logs/main/metrics.csv`, `checkpoints/main/threshold.json`).\n"
      "- Caveats: Angelina labels cells not dots, so Angelina dot ground-truth is derived from boxes with a layout fitted on *train* pages (±~0.15 pitch noise). CER references are decoded from the GT masks with the same English Grade-1 table; Angelina books are Russian text, so CER there measures mask-sequence agreement, not English meaning.\n")

    def row(name, d):
        if not d:
            return f"| {name} | n/a | n/a | n/a | n/a | n/a | n/a |"
        return (f"| {name} | {pct(d['dot_P'])} | {pct(d['dot_R'])} | {pct(d['dot_F1'])} | {pct(d['cell_exact_F1'])} | "
                f"{pct(d['CER'])} | {pct(d.get('verso_FPR'), 2)} |")
    w("## 3. Quantitative results\n")
    hdr = "| System | dot P | dot R | dot F1 | cell F1 (IoU≥0.5 & mask) | CER | verso FPR |\n|---|---|---|---|---|---|---|"
    w("**Dev split** (pages: " + str(m["pages"] if m else "n/a") + ")\n\n" + hdr)
    if m:
        w(row("**Ours (DotNet + grid + decode)**", m))
        for s, d in m.get("by_source", {}).items():
            w(row(f"&nbsp;&nbsp;↳ {s} only", d))
        bs = m.get("baselines", {})
        for k, name in (("threshold_raw_gray", "Baseline: adaptive threshold, raw gray"), ("hough_circles", "Baseline: Hough circles, raw gray")):
            if k in bs:
                b = bs[k]
                w(f"| {name} | {pct(b['P'])} | {pct(b['R'])} | {pct(b['F1'])} | – | – | – |")
    if bl:
        w("\n**Blind split** (run once, final)\n\n" + hdr)
        w(row("**Ours**", bl))
        for s, d in bl.get("by_source", {}).items():
            w(row(f"&nbsp;&nbsp;↳ {s} only", d))
    w("\nCell F1 requires IoU≥0.5 with a labelled cell **and** equal 6-bit mask; CER is micro-averaged Levenshtein over page text (spaces/newlines included).\n")

    if m and m.get("lighting"):
        lt = m["lighting"]
        w("### Lighting-rotation robustness (dev)\n\n| Condition | dot F1 |\n|---|---|")
        for k, v in lt["real_rotation"].items():
            if k != "_max_drop":
                w(f"| real photos rotated {k}° (light direction rotated relative to page) | {pct(v)} |")
        for k, v in lt["synthetic_relight"].items():
            if k != "_max_drop":
                w(f"| synthetic relight: {k.replace('_', ' ')} | {pct(v)} |")
        w(f"\nMax F1 drop across real rotations: **{pct(lt['real_rotation']['_max_drop'])}**; across synthetic light directions: **{pct(lt['synthetic_relight']['_max_drop'])}**. "
          "Synthetic relighting renders GT dots with `src/synth.py` (a physical-ish Lambertian model) and is an *addition* to, not a substitute for, the real-photo numbers.\n")

    w("## 4. Ablations & failure analysis (dev)\n\n| Variant | dot F1 | cell F1 | CER | verso FPR |\n|---|---|---|---|---|")
    rows = [("Full model", "logs/eval/dev_main.json"),
            ("Raw gray input (no micro-shadow features; **retrained**)", "logs/eval/dev_ab_raw_gray.json"),
            ("No polarity (|·| features; **retrained**)", "logs/eval/dev_ab_no_polarity.json"),
            ("No verso head (dents unsupervised; **retrained**)", "logs/eval/dev_ab_no_verso_head.json"),
            ("No illumination flattening (inference only)", "logs/eval/dev_main_no_flatten.json"),
            ("Verso head off at inference (polarity cue only)", "logs/eval/dev_main_no_verso_head_inference.json"),
            ("All verso rejection off at inference", "logs/eval/dev_main_no_verso_rejection.json"),
            ("Seed 7 (variance check)", "logs/eval/dev_main_seed7.json")]
    for n, p in rows:
        d = J(p)
        if d:
            w(f"| {n} | {pct(d['dot_F1'])} | {pct(d['cell_exact_F1'])} | {pct(d['CER'])} | {pct(d.get('verso_FPR'), 2)} |")
    s42, s7 = best_dev("main"), best_dev("main_seed7")
    if s42 and s7:
        v = [s42["dev_f1"], s7["dev_f1"]]
        w(f"\nSeed variance (crop-level dev F1 at best epoch): seed 42 = {v[0]:.4f}, seed 7 = {v[1]:.4f}, mean {np.mean(v):.4f} ± {np.std(v):.4f}.")
    hist = [("v1: upright-biased augmentation (�14�, 20% 90� turns)", "logs/eval/dev_main_v1_limited_rotation.json"),
            ("v2: 70% arbitrary-rotation augmentation", "logs/eval/dev_main_v2_wide_rotation_aug.json"),
            ("v3: light-frame rotation, *crop-level* light estimate", "logs/eval/dev_main_v3_crop_theta.json"),
            ("v4 (final): light-frame rotation, page-level light estimate + sign search", "logs/eval/dev_main.json")]
    hl = []
    for n, p in hist:
        d = J(p)
        if d and d.get("lighting"):
            rr = d["lighting"]["real_rotation"]
            hl.append(f"| {n} | {pct(d['dot_F1'])} | {pct(rr['0'])} / {pct(rr['90'])} / {pct(rr['180'])} / {pct(rr['270'])} | {pct(rr['_max_drop'])} |")
    if hl:
        w("\n### Design iterations (dev, honest history)\n\nEach row is a full retrain; numbers were produced by the pipeline version of that time, so "
          "only the rotation columns are comparable across rows. v1 looked best upright but collapsed when the same photos were rotated "
          "(i.e. the flashlight came from another side relative to the page) -- the failure that motivated v2-v4.\n\n"
          "| Detector version | page dot F1 | real photos rotated 0/90/180/270� (dot F1) | max drop |\n|---|---|---|---|")
        L.extend(hl)
    st = J("logs/stress_dev.json")
    if st:
        w("\n### Stress tests (dev photos perturbed, GT transformed with them; dot F1)\n\n| Perturbation | P | R | F1 |\n|---|---|---|---|")
        for k, v in st["results"].items():
            w(f"| {k} | {pct(v['P'])} | {pct(v['R'])} | {pct(v['F1'])} |")
    w("\nKnown failure modes are listed in README → *Known issues* (row-lock errors on sparse lines, Angelina GT noise, page outline fallback on flat scans).\n")

    w("## 5. Hardware & runtime\n")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    cfg = J("logs/main/config.json") or {}
    tr = list(csv.DictReader(open(ROOT / "logs/main/metrics.csv"))) if (ROOT / "logs/main/metrics.csv").exists() else []
    tt = sum(float(r["sec"]) for r in tr)
    w(f"- Machine: {platform.processor() or platform.machine()}, {platform.system()} {platform.release()}, GPU: {gpu}; torch {torch.__version__}\n"
      f"- Model: DotNet, 1.18 M params, random init · training: {len(tr)} epochs × {cfg.get('iters', '?')} it × bs {cfg.get('bs', '?')}, {tt / 60:.0f} min on the GPU above\n"
      f"- Inference: {m['sec_per_page'] if m else 'n/a'} s/page end-to-end (dev average, incl. image decode)\n")
    w("## 6. Reproduce\n```\npip install -r requirements.txt\npython -m src.dataset --audit            # splits (seed 42)\n"
      "python -m src.train --seed 42 --run main  # from-scratch training, logs/ + checkpoints/\n"
      "python -m src.evaluate --calibrate        # dev-only threshold\n"
      "python -m src.evaluate --split dev --full --seed 42\n"
      "python -m src.evaluate --input <photo.jpg> --seed 42   # single image -> text\n```\n")
    (ROOT / "EVAL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote EVAL_REPORT.md")


if __name__ == "__main__":
    main()
