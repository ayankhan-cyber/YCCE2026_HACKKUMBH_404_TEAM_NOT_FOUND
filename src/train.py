"""Phase 3 -- train the dot detector from scratch (random init). Early stopping / model selection on *dev only*.

    python -m src.train --seed 42 --run main
Ablation switches: --no-polarity  --no-micro-shadow  --no-verso-head  --no-flatten(not trained: see evaluate)
Outputs: checkpoints/<run>/{best,last}.pt, logs/<run>/{metrics.csv,loss_curve.png,config.json,dev_report.json}
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from dataclasses import asdict

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from .dotdata import DotCropDataset, build_cache, CACHE
from .metrics import match_points, prf, verso_false_positives
from .model import detection_loss, extract_dots, make_model
from .shadow import FeatureConfig, compute_features
from .utils import DEFAULT_SEED, ROOT, set_seed, setup_logging

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("train")
TOL = 3.5  # match tolerance in px at target pitch 10 (0.35 pitch)


def _wif(_: int) -> None:
    torch.set_num_threads(1)
    np.random.seed(torch.initial_seed() % (2 ** 32))


@torch.no_grad()
def evaluate_dev(model, loader, cfg, dev, verso_weight):
    """Loss + dot F1 + verso FP-rate over a fixed set of dev crops."""
    model.eval()
    tot, n = 0.0, 0
    tp = fp = fn = vfp = vn = 0
    for b in loader:
        img = b["img"].to(dev)
        x, _ = compute_features(img, torch.zeros(img.shape[0], device=img.device), cfg)
        out = model(x)
        loss, _ = detection_loss(out, b["heat"].to(dev), b["off"].to(dev), b["verso_ok"].to(dev), verso_weight)
        tot += float(loss) * img.shape[0]
        n += img.shape[0]
        preds = extract_dots(out, 0.3)
        heat = b["heat"]
        for i, p in enumerate(preds):
            ys, xs = torch.nonzero(heat[i, 0] == 1, as_tuple=True)
            gt = np.stack([(xs.numpy() + 0.5) * 2, (ys.numpy() + 0.5) * 2], 1) if len(xs) else np.zeros((0, 2))
            a, c, d = match_points(p["recto"], gt, TOL)
            tp, fp, fn = tp + a, fp + c, fn + d
            if b["verso_ok"][i] > 0:
                yv, xv = torch.nonzero(heat[i, 1] == 1, as_tuple=True)
                gv = np.stack([(xv.numpy() + 0.5) * 2, (yv.numpy() + 0.5) * 2], 1) if len(xv) else np.zeros((0, 2))
                f_, nv = verso_false_positives(p["recto"], gv, gt, TOL)
                vfp, vn = vfp + f_, vn + nv
    P, R, F1 = prf(tp, fp, fn)
    return dict(dev_loss=tot / max(n, 1), dev_p=P, dev_r=R, dev_f1=F1, dev_verso_fpr=vfp / max(vn, 1), n_verso=vn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--run", default="main")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=150, help="iterations per epoch")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--synth-prob", type=float, default=0.35)
    ap.add_argument("--dsbi-weight", type=float, default=0.6, help="sampling weight of DSBI pages relative to Angelina (1.0)")
    ap.add_argument("--arch", choices=["dotnet", "yolo"], default="dotnet", help="detector head: CenterNet-style DotNet or YOLO-style decoupled head")
    ap.add_argument("--no-polarity", action="store_true")
    ap.add_argument("--no-micro-shadow", action="store_true")
    ap.add_argument("--no-verso-head", action="store_true")
    a = ap.parse_args()
    setup_logging(logfile=ROOT / "logs" / a.run / "train.log")
    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = FeatureConfig(polarity=not a.no_polarity, micro_shadow=not a.no_micro_shadow)
    if not (CACHE / "meta.pkl").exists():
        build_cache()
    ck, lg = ROOT / "checkpoints" / a.run, ROOT / "logs" / a.run
    ck.mkdir(parents=True, exist_ok=True)
    lg.mkdir(parents=True, exist_ok=True)
    vw = 0.0 if a.no_verso_head else 1.0
    (lg / "config.json").write_text(json.dumps(dict(vars(a), feature_cfg=asdict(cfg), device=dev, tol_px=TOL,
                                                    from_scratch="random init, no pretrained weights"), indent=1))
    g = torch.Generator().manual_seed(a.seed)
    train_ds = DotCropDataset("train", a.iters * a.bs, a.seed, True, a.synth_prob, use_verso=not a.no_verso_head, cfg=cfg,
                              dsbi_weight=a.dsbi_weight)
    dev_ds = DotCropDataset("dev", 240, 1234, False, use_verso=True, cfg=cfg)   # dev always scores verso (metric only)
    tl = DataLoader(train_ds, a.bs, shuffle=False, num_workers=a.workers, persistent_workers=a.workers > 0,
                    worker_init_fn=_wif, generator=g, drop_last=True)
    dl = DataLoader(dev_ds, 24, shuffle=False, num_workers=0)
    model = make_model(a.arch).to(dev)
    log.info("params: %d | device %s | cfg %s | verso_head=%s", sum(p.numel() for p in model.parameters()), dev, cfg, vw > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.iters, pct_start=0.15)
    rows, best, bad = [], -1.0, 0
    fields = ["epoch", "train_loss", "train_recto", "train_verso", "train_off", "dev_loss", "dev_p", "dev_r", "dev_f1",
              "dev_verso_fpr", "lr", "sec"]
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        acc = np.zeros(4)
        for it, b in enumerate(tl):
            x, _ = compute_features(b["img"].to(dev, non_blocking=True), torch.zeros(b["img"].shape[0], device=dev), cfg)
            out = model(x)
            loss, parts = detection_loss(out, b["heat"].to(dev), b["off"].to(dev), b["verso_ok"].to(dev), vw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            acc += [float(loss), parts["recto"], parts["verso"], parts["off"]]
        acc /= max(it + 1, 1)
        m = evaluate_dev(model, dl, cfg, dev, vw)
        row = dict(epoch=ep, train_loss=acc[0], train_recto=acc[1], train_verso=acc[2], train_off=acc[3], **m,
                   lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        row.pop("n_verso", None)
        rows.append(row)
        log.info("ep %02d train %.3f | dev loss %.3f P %.3f R %.3f F1 %.3f verso-FPR %.3f | %.0fs", ep, acc[0], m["dev_loss"],
                 m["dev_p"], m["dev_r"], m["dev_f1"], m["dev_verso_fpr"], row["sec"])
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": ep, "args": vars(a)}, ck / "last.pt")
        if m["dev_f1"] > best:
            best, bad = m["dev_f1"], 0
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": ep, "args": vars(a), "dev_f1": best}, ck / "best.pt")
        else:
            bad += 1
        with open(lg / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows([{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        e = [r["epoch"] for r in rows]
        ax[0].plot(e, [r["train_loss"] for r in rows], label="train"); ax[0].plot(e, [r["dev_loss"] for r in rows], label="dev")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].set_title(f"loss ({a.run}, seed {a.seed})")
        ax[1].plot(e, [r["dev_f1"] for r in rows], label="dev dot F1"); ax[1].plot(e, [r["dev_verso_fpr"] for r in rows], label="dev verso FPR")
        ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].set_title("dev metrics")
        fig.tight_layout(); fig.savefig(lg / "loss_curve.png", dpi=90); plt.close(fig)
        if bad >= a.patience:
            log.info("early stop (dev F1 did not improve for %d epochs)", a.patience)
            break
    best_row = max(rows, key=lambda r: r["dev_f1"])
    (lg / "dev_report.json").write_text(json.dumps(dict(best_epoch=best_row["epoch"], **{k: best_row[k] for k in
                                                   ("dev_p", "dev_r", "dev_f1", "dev_verso_fpr")}, seed=a.seed, note="dot-level, "
                                                   "crop-based dev metrics at tol 3.5px; full-page numbers come from evaluate.py"), indent=1))
    log.info("best dev F1 %.4f @ epoch %d", best_row["dev_f1"], best_row["epoch"])


if __name__ == "__main__":
    main()
