"""Phase 3 -- small fully-convolutional dot detector, trained from random initialisation.

U-Net-lite on the 8-channel micro-shadow tensor, stride-2 output with 4 maps:
  0: recto (raised) dot heat-map logits     1: verso (recessed) dent heat-map logits
  2,3: sub-pixel (dx, dy) offsets of the recto dot centre.
Explicit verso channel = recto-vs-verso head: dents are supervised as their own class, not left as
silent background.  No pretrained weights are loaded anywhere in this repository.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .shadow import N_CHANNELS


def _block(i: int, o: int, d: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DotNet(nn.Module):
    """Dot / dent detector. Input (B,8,H,W) -> output (B,4,H/2,W/2)."""

    def __init__(self, in_ch: int = N_CHANNELS, w: int = 32):
        super().__init__()
        self.e1 = _block(in_ch, w)                      # s1
        self.e2 = _block(w, 2 * w)                      # s2
        self.e3 = _block(2 * w, 3 * w)                  # s4
        self.e4 = _block(3 * w, 4 * w)                  # s8
        self.mid = _block(4 * w, 4 * w, d=2)            # dilated: larger receptive field to see the cell lattice
        self.u3 = _block(4 * w + 3 * w, 3 * w)
        self.u2 = _block(3 * w + 2 * w, 2 * w)
        self.head = nn.Sequential(nn.Conv2d(2 * w, w, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(w, 4, 1))
        nn.init.constant_(self.head[-1].bias, 0.0)
        with torch.no_grad():
            self.head[-1].bias[:2] = -2.19              # focal-loss prior (p = 0.1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.mid(self.e4(F.max_pool2d(e3, 2)))
        d3 = self.u3(torch.cat([F.interpolate(e4, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], 1))
        return self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _cbs(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True))


class YoloDotNet(DotNet):
    """YOLO-style single-stage detector: same random-init backbone, *decoupled* anchor-free head.

    Separate branches (as in YOLOX / YOLOv8) with SiLU:  cls branch -> (recto, verso) objectness/class logits;
    reg branch -> sub-pixel centre offset (dx, dy) and box size (w, h, in output cells, log-space).
    Output (B,6,H/2,W/2): channels 0-3 are identical in meaning to DotNet (so the whole pipeline is unchanged),
    channels 4-5 = log(w), log(h).  The datasets annotate dot *centres* only, so box size supervision is a
    fixed fraction of the dot pitch (BOX_FRAC); it is a presentation box, not a measured dot extent."""

    BOX_FRAC = 0.5      # box side = 0.5 * pitch (target pitch 10 px -> 5 px)

    def __init__(self, in_ch: int = N_CHANNELS, w: int = 32):
        super().__init__(in_ch, w)
        del self.head
        self.cls = nn.Sequential(_cbs(2 * w, w), _cbs(w, w), nn.Conv2d(w, 2, 1))
        self.reg = nn.Sequential(_cbs(2 * w, w), _cbs(w, w), nn.Conv2d(w, 4, 1))
        nn.init.constant_(self.cls[-1].bias, -2.19)
        nn.init.constant_(self.reg[-1].bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return torch.cat([self.cls(f), self.reg(f)], 1)


def make_model(arch: str = "dotnet") -> nn.Module:
    return YoloDotNet() if arch == "yolo" else DotNet()


def focal_loss(logit: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss. logit/gt (B,1,H,W); ``valid`` (B,) masks whole samples."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    if valid is not None:
        v = valid.view(-1, 1, 1, 1)
        pl, nl, pos = pl * v, nl * v, pos * v
    npos = pos.sum().clamp(min=1.0)
    return -(pl.sum() + nl.sum()) / npos


def detection_loss(out: torch.Tensor, heat: torch.Tensor, off: torch.Tensor, verso_ok: torch.Tensor,
                   verso_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Total loss = focal(recto) + w*focal(verso, only where verso is labelled) + 0.5*L1(offset at dots)."""
    lr = focal_loss(out[:, 0:1], heat[:, 0:1])
    lv = focal_loss(out[:, 1:2], heat[:, 1:2], valid=verso_ok)
    m = heat[:, 0:1].eq(1).float()
    lo = (F.l1_loss(out[:, 2:4], off, reduction="none") * m).sum() / m.sum().clamp(min=1.0) / 2
    tot = lr + verso_weight * lv + 0.5 * lo
    if out.shape[1] >= 6:        # YOLO variant: box-size regression at dots (target = BOX_FRAC * pitch in output cells)
        tgt = torch.log(torch.tensor(YoloDotNet.BOX_FRAC * 10.0 / 2.0, device=out.device))
        lb = ((out[:, 4:6] - tgt).abs() * m).sum() / m.sum().clamp(min=1.0) / 2
        tot = tot + 0.25 * lb
    return tot, dict(recto=float(lr), verso=float(lv), off=float(lo))


@torch.no_grad()
def extract_dots(out: torch.Tensor, thr: float = 0.3, stride: int = 2, nms: int = 3):
    """Peak extraction. ``out``: (B,4,h,w) logits. Returns per image dict(recto=(N,3) x,y,score; verso=(M,3))."""
    heat = torch.sigmoid(out[:, :2])
    keep = (heat == F.max_pool2d(heat, nms, 1, nms // 2)) & (heat >= thr)
    res = []
    for b in range(out.shape[0]):
        d = {}
        for ch, name in ((0, "recto"), (1, "verso")):
            ys, xs = torch.nonzero(keep[b, ch], as_tuple=True)
            sc = heat[b, ch, ys, xs]
            if ch == 0:
                dx, dy = out[b, 2, ys, xs], out[b, 3, ys, xs]
            else:
                dx = dy = torch.zeros_like(sc)
            pts = torch.stack([(xs + 0.5 + dx) * stride, (ys + 0.5 + dy) * stride, sc], 1)
            d[name] = pts.cpu().numpy()
        res.append(d)
    return res
