"""Phase 2 -- micro-shadow (dipole) feature extraction, implemented in PyTorch so that training and
inference share the exact same code (runs on CPU or GPU, differentiable-free).

A raised dot under oblique light shows a bright highlight next to a dark shadow (a *dipole* along the
light azimuth); a recessed (verso) dent shows the inverted dipole. We therefore

1. estimate the global light azimuth ``theta`` from the doubled-angle orientation statistics of strong
   gradients (axis only, mod pi),
2. resolve the sign with the skewness of the dipole response (the page is dominated by raised recto
   dots, so raised dots must give the heavier *positive* tail),
3. build a multi-channel tensor in which the directional channels are expressed in the *light frame*
   (u = along light, v = across light), so the CNN sees the same pattern whatever the flashlight
   direction.

Channels (``CHANNELS``): flat gray | DoG fine | DoG coarse | grad_u | grad_v | dipole | relief | local-contrast-norm.
``relief`` is a shape-from-shading style map: the high-passed shading is leaky-integrated along the light
axis, turning the directional dipole back into an (almost) isotropic bump -> the most light-invariant channel.
With ``polarity=False`` all signed directional information is dropped (|grad_u|, |grad_v|, |dipole|) --
used for the polarity ablation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

CHANNELS = ["gray", "dog_fine", "dog_coarse", "grad_u", "grad_v", "dipole", "relief", "lcn"]
N_CHANNELS = len(CHANNELS)
REL_GAIN = 2.0


@dataclass(frozen=True)
class FeatureConfig:
    """Switches used by the ablations."""

    polarity: bool = True        # keep signed light-frame channels (raised vs recessed)
    micro_shadow: bool = True    # False -> raw gray only (other channels zeroed)
    dipole_sigma: float = 1.6    # lobe blur (px at target pitch 10)
    dipole_dist: float = 2.6     # half distance between highlight and shadow lobes (px)
    relief_tau: float = 14.0     # leak length (px) of the light-axis integration


def _gauss_kernel(sigma: float, device, dtype) -> torch.Tensor:
    r = max(1, int(round(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gblur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a (B,C,H,W) tensor with reflect padding."""
    k = _gauss_kernel(sigma, x.device, x.dtype)
    r = (k.numel() - 1) // 2
    C = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky, groups=C)


def _grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Central-difference gradients (gx, gy) of (B,1,H,W)."""
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx = (xp[..., 1:-1, 2:] - xp[..., 1:-1, :-2]) * 0.5
    gy = (xp[..., 2:, 1:-1] - xp[..., :-2, 1:-1]) * 0.5
    return gx, gy


def _shift(x: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Sample x at (p + (dx,dy)) per batch element with bilinear interpolation (dx,dy: (B,))."""
    B, _, H, W = x.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=x.device, dtype=x.dtype),
                            torch.arange(W, device=x.device, dtype=x.dtype), indexing="ij")
    gx = (xs[None] + dx.view(B, 1, 1)) / (W - 1) * 2 - 1
    gy = (ys[None] + dy.view(B, 1, 1)) / (H - 1) * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


def _dipole(x: torch.Tensor, theta: torch.Tensor, cfg: FeatureConfig) -> torch.Tensor:
    """Matched dipole filter pair along light axis u=(cos th, sin th): I(p + d u) - I(p - d u)."""
    s = gblur(x, cfg.dipole_sigma)
    d = cfg.dipole_dist
    ux, uy = torch.cos(theta) * d, torch.sin(theta) * d
    return _shift(s, ux, uy) - _shift(s, -ux, -uy)


def relief_map(x: torch.Tensor, theta: torch.Tensor, tau: float) -> torch.Tensor:
    """Leaky integral of the high-passed shading along the light axis (B,1,H,W) -> (B,1,H,W).

    Shading = -d(height)/du for light azimuth ``theta`` (u points toward the light), so
    height(p) = -sum_{m>=0} exp(-m/tau) * shading(p - m u). Computed in a frame rotated so that u = +x.
    """
    B, _, H, W = x.shape
    N = int(np.ceil(np.hypot(H, W))) | 1
    ph, pw = (N - H), (N - W)
    xh = x - gblur(x, 6.0)
    xc = F.pad(xh, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
    c, s = torch.cos(theta), torch.sin(theta)
    z = torch.zeros_like(c)
    fwd = torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1)], 1)   # (B,2,3)
    bwd = torch.stack([torch.stack([c, s, z], -1), torch.stack([-s, c, z], -1)], 1)
    rot = F.grid_sample(xc, F.affine_grid(fwd, xc.shape, align_corners=False), align_corners=False)
    K = int(min(N - 1, 3 * tau))
    k = torch.exp(-torch.arange(K, device=x.device, dtype=x.dtype) / tau).flip(0).view(1, 1, 1, K)
    acc = F.conv2d(F.pad(rot, (K - 1, 0, 0, 0)), k)                                       # causal along +u
    back = F.grid_sample(acc, F.affine_grid(bwd, acc.shape, align_corners=False), align_corners=False)
    rel = -back[..., ph // 2:ph // 2 + H, pw // 2:pw // 2 + W]
    return rel - gblur(rel, 4.0)          # drop the low-frequency comet tails of the leaky integral


@torch.no_grad()
def estimate_light(flat: torch.Tensor, cfg: FeatureConfig = FeatureConfig()) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate light azimuth (radians, image coords, y down) and confidence in [0,1] per batch item.

    ``flat`` is (B,1,H,W) in [-1,1]-ish. Axis from doubled-angle gradient statistics, sign from dipole skew.
    """
    g = gblur(flat, 1.2) - gblur(flat, 3.0)               # dot-scale band only
    gx, gy = _grad(g)
    B, _, H, W = flat.shape
    nrm = gx * gx + gy * gy + 1e-8
    c2, s2 = (gx * gx - gy * gy) / nrm, (2 * gx * gy) / nrm   # unit doubled-angle vectors
    mag = torch.sqrt(nrm)
    T = 40                                                  # tile vote: robust to binding / text / shadows
    if min(H, W) < 2 * T:
        T = max(8, min(H, W) // 2)
    en = F.avg_pool2d(mag, T, T)                            # tile energy
    cw = F.avg_pool2d(mag * c2, T, T)
    sw = F.avg_pool2d(mag * s2, T, T)
    thetas, confs = [], []
    for b_ in range(B):
        e = en[b_].flatten()
        lo, hi = torch.quantile(e, 0.65), torch.quantile(e, 0.96)
        sel = (e >= lo) & (e <= hi)
        cv_, sv_ = cw[b_].flatten()[sel], sw[b_].flatten()[sel]
        n = torch.sqrt(cv_ ** 2 + sv_ ** 2) + 1e-8
        C_, S_ = (cv_ / n).sum(), (sv_ / n).sum()
        thetas.append(0.5 * torch.atan2(S_, C_))
        confs.append(torch.sqrt(C_ ** 2 + S_ ** 2) / max(int(sel.sum()), 1))
    theta, conf = torch.stack(thetas), torch.stack(confs)
    # sign: raised dots must give the heavier positive tail of the dipole response
    dp = _dipole(flat, theta, cfg)
    dp = dp - dp.mean((1, 2, 3), keepdim=True)
    skew = (dp ** 3).mean((1, 2, 3))
    theta = torch.where(skew < 0, theta + np.pi, theta)
    theta = torch.atan2(torch.sin(theta), torch.cos(theta))
    return theta, conf


def compute_features(flat_u8: torch.Tensor, theta: torch.Tensor | None = None,
                     cfg: FeatureConfig = FeatureConfig()) -> tuple[torch.Tensor, torch.Tensor]:
    """(B,1,H,W) uint8/float gray in 0..255 -> ((B,8,H,W) features, theta (B,)).

    Pass ``theta`` to reuse a page-level light estimate for crops.
    """
    x = flat_u8.float() / 127.5 - 1.0
    if theta is None:
        theta, _ = estimate_light(x, cfg)
    if not cfg.micro_shadow:
        out = torch.zeros(x.shape[0], N_CHANNELS, *x.shape[2:], device=x.device)
        out[:, 0:1] = x
        return out, theta
    s1 = gblur(x, 1.0)
    dog_f = s1 - gblur(x, 2.0)
    dog_c = gblur(x, 2.0) - gblur(x, 4.0)
    gx, gy = _grad(gblur(x, 1.3))
    ct, st = torch.cos(theta).view(-1, 1, 1, 1), torch.sin(theta).view(-1, 1, 1, 1)
    gu, gv = gx * ct + gy * st, -gx * st + gy * ct   # light-frame gradients
    dip = _dipole(x, theta, cfg)
    rel = relief_map(x, theta, cfg.relief_tau)
    mu = gblur(x, 8.0)
    lcn = (x - mu) / torch.sqrt(gblur((x - mu) ** 2, 8.0) + 1e-3)
    if not cfg.polarity:
        gu, gv, dip, rel = gu.abs(), gv.abs(), dip.abs(), rel.abs()
    # fixed gains bring every channel to ~unit scale (measured on flattened train pages)
    out = torch.cat([x, dog_f * 8, dog_c * 8, gu * 12, gv * 12, dip * 6, rel * REL_GAIN, lcn * 0.5], 1)
    return out, theta


def features_np(flat: np.ndarray, cfg: FeatureConfig = FeatureConfig(), theta: float | None = None,
                device: str = "cpu") -> tuple[np.ndarray, float]:
    """NumPy convenience wrapper: (H,W) uint8 -> ((8,H,W) float32, theta)."""
    t = torch.from_numpy(flat)[None, None].to(device)
    th = None if theta is None else torch.tensor([theta], device=device, dtype=torch.float32)
    f, th = compute_features(t, th, cfg)
    return f[0].cpu().numpy(), float(th[0])
