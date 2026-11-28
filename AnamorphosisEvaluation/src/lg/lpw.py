"""Laplacian Pyramid Warping (LookingGlass, Sec. 4.2 / App. A), own implementation.

Tensors are (B, C, H, W) float32.  A view is given by ``uv`` (Hv, Wv, 2) in
[0,1] canonical coordinates and ``valid`` (Hv, Wv).

forward:  y = pi(x)   -- sample the Gaussian pyramid of x at the per-pixel
          level of detail (LOD) given by the warp Jacobian (Eq. 9), trilinear
          between the two nearest levels.
inverse:  pi^{-1}(y)   -- Eq. 10: the gradient of 1/2||pi(G) - y||^2 w.r.t. the
          (zero) Gaussian pyramid G scatters y into every pyramid level it was
          sampled from; dividing by the scattered weights (an extra all-ones
          channel) gives per-level values P_l and coverage masks M_l.
          Holes are imputed (P*) and turned into masked Laplacian bands
          (Eq. 11, telescoping form):  L_l = M_l * (P*_l - up(P*_{l+1})).
blend:    per-level masked average of the views' Laplacian bands (Eq. 12/13)
          mixed with the magnitude-weighted average (Eq. 14/15), then collapse.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

_K = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def blur(x: torch.Tensor) -> torch.Tensor:
    c = x.shape[1]
    k = _K.to(x)
    kx = k.view(1, 1, 1, 5).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, 5, 1).repeat(c, 1, 1, 1)
    x = F.pad(x, (2, 2, 0, 0), mode="replicate")
    x = F.conv2d(x, kx, groups=c)
    x = F.pad(x, (0, 0, 2, 2), mode="replicate")
    return F.conv2d(x, ky, groups=c)


def up(x: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _up_adjoint(x: torch.Tensor) -> torch.Tensor:
    """Adjoint (transpose) of 2x bilinear ``up``: fine (H,W) -> coarse (H/2,W/2)."""
    h, w = x.shape[-2:]
    with torch.enable_grad():
        z = torch.zeros(*x.shape[:-2], (h + 1) // 2, (w + 1) // 2, device=x.device,
                        dtype=x.dtype, requires_grad=True)
        y = up(z, (h, w))
        (g,) = torch.autograd.grad(y, z, grad_outputs=x)
    return g


def down(x: torch.Tensor) -> torch.Tensor:
    """Normalised adjoint of ``up`` (a [1,3,3,1]/8 filter with border
    renormalisation).  Using the adjoint keeps the Gaussian pyramid used by
    the forward warp consistent with the gradient scatter used by the inverse
    warp, so identity / flip round trips are exact."""
    num = _up_adjoint(x)
    den = _up_adjoint(torch.ones_like(x[:, :1]))
    return num / den


def gaussian_pyramid(x: torch.Tensor, levels: int):
    g = [x]
    for _ in range(levels - 1):
        g.append(down(g[-1]))
    return g


def laplacian_pyramid(x: torch.Tensor, levels: int):
    g = gaussian_pyramid(x, levels)
    lap = [g[i] - up(g[i + 1], g[i].shape[-2:]) for i in range(levels - 1)]
    lap.append(g[-1])
    return lap


def collapse(lap):
    x = lap[-1]
    for l in reversed(lap[:-1]):
        x = up(x, l.shape[-2:]) + l
    return x


# ----------------------------------------------------------------------------
# warp description
# ----------------------------------------------------------------------------

class Warp:
    """Pre-computed sampling data for one view at a given canonical / view
    resolution.  ``levels`` = number of pyramid levels (1 -> plain warp)."""

    def __init__(self, uv: np.ndarray, valid: np.ndarray, canon_res: int, levels: int,
                 device, interp: str = "trilinear"):
        self.levels = levels
        self.canon_res = canon_res
        self.interp = interp
        self.vres = uv.shape[:2]
        uv_t = torch.from_numpy(uv).float()
        self.grid = (uv_t * 2 - 1).unsqueeze(0).to(device)          # (1,Hv,Wv,2)
        self.valid = torch.from_numpy(valid).float()[None, None].to(device)
        self.lod = torch.from_numpy(self._lod(uv, valid, canon_res)).float()[None, None].to(device)
        self.identity = False

    @staticmethod
    def _lod(uv, valid, canon_res):
        """Eq. 9 with uv in canonical pixels per view pixel."""
        u = uv[..., 0] * canon_res
        v = uv[..., 1] * canon_res
        # forward differences, fall back to backward at the border / invalid
        def d(a, axis):
            g = np.gradient(a, axis=axis)
            return g
        du_dx, du_dy = d(u, 1), d(u, 0)
        dv_dx, dv_dy = d(v, 1), d(v, 0)
        s = np.maximum(np.hypot(du_dx, du_dy), np.hypot(dv_dx, dv_dy))
        s = np.where(valid, s, 1.0)
        s = np.nan_to_num(s, nan=1.0, posinf=1.0)
        return np.log2(np.maximum(s, 1e-6))

    def level_weights(self):
        """(1, L, Hv, Wv) weights of each pyramid level per view pixel."""
        L = self.levels
        lod = self.lod.clamp(0, L - 1)
        if L == 1:
            return torch.ones_like(lod)
        if self.interp == "nearest":
            idx = lod.round().long()
            return F.one_hot(idx[:, 0], L).permute(0, 3, 1, 2).float()
        lo = lod.floor()
        w_hi = lod - lo
        lo = lo.long()
        hi = (lo + 1).clamp(max=L - 1)
        w = torch.zeros(lod.shape[0], L, *lod.shape[-2:], device=lod.device)
        w.scatter_add_(1, lo, 1 - w_hi)
        w.scatter_add_(1, hi, w_hi)
        return w


def sample_pyramid(g, warp: Warp, mode: str = "bilinear"):
    """y = sum_l w_l * grid_sample(G_l)."""
    w = warp.level_weights()
    B = g[0].shape[0]
    grid = warp.grid.expand(B, -1, -1, -1)
    out = 0
    for l, gl in enumerate(g):
        s = F.grid_sample(gl, grid, mode=mode, padding_mode="zeros", align_corners=False)
        out = out + s * w[:, l:l + 1]
    return out * warp.valid


def forward_warp(x: torch.Tensor, warp: Warp, fill: float = 0.0):
    if warp.identity:
        return x
    g = gaussian_pyramid(x, warp.levels)
    y = sample_pyramid(g, warp)
    if fill != 0.0:
        y = y + fill * (1 - warp.valid)
    return y


def _impute(p: torch.Tensor, m: torch.Tensor):
    """Fill holes (m == 0) with values pulled from coarser scales (push-pull)."""
    stack = [(p * m, m)]
    while min(stack[-1][0].shape[-2:]) > 1:
        a, b = stack[-1]
        stack.append((F.avg_pool2d(a, 2, ceil_mode=True), F.avg_pool2d(b, 2, ceil_mode=True)))
    a, b = stack[-1]
    filled = a / b.clamp(min=1e-8)
    for a, b in reversed(stack[:-1]):
        val = a / b.clamp(min=1e-8)
        coarse = F.interpolate(filled, size=a.shape[-2:], mode="bilinear", align_corners=False)
        filled = torch.where(b > 1e-6, val, coarse)
    return filled


def inverse_warp(y: torch.Tensor, warp: Warp, mask_thresh: float = 0.05):
    """Returns (laplacian bands, masks) in canonical space (lists, fine->coarse)."""
    B, C, _, _ = y.shape
    if warp.identity:
        lap = laplacian_pyramid(y, warp.levels)
        return lap, [torch.ones_like(l[:, :1]) for l in lap]
    R = warp.canon_res
    shapes = []
    h = R
    for _ in range(warp.levels):
        shapes.append(h)
        h = h // 2
    with torch.enable_grad():
        # Laplacian -> Gaussian reparameterisation: the sampled Gaussian level
        # G_l = lap_l + up(G_{l+1}) depends on every coarser band, so the
        # gradient reaches all levels (fine scatters are pushed to coarser ones
        # through up^T).
        params = [torch.zeros(B, C + 1, s, s, device=y.device, requires_grad=True) for s in shapes]
        g = [None] * len(params)
        g[-1] = params[-1]
        for l in range(len(params) - 2, -1, -1):
            g[l] = params[l] + up(g[l + 1], (shapes[l], shapes[l]))
        out = sample_pyramid(g, warp)
        target = torch.cat([y, torch.ones_like(y[:, :1])], 1) * warp.valid
        (out * target).sum().backward()
    laps, masks = [], []
    P, M = [], []
    for prm in params:
        gr = prm.grad
        wsum = gr[:, C:]
        m = (wsum > mask_thresh).float()
        p = gr[:, :C] / wsum.clamp(min=1e-8) * m
        P.append(_impute(p, m))
        M.append(m)
    L = warp.levels
    for l in range(L):
        band = P[l] - up(P[l + 1], P[l].shape[-2:]) if l < L - 1 else P[l]
        laps.append(band * M[l])
        masks.append(M[l])
    return laps, masks


def blend(laps_list, masks_list, alpha: float = 0.0, weights=None):
    """Per-level blending of several views' Laplacian bands (Eq. 13-15).

    weights[i] is either a scalar (same weight on every level) or a list of
    per-level weights, finest level first (AN_v2: band-wise view weights)."""
    n = len(laps_list)
    weights = weights or [1.0] * n
    out = []
    for l in range(len(laps_list[0])):
        num = 0
        den = 0
        vnum = 0
        vden = 0
        for i in range(n):
            wi = weights[i]
            wl = wi[min(l, len(wi) - 1)] if isinstance(wi, (list, tuple)) else wi
            x, m = laps_list[i][l], masks_list[i][l] * wl
            num = num + x * m
            den = den + m
            vnum = vnum + x.abs() * x * m
            vden = vden + x.abs() * m
        avg = num / den.clamp(min=1e-8)
        if alpha > 0:
            vavg = vnum / vden.clamp(min=1e-8)
            avg = avg + alpha * (vavg - avg)
        out.append(avg)
    return collapse(out)


def make_identity(canon_res: int, levels: int, device):
    uv = np.zeros((canon_res, canon_res, 2), np.float32)
    w = Warp(uv, np.ones((canon_res, canon_res), bool), canon_res, levels, device)
    w.identity = True
    return w


def default_levels(res: int, min_size: int = 16) -> int:
    return int(math.log2(res // min_size)) + 1
