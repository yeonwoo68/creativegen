"""AN_v7: the cylinder-mirror view of the LookingGlass paper (Fig. 24-26, p. 19-21).

Paper layout (read off its figures): one viewer, the cylinder stands near the
far (top) edge of the print, the mirror picture is the camera image framed on
the cylinder's full silhouette width, black where the reflected ray misses the
print or the ray misses the mirror.  Print convention as everywhere in this
repo: z = 0, [-1, 1]^2, +y = image up, v = (1 - y) / 2.

The free parameters are fitted to the 14 (identity, mirror) image pairs of the
paper's page 20 by fit_geometry.py; name format for make_view:
    "pc:<r>:<cy>:<elev>:<dist>:<h>:<zc>"
"""
import math
from dataclasses import dataclass, asdict

import numpy as np

from .geometry import _camera_rays, _hit_plane, _normalize, _plane_to_uv, _reflect


@dataclass
class PaperCyl:
    r: float = 0.35          # radius (print half-width = 1)
    cy: float = 0.6          # axis position (+y = top of the print)
    elev: float = 30.0       # viewer elevation (deg) seen from the look-at point
    dist: float = 6.0        # viewer distance from the look-at point
    h: float = 1.2           # cylinder height
    zc: float = 0.5          # look-at height on the axis = vertical centre of the window
    fov: float = 50.0        # probe field of view (only needs to contain the cylinder)

    def name(self):
        return "pc:" + ":".join(f"{v:.4g}" for v in (self.r, self.cy, self.elev, self.dist, self.h, self.zc))


def parse(name):
    a = [float(x) for x in name.split(":")[1:]]
    return PaperCyl(*a)


def _eye(p):
    e = math.radians(p.elev)
    tgt = np.array([0.0, p.cy, p.zc])
    return tgt + p.dist * np.array([0.0, -math.cos(e), math.sin(e)]), tgt


def _hit(o, d, p):
    ox, oy = o[..., 0], o[..., 1] - p.cy
    dx, dy = d[..., 0], d[..., 1]
    a = dx * dx + dy * dy
    b = 2 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - p.r ** 2
    disc = b * b - 4 * a * c
    ok = disc > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(np.where(ok, disc, 0))) / (2 * a)
    z = o[..., 2] + t * d[..., 2]
    ok &= (t > 0) & (z >= 0) & (z <= p.h)
    return np.where(ok, t, 0.0), ok


def window(p, probe=160):
    eye, tgt = _eye(p)
    o, d = _camera_rays(eye, tgt, p.fov, probe)
    _, ok = _hit(o, d, p)
    cols = np.where(ok.any(0))[0]
    if len(cols) == 0:
        return None
    xs = -1 + (np.arange(probe) + 0.5) / probe * 2
    xl, xr = xs[cols[0]] - 1 / probe, xs[cols[-1]] + 1 / probe
    s = (xr - xl) / 2
    return ((xl + xr) / 2 - s, (xl + xr) / 2 + s, -s, s)


def render(p, res):
    """UV map (res, res, 2) into the print and validity mask of the mirror picture."""
    win = window(p)
    if win is None:
        return np.zeros((res, res, 2), np.float32), np.zeros((res, res), bool)
    eye, tgt = _eye(p)
    o, d = _camera_rays(eye, tgt, p.fov, res, win)
    t, ok = _hit(o, d, p)
    q = o + t[..., None] * d
    n = np.zeros_like(q)
    n[..., 0], n[..., 1] = q[..., 0], q[..., 1] - p.cy
    n = _normalize(n + 1e-12)
    x, y, okp = _hit_plane(q, _reflect(d, n))
    u, v, inside = _plane_to_uv(x, y)
    return np.stack([u, v], -1).astype(np.float32), ok & okp & inside


def scene(p, res, fov_scale=1.9):
    """Computed scene from the same viewer: the print with the cylinder on it.
    Returns (uv, valid, on_mirror): where on_mirror the uv is the reflection."""
    win = window(p)
    eye, tgt = _eye(p)
    s = (win[1] - win[0]) / 2 * fov_scale
    cx = (win[0] + win[1]) / 2
    o, d = _camera_rays(eye, tgt, p.fov, res, (cx - s, cx + s, -s * 0.75, s * 1.25))
    t, okc = _hit(o, d, p)
    q = o + t[..., None] * d
    n = np.zeros_like(q)
    n[..., 0], n[..., 1] = q[..., 0], q[..., 1] - p.cy
    n = _normalize(n + 1e-12)
    xr, yr, okr = _hit_plane(q, _reflect(d, n))
    ur, vr, inr = _plane_to_uv(xr, yr)
    xp, yp, okp = _hit_plane(o, d)
    up, vp, inp = _plane_to_uv(xp, yp)
    # the print behind the cylinder (or under it) is hidden
    behind = (np.hypot(xp, yp - p.cy) < p.r)
    # cap (lid) seen from above: drawn dark by the caller
    with np.errstate(divide="ignore", invalid="ignore"):
        tc = (p.h - o[..., 2]) / d[..., 2]
    pc_ = o + np.where(np.isfinite(tc), tc, 0)[..., None] * d
    cap = (tc > 0) & (np.hypot(pc_[..., 0], pc_[..., 1] - p.cy) <= p.r)
    okc = okc & ~cap
    u = np.where(okc, ur, up)
    v = np.where(okc, vr, vp)
    valid = np.where(okc, okr & inr, okp & inp & ~behind) & ~cap
    return np.stack([u, v], -1).astype(np.float32), valid, okc | cap, cap


def footprint_stats(p, res=512):
    """How many print pixels (of a 1024 print) feed the mirror picture."""
    uv, val = render(p, res)
    N = 1024
    m = np.zeros((N, N), bool)
    m[(uv[..., 1][val] * N).astype(int).clip(0, N - 1), (uv[..., 0][val] * N).astype(int).clip(0, N - 1)] = True
    from scipy import ndimage
    m = ndimage.binary_closing(m, iterations=3)
    return {"print_frac": float(m.mean()), "mirror_valid_frac": float(val.mean()),
            "print_px_per_mirror_px": float(m.sum() / (val.mean() * N * N))}


__all__ = ["PaperCyl", "parse", "render", "scene", "window", "footprint_stats", "asdict"]
