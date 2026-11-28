"""AN_v6: generic mirror ray tracer (cylinder / faceted prism / cone / pyramid).

Same conventions as lg/geometry.py: the print covers [-1, 1]^2 on z = 0,
+x = image right, +y = image up (v = (1 - y) / 2), +z up.  A view is a UV map
(H, W, 2) into the print plus a validity mask.

Mirrors (axis at the centre of the print):
  cyl    smooth cylinder, radius R
  prism  N-sided vertical prism (circumradius R); face 0 faces the az=0 viewer
         (normal -y).  Inside one face the mirror is FLAT, at an edge the normal
         jumps by 360/N deg -> neighbouring strips of the mirror picture come from
         print regions separated by an unseen wedge ("real fragments").
  cone   cone of base radius R and surface slope beta, seen from straight above
  pyr    N-sided pyramid (circumradius R, face slope beta), seen from above

Viewers:
  side   at azimuth az, elevation e (as AN_v3/v4: dist 5, looks at z = 0.5,
         fov 22, square window = crop * visible mirror width)
  top    straight above the apex, square window inscribed in the base
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from .geometry import _camera_rays, _hit_plane, _plane_to_uv, _reflect, _normalize


# ----------------------------------------------------------------------------- mirrors
@dataclass
class Mirror:
    kind: str = "cyl"        # cyl | prism | cone | pyr
    n: int = 0               # facets (prism / pyr)
    radius: float = 0.25     # circumradius (cyl / prism / cone base / pyr base)
    height: float = 1.6      # cyl / prism
    slope_deg: float = 60.0  # cone / pyr
    phase_deg: float = -90.0  # direction of facet 0's normal (-90 = -y, faces the az=0 viewer)

    def apex(self):
        a = self.radius * (math.cos(math.pi / self.n) if self.kind == "pyr" else 1.0)
        return a * math.tan(math.radians(self.slope_deg))


def _facet_normals(m: Mirror):
    th = math.radians(m.phase_deg) + 2 * math.pi * np.arange(m.n) / m.n
    return np.stack([np.cos(th), np.sin(th)], -1)          # (N, 2) outward, horizontal


def _convex_hit(o, d, planes, offs, mirror_face):
    """Ray vs convex polytope {p : planes @ p <= offs}.  Returns t, normal, ok, face."""
    dn = d @ planes.T                       # (..., K)
    on = o @ planes.T
    with np.errstate(divide="ignore", invalid="ignore"):
        tk = (offs - on) / dn
    enter = np.where(dn < 0, tk, -np.inf)
    leave = np.where(dn > 0, tk, np.inf)
    # parallel to a plane and outside it -> miss
    outside_par = ((dn == 0) & (on > offs)).any(-1)
    t_in = enter.max(-1)
    t_out = leave.min(-1)
    face = enter.argmax(-1)
    ok = (t_in < t_out) & (t_in > 1e-6) & ~outside_par & mirror_face[face]
    return np.where(ok, t_in, np.inf), planes[face], ok, face


def mirror_hit(o, d, m: Mirror):
    """Returns t, unit normal (..., 3), ok, facet id (or -1)."""
    if m.kind == "cyl":
        ox, oy = o[..., 0], o[..., 1]
        dx, dy = d[..., 0], d[..., 1]
        a = dx * dx + dy * dy
        b = 2 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - m.radius ** 2
        disc = b * b - 4 * a * c
        ok = disc > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (-b - np.sqrt(np.where(ok, disc, 0))) / (2 * a)
        z = o[..., 2] + t * d[..., 2]
        ok &= (t > 0) & (z >= 0) & (z <= m.height)
        p = o + np.where(ok, t, 0)[..., None] * d
        nrm = np.zeros_like(p)
        nrm[..., :2] = p[..., :2]
        return np.where(ok, t, np.inf), _normalize(nrm + 1e-12), ok, np.full(ok.shape, -1)
    if m.kind == "cone":
        k = math.tan(math.radians(m.slope_deg))
        h = m.radius * k
        ox, oy, oz = o[..., 0], o[..., 1], o[..., 2]
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        a = dx * dx + dy * dy - (dz / k) ** 2
        b = 2 * (ox * dx + oy * dy) + 2 * (h - oz) * dz / k ** 2
        c = ox * ox + oy * oy - ((h - oz) / k) ** 2
        disc = b * b - 4 * a * c
        okd = disc >= 0
        sq = np.sqrt(np.where(okd, disc, 0))
        best = np.full(o.shape[:-1], np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            for t in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)):
                z = oz + t * dz
                g = okd & (t > 1e-6) & (z >= 0) & (z <= h)
                best = np.where(g & (t < best), t, best)
        ok = np.isfinite(best)
        p = o + np.where(ok, best, 0)[..., None] * d
        rho = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) + 1e-12
        sb, cb = math.sin(math.atan(k)), math.cos(math.atan(k))
        nrm = np.stack([p[..., 0] / rho * sb, p[..., 1] / rho * sb, np.full_like(rho, cb)], -1)
        return best, nrm, ok, np.full(ok.shape, -1)
    nh = _facet_normals(m)
    a = m.radius * math.cos(math.pi / m.n)                   # apothem
    if m.kind == "prism":
        planes = np.concatenate([np.c_[nh, np.zeros(m.n)], [[0, 0, 1.0], [0, 0, -1.0]]])
        offs = np.concatenate([np.full(m.n, a), [m.height, 0.0]])
    elif m.kind == "pyr":
        b = math.radians(m.slope_deg)
        planes = np.concatenate([np.c_[nh * math.sin(b), np.full(m.n, math.cos(b))], [[0, 0, -1.0]]])
        offs = np.concatenate([np.full(m.n, a * math.sin(b)), [0.0]])
    else:
        raise ValueError(m.kind)
    mf = np.zeros(len(planes), bool)
    mf[:m.n] = True
    t, nrm, ok, face = _convex_hit(o, d, planes, offs, mf)
    return t, nrm, ok, np.where(ok, face, -1)


def _rot(x, y, az):
    if az % 360 == 0:
        return x, y
    a = math.radians(az)
    return math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y


def _trace(o, d, m: Mirror):
    t, nrm, ok, face = mirror_hit(o, d, m)
    p = o + np.where(ok, t, 0)[..., None] * d
    x, y, okp = _hit_plane(p, _reflect(d, nrm))
    return x, y, ok & okp, ok, face


# ----------------------------------------------------------------------------- viewers
@dataclass
class Side:
    az: float = 0.0
    elev: float = 40.0
    dist: float = 5.0
    target_z: float = 0.5
    fov: float = 22.0
    crop: float = 0.5

    def eye(self):
        return np.array([0.0, -self.dist, self.target_z + self.dist * math.tan(math.radians(self.elev))])


def side_window(m: Mirror, s: Side, probe=768):
    eye = s.eye()
    tgt = np.array([0.0, 0.0, s.target_z])
    o, d = _camera_rays(eye, tgt, s.fov, probe)
    x, y, good, onm, _ = _trace(o, d, m)
    good &= _plane_to_uv(x, y)[2]
    xs = -1 + (np.arange(probe) + 0.5) / probe * 2
    cols = np.where(onm.any(0))[0]
    cx = 0.5 * (xs[cols[0]] + xs[cols[-1]])
    half = 0.5 * (xs[cols[-1]] - xs[cols[0]]) * s.crop
    ys = 1 - (np.arange(probe) + 0.5) / probe * 2
    colmask = (xs >= cx - half) & (xs <= cx + half)
    rows = np.where(good[:, colmask].all(1))[0]
    if len(rows) == 0 or ys[rows[0]] - ys[rows[-1]] < 2 * half:
        raise RuntimeError("no valid square window; reduce crop")
    mid = 0.5 * (ys[rows[0]] + ys[rows[-1]])
    return (cx - half, cx + half, mid - half, mid + half)


def side_uv(res, m: Mirror, s: Side, return_face=False):
    win = side_window(m, Side(**{**asdict(s), "az": 0.0}))
    o, d = _camera_rays(s.eye(), np.array([0.0, 0.0, s.target_z]), s.fov, res, win)
    x, y, ok, _, face = _trace(o, d, m)
    x, y = _rot(x, y, s.az)
    u, v, inside = _plane_to_uv(x, y)
    out = np.stack([u, v], -1).astype(np.float32), ok & inside
    return out + (face,) if return_face else out


def _top_rays(res, half, height):
    xs = (-1 + (np.arange(res) + 0.5) / res * 2) * half / height
    X, Y = np.meshgrid(xs, -xs, indexing="xy")
    d = _normalize(np.stack([X, Y, -np.ones_like(X)], -1))
    return np.broadcast_to(np.array([0.0, 0.0, height]), d.shape).copy(), d


def top_uv(res, m: Mirror, height=6.0, frac=0.98, return_face=False):
    """Square window inscribed in the base (circle for the cone, the inner
    circle of the polygon for a pyramid)."""
    r_in = m.radius * (math.cos(math.pi / m.n) if m.kind == "pyr" else 1.0)
    half = r_in * frac / math.sqrt(2)
    if m.kind == "pyr" and m.n == 4:
        half = r_in * frac                      # axis-aligned square base: use it all
    o, d = _top_rays(res, half, height)
    x, y, ok, _, face = _trace(o, d, m)
    u, v, inside = _plane_to_uv(x, y)
    out = np.stack([u, v], -1).astype(np.float32), ok & inside
    return out + (face,) if return_face else out


# ----------------------------------------------------------------------------- scenes (figures)
def side_scene_uv(res, m: Mirror, s: Side, fov=24.0, mirror_height=0.75):
    m2 = Mirror(**{**asdict(m), "height": mirror_height}) if m.kind in ("cyl", "prism") else m
    o, d = _camera_rays(s.eye(), np.array([0.0, -0.45, 0.3]), fov, res)
    xr, yr, okr, onm, _ = _trace(o, d, m2)
    xd, yd, okd = _hit_plane(o, d)
    x, y = np.where(onm, xr, xd), np.where(onm, yr, yd)
    x, y = _rot(x, y, s.az)
    u, v, inside = _plane_to_uv(x, y)
    return np.stack([u, v], -1).astype(np.float32), np.where(onm, okr, okd) & inside, onm


def top_scene_uv(res, m: Mirror, height=6.0):
    o, d = _top_rays(res, 1.05, height)
    xr, yr, okr, onm, _ = _trace(o, d, m)
    xd, yd, okd = _hit_plane(o, d)
    x, y = np.where(onm, xr, xd), np.where(onm, yr, yd)
    u, v, inside = _plane_to_uv(x, y)
    return np.stack([u, v], -1).astype(np.float32), np.where(onm, okr, okd) & inside, onm


# ----------------------------------------------------------------------------- names
def parse(name):
    """'m:<kind>:<n>:<radius>:<slope>:<view>' with view = top | s<crop>@<az>.
    e.g. m:prism:8:0.25:0:s0.5@90 (prisme = edge towards the viewer), m:cone:0:0.33:60:top, m:pyr:4:0.33:60:top"""
    _, kind, n, r, sl, view = name.split(":")
    phase = -90.0
    if kind == "prisme":                       # edge (not a face) towards the az=0 viewer
        kind, phase = "prism", -90.0 + 180.0 / int(n)
    m = Mirror(kind=kind, n=int(n), radius=float(r), slope_deg=float(sl) if float(sl) else 60.0, phase_deg=phase)
    if view == "top":
        return m, None
    crop, az = view[1:].split("@")
    return m, Side(az=float(az), crop=float(crop))


def view_uv(name, res, return_face=False):
    m, s = parse(name)
    return top_uv(res, m, return_face=return_face) if s is None else side_uv(res, m, s, return_face=return_face)


def scene_uv(name, res):
    m, s = parse(name)
    return top_scene_uv(res, m) if s is None else side_scene_uv(res, m, s)
