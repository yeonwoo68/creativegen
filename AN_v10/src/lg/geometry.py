"""View geometry for LookingGlass-style anamorphoses.

Every view is described by a UV map ``uv`` of shape (H, W, 2) with values in
[0, 1] giving, for each pixel of the *view image*, the coordinate in the
*canonical image* (the printed picture) that this pixel sees, plus a boolean
``valid`` mask (H, W).  Coordinates: u = x / width (left->right),
v = y / height (top->bottom) of the canonical image.

World frame for the mirror views (units: half the side of the print):
    the print lies on the plane z = 0 and covers [-1, 1] x [-1, 1];
    +x is image right, +y is image *up* (v = (1 - y) / 2), +z points up.
Mirror views are rendered by a tiny analytic ray tracer (camera ray ->
mirror -> reflected ray -> print plane), all written by us.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


# ----------------------------------------------------------------------------
# simple 2D views
# ----------------------------------------------------------------------------

def _grid(res: int):
    s = (np.arange(res) + 0.5) / res
    u, v = np.meshgrid(s, s, indexing="xy")
    return u, v


def identity_uv(res: int):
    u, v = _grid(res)
    return np.stack([u, v], -1).astype(np.float32), np.ones((res, res), bool)


def flip_uv(res: int):
    """Vertical flip (image turned upside down)."""
    u, v = _grid(res)
    return np.stack([u, 1.0 - v], -1).astype(np.float32), np.ones((res, res), bool)


def rotate_uv(res: int, deg: float):
    """Rotation about the centre; pixels that fall outside become invalid."""
    u, v = _grid(res)
    a = math.radians(deg)
    x, y = u - 0.5, v - 0.5
    su = math.cos(a) * x - math.sin(a) * y + 0.5
    sv = math.sin(a) * x + math.cos(a) * y + 0.5
    valid = (su >= 0) & (su <= 1) & (sv >= 0) & (sv <= 1)
    return np.stack([su, sv], -1).astype(np.float32), valid


# ----------------------------------------------------------------------------
# camera helpers
# ----------------------------------------------------------------------------

def _normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _look_at(eye, target, up=(0.0, 0.0, 1.0)):
    f = _normalize(np.asarray(target, float) - np.asarray(eye, float))
    r = _normalize(np.cross(f, np.asarray(up, float)))
    u = np.cross(r, f)
    return f, r, u


def _camera_rays(eye, target, fov_deg, res, window=(-1, 1, -1, 1)):
    """Pinhole rays. ``window`` = (x0, x1, y0, y1) in normalised screen
    coordinates (the full field of view is [-1, 1]^2); it lets us crop a
    sub-window at full resolution.  Row 0 is the top of the image."""
    f, r, u = _look_at(eye, target)
    t = math.tan(math.radians(fov_deg) / 2)
    x0, x1, y0, y1 = window
    xs = x0 + (np.arange(res) + 0.5) / res * (x1 - x0)
    ys = y1 - (np.arange(res) + 0.5) / res * (y1 - y0)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    d = f[None, None] + t * X[..., None] * r[None, None] + t * Y[..., None] * u[None, None]
    d = _normalize(d)
    o = np.broadcast_to(np.asarray(eye, float), d.shape).copy()
    return o, d


def _hit_plane(o, d):
    """Intersect rays with z = 0. Returns (x, y, ok)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[..., 2] / d[..., 2]
    ok = (d[..., 2] < 0) & (t > 0)
    p = o + np.where(ok, t, 0)[..., None] * d
    return p[..., 0], p[..., 1], ok


def _plane_to_uv(x, y):
    u = (x + 1) / 2
    v = (1 - y) / 2
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    return u, v, inside


def _reflect(d, n):
    return d - 2 * np.sum(d * n, -1, keepdims=True) * n


# ----------------------------------------------------------------------------
# cylindrical mirror
# ----------------------------------------------------------------------------

@dataclass
class CylinderSetup:
    cx: float = 0.0          # cylinder axis position on the print
    cy: float = 0.35
    radius: float = 0.30
    height: float = 1.6
    eye_dist: float = 5.0    # horizontal distance from the axis (viewer on -y side)
    eye_elev_deg: float = 40.0  # elevation of the viewer seen from the target
    target_z: float = 0.50   # point on the axis the viewer looks at
    fov_deg: float = 22.0
    crop_frac_w: float = 0.65  # fraction of the visible cylinder width used by the view
    # AN_v3: direction of the viewer around the axis.  0 = viewer on the -y side
    # (below the print in image coordinates), 90 = +x side (right), 180 = +y
    # (above), 270 = -x (left).  The mirror is rotationally symmetric, so a
    # viewer at azimuth a sees the az=0 geometry rotated by a about the axis.
    az_deg: float = 0.0


def _cyl_hit(o, d, s: CylinderSetup):
    """Ray / cylinder (side wall only) intersection; returns t, ok."""
    ox, oy = o[..., 0] - s.cx, o[..., 1] - s.cy
    dx, dy = d[..., 0], d[..., 1]
    a = dx * dx + dy * dy
    b = 2 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - s.radius ** 2
    disc = b * b - 4 * a * c
    ok = disc > 0
    sq = np.sqrt(np.where(ok, disc, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - sq) / (2 * a)
    z = o[..., 2] + t * d[..., 2]
    ok &= (t > 0) & (z >= 0) & (z <= s.height)
    return np.where(ok, t, np.inf), ok


def _rot_about_axis(x, y, s: CylinderSetup):
    """Rotate print-plane points by az_deg about the cylinder axis."""
    if s.az_deg % 360 == 0:
        return x, y
    a = math.radians(s.az_deg)
    dx, dy = x - s.cx, y - s.cy
    return s.cx + math.cos(a) * dx - math.sin(a) * dy, s.cy + math.sin(a) * dx + math.cos(a) * dy


def _cyl_eye(s: CylinderSetup):
    e = math.radians(s.eye_elev_deg)
    return np.array([s.cx, s.cy - s.eye_dist, s.target_z + s.eye_dist * math.tan(e)])


def cylinder_window(s: CylinderSetup, probe_res: int = 768):
    """Square sub-window of the viewer's image that lies on the mirror and
    whose reflections all land on the print."""
    eye = _cyl_eye(s)
    target = np.array([s.cx, s.cy, s.target_z])
    o, d = _camera_rays(eye, target, s.fov_deg, probe_res)
    t, ok = _cyl_hit(o, d, s)
    p = o + np.where(ok, t, 0)[..., None] * d
    n = np.zeros_like(p)
    n[..., 0], n[..., 1] = p[..., 0] - s.cx, p[..., 1] - s.cy
    n = _normalize(n + 1e-12)
    rd = _reflect(d, n)
    x, y, okp = _hit_plane(p, rd)
    _, _, inside = _plane_to_uv(x, y)
    good = ok & okp & inside
    cols = np.where(ok.any(0))[0]
    xs = -1 + (np.arange(probe_res) + 0.5) / probe_res * 2
    cx_ = 0.5 * (xs[cols[0]] + xs[cols[-1]])
    half = 0.5 * (xs[cols[-1]] - xs[cols[0]]) * s.crop_frac_w
    # tallest square window centred horizontally: slide vertically, keep the
    # one fully inside ``good`` (search on the probe grid)
    ys = 1 - (np.arange(probe_res) + 0.5) / probe_res * 2
    colmask = (xs >= cx_ - half) & (xs <= cx_ + half)
    rows_good = good[:, colmask].all(1)
    side = 2 * half
    # window centred in the band of rows that are entirely good
    good_rows = np.where(rows_good)[0]
    if len(good_rows) == 0:
        raise RuntimeError("cylinder setup leaves no valid window")
    # contiguous band containing the middle of the mirror
    band_top, band_bot = ys[good_rows[0]], ys[good_rows[-1]]
    if band_top - band_bot < side:
        raise RuntimeError(f"band {band_top - band_bot:.3f} < window {side:.3f}; reduce crop")
    mid = 0.5 * (band_top + band_bot)
    return (cx_ - half, cx_ + half, mid - side / 2, mid + side / 2)


def cylinder_uv(res: int, s: CylinderSetup = CylinderSetup()):
    eye = _cyl_eye(s)
    target = np.array([s.cx, s.cy, s.target_z])
    win = cylinder_window(s)
    o, d = _camera_rays(eye, target, s.fov_deg, res, win)
    t, ok = _cyl_hit(o, d, s)
    p = o + np.where(ok, t, 0)[..., None] * d
    n = np.zeros_like(p)
    n[..., 0], n[..., 1] = p[..., 0] - s.cx, p[..., 1] - s.cy
    n = _normalize(n + 1e-12)
    x, y, okp = _hit_plane(p, _reflect(d, n))
    x, y = _rot_about_axis(x, y, s)
    u, v, inside = _plane_to_uv(x, y)
    valid = ok & okp & inside
    return np.stack([u, v], -1).astype(np.float32), valid


# ----------------------------------------------------------------------------
# conical mirror (placed at the centre, viewed from the top)
# ----------------------------------------------------------------------------

@dataclass
class ConeSetup:
    radius: float = 0.30      # base radius
    slope_deg: float = 60.0   # angle between the cone surface and the print
    eye_height: float = 6.0   # viewer straight above the apex
    square_frac: float = 0.98  # square view inscribed in the cone disc


def _cone_hit(o, d, s: ConeSetup):
    """Ray / cone surface z = (R - rho) tan(beta), 0 <= rho <= R."""
    k = math.tan(math.radians(s.slope_deg))
    h = s.radius * k
    # (x^2 + y^2) = ((h - z)/k)^2
    ox, oy, oz = o[..., 0], o[..., 1], o[..., 2]
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    a = dx * dx + dy * dy - (dz / k) ** 2
    b = 2 * (ox * dx + oy * dy) + 2 * (h - oz) * dz / k ** 2
    c = ox * ox + oy * oy - ((h - oz) / k) ** 2
    disc = b * b - 4 * a * c
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-b - sq) / (2 * a)
        t2 = (-b + sq) / (2 * a)
    best = np.full(o.shape[:-1], np.inf)
    for t in (t1, t2):
        z = oz + t * dz
        good = ok & (t > 1e-6) & (z >= 0) & (z <= h)
        best = np.where(good & (t < best), t, best)
    return best, np.isfinite(best)


def cone_uv(res: int, s: ConeSetup = ConeSetup()):
    k = math.tan(math.radians(s.slope_deg))
    eye = np.array([0.0, 0.0, s.eye_height])
    # field of view that exactly covers the cone base disc
    half = s.radius / s.eye_height
    fov = 2 * math.degrees(math.atan(half))
    w = s.square_frac / math.sqrt(2)
    # straight-down camera (look_at would be degenerate), rays built directly
    xs = (-w + (np.arange(res) + 0.5) / res * 2 * w) * half
    ys = (w - (np.arange(res) + 0.5) / res * 2 * w) * half
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    d = _normalize(np.stack([X, Y, -np.ones_like(X)], -1))
    o = np.broadcast_to(eye, d.shape).copy()
    t, ok = _cone_hit(o, d, s)
    p = o + np.where(ok, t, 0)[..., None] * d
    rho = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) + 1e-12
    n = np.stack([p[..., 0] / rho * math.sin(math.atan(k)),
                  p[..., 1] / rho * math.sin(math.atan(k)),
                  np.full_like(rho, math.cos(math.atan(k)))], -1)
    x, y, okp = _hit_plane(p, _reflect(d, n))
    u, v, inside = _plane_to_uv(x, y)
    valid = ok & okp & inside
    return np.stack([u, v], -1).astype(np.float32), valid


# ----------------------------------------------------------------------------
# full-scene render (print + mirror seen by the viewer) for figures
# ----------------------------------------------------------------------------

def cylinder_scene_uv(res: int, s: CylinderSetup = CylinderSetup(), fov_deg: float = 24.0,
                      mirror_height: float = 0.75):
    """UV map of the whole scene from the viewer's position: rays that hit
    the mirror are reflected, the others see the print directly.
    The mirror is drawn ``mirror_height`` tall (the hidden view only uses
    z in [0.04, 0.70]); the view geometry itself is unchanged.
    Returns uv, valid, mirror_mask."""
    eye = _cyl_eye(s)
    s = CylinderSetup(**{**asdict(s), "height": mirror_height})
    target = np.array([s.cx, s.cy - 0.45, 0.3])
    o, d = _camera_rays(eye, target, fov_deg, res)
    t, okc = _cyl_hit(o, d, s)
    p = o + np.where(okc, t, 0)[..., None] * d
    n = np.zeros_like(p)
    n[..., 0], n[..., 1] = p[..., 0] - s.cx, p[..., 1] - s.cy
    n = _normalize(n + 1e-12)
    xr, yr, okr = _hit_plane(p, _reflect(d, n))
    xd, yd, okd = _hit_plane(o, d)
    x = np.where(okc, xr, xd)
    y = np.where(okc, yr, yd)
    ok = np.where(okc, okr, okd)
    x, y = _rot_about_axis(x, y, s)
    # the print behind the cylinder is hidden by the cylinder
    u, v, inside = _plane_to_uv(x, y)
    valid = ok & inside
    return np.stack([u, v], -1).astype(np.float32), valid, okc


def cone_scene_uv(res: int, s: ConeSetup = ConeSetup()):
    """Top view of the whole print with the cone reflection in the middle."""
    eye = np.array([0.0, 0.0, s.eye_height])
    half = 1.05 / s.eye_height
    xs = (-1 + (np.arange(res) + 0.5) / res * 2) * half
    ys = (1 - (np.arange(res) + 0.5) / res * 2) * half
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    d = _normalize(np.stack([X, Y, -np.ones_like(X)], -1))
    o = np.broadcast_to(eye, d.shape).copy()
    t, okc = _cone_hit(o, d, s)
    k = math.tan(math.radians(s.slope_deg))
    p = o + np.where(okc, t, 0)[..., None] * d
    rho = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) + 1e-12
    n = np.stack([p[..., 0] / rho * math.sin(math.atan(k)),
                  p[..., 1] / rho * math.sin(math.atan(k)),
                  np.full_like(rho, math.cos(math.atan(k)))], -1)
    xr, yr, okr = _hit_plane(p, _reflect(d, n))
    xd, yd, okd = _hit_plane(o, d)
    x = np.where(okc, xr, xd)
    y = np.where(okc, yr, yd)
    ok = np.where(okc, okr, okd)
    u, v, inside = _plane_to_uv(x, y)
    return np.stack([u, v], -1).astype(np.float32), ok & inside, okc


def make_view(name: str, res: int):
    if name == "identity":
        return identity_uv(res)
    if name == "flip":
        return flip_uv(res)
    if name.startswith("rot"):
        return rotate_uv(res, float(name[3:]))
    if name == "cylinder":
        return cylinder_uv(res)
    if name == "cone":
        return cone_uv(res)
    if name.startswith("cyl:"):
        return cylinder_uv(res, cyl_setup(name))
    if name.startswith("pc:"):
        from .papercyl import parse, render
        return render(parse(name), res)
    if name.startswith("m:"):
        from .mirrors import view_uv
        return view_uv(name, res)
    if name.startswith("decoy:"):
        _, rc, side, az = name.split(":")
        return decoy_uv(res, float(rc), float(side), float(az))
    raise ValueError(name)


# ----------------------------------------------------------------------------
# AN_v4: "decoy" views = straight (un-curved) crops of the print around the
# footprint of viewing direction az, in the orientation of that direction's
# mirror picture (outward = up, left = viewer's left).  Conditioned on the
# print prompt they ask: "the hidden picture laid out flat must NOT look like
# the hidden picture" -> only the cylinder's curvature may assemble it.
# ----------------------------------------------------------------------------

def decoy_uv(res: int, rc: float, side: float, az: float):
    a = math.radians(az)
    ca, sa = math.cos(a), math.sin(a)
    def rot(x, y):
        return ca * x - sa * y, sa * x + ca * y
    cx, cy = rot(0.0, -rc)          # footprint centre (az = 0: below the cylinder)
    rx, ry = rot(1.0, 0.0)          # view right  (az = 0: print right)
    ux, uy = rot(0.0, -1.0)         # view up     (az = 0: outward = print down)
    s = (np.arange(res) + 0.5) / res * 2 - 1
    X, Y = np.meshgrid(s, -s, indexing="xy")     # Y: +1 at the top row
    h = side / 2
    x = cx + h * (X * rx + Y * ux)
    y = cy + h * (X * ry + Y * uy)
    u, v, inside = _plane_to_uv(x, y)
    return np.stack([u, v], -1).astype(np.float32), inside


def cyl_setup(name: str) -> CylinderSetup:
    """AN_v3 view names 'cyl:<radius>:<crop>:<azimuth>' -> cylinder at the
    centre of the print, viewer at that azimuth (other values as AN_v1/v2)."""
    _, r, c, a = name.split(":")
    return CylinderSetup(cx=0.0, cy=0.0, radius=float(r), crop_frac_w=float(c), az_deg=float(a))


def setups_dict():
    return {"cylinder": asdict(CylinderSetup()), "cone": asdict(ConeSetup())}
