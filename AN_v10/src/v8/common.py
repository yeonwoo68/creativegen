"""Shared helpers for AN_v8 experiments (paths, pairs, model, saving, mirror/scene rendering)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]          # AN_v9/ (copied from AN_v8)
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from lg import lpw  # noqa: E402
from lg.geometry import make_view  # noqa: E402
from lg import papercyl  # noqa: E402

DEV = "cuda"
PAIRS = {p["id"]: p for p in json.loads((ROOT / "configs/pairs.json").read_text())["pairs"]}
LAYOUT = json.loads((REPO / "AnamorphosisEvaluation/configs/geometry_fit.json").read_text())["name"]  # paper fit
VIEWS = ["identity", LAYOUT]
_MODEL = None


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "?"


def model():
    global _MODEL
    if _MODEL is None:
        from v8.sampler8 import LG8
        _MODEL = LG8()
    return _MODEL


def to_pil(x):
    a = ((x[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(a)


def to_t(img, dev=DEV):
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    a = np.asarray(img.convert("RGB").resize((1024, 1024), Image.BICUBIC), np.float32) / 127.5 - 1
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)


_W = {}


def warp(view=LAYOUT, res=1024):
    key = (view, res)
    if key not in _W:
        uv, valid = make_view(view, res)
        _W[key] = lpw.Warp(uv, valid, res, lpw.default_levels(res), DEV)
    return _W[key]


def reflect(x):
    """computed reflection of print tensor x (1,3,1024,1024) in [-1,1]; outside mirror grey."""
    w = warp()
    y = lpw.forward_warp(x, w)
    return y + (1 - w.valid) * 0.0


_FP = None


def footprint_np():
    """bool (1024,1024) print pixels seen in the mirror (same construction as AnamorphosisEvaluation)."""
    global _FP
    if _FP is None:
        from scipy import ndimage as ndi
        uv, ok = make_view(LAYOUT, 2048)
        m = np.zeros((1024, 1024), bool)
        x = np.clip((uv[..., 0][ok] * 1024).astype(int), 0, 1023)
        y = np.clip((uv[..., 1][ok] * 1024).astype(int), 0, 1023)
        m[y, x] = True
        _FP = ndi.binary_closing(m, iterations=3)
    return _FP


_SC = None


def scene(x):
    """computed scene: the print with the cylinder standing on it (physical ray tracing of the same print)."""
    global _SC
    if _SC is None:
        p = papercyl.parse(LAYOUT)
        uv, valid, on_m, cap = papercyl.scene(p, 768)
        w = lpw.Warp(uv, valid, 1024, lpw.default_levels(1024), DEV)
        _SC = (w, torch.from_numpy(valid).to(DEV), torch.from_numpy(on_m).to(DEV), torch.from_numpy(cap).to(DEV))
    w, valid, on_m, cap = _SC
    y = lpw.forward_warp(x, w)
    y = torch.where(valid[None, None], y, torch.tensor(0.85, device=DEV))
    m = on_m[None, None].float()
    y = y * (1 - 0.06 * m) + 0.06 * m
    y = torch.where(cap[None, None], torch.tensor(-0.6, device=DEV), y)
    return y


def crops(img: Image.Image, size=256):
    """(inside-footprint crop, outside-footprint crop) of a 1024 print, chosen by fixed rule:
    the 256 px window with the largest footprint coverage near the footprint centre / the
    lower-left corner region that the mirror never sees."""
    F = footprint_np()
    ys, xs = np.nonzero(F)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - size // 2, 0, 1024 - size)); x0 = int(np.clip(cx - size // 2, 0, 1024 - size))
    inside = img.crop((x0, y0, x0 + size, y0 + size))
    # outside: scan bottom rows for a window with zero footprint
    best = None
    for yy in range(1024 - size, -1, -64):
        for xx in range(0, 1024 - size + 1, 64):
            if not F[yy:yy + size, xx:xx + size].any():
                best = (xx, yy); break
        if best:
            break
    xx, yy = best or (0, 1024 - size)
    return inside, img.crop((xx, yy, xx + size, yy + size)), (x0, y0), (xx, yy)


def write_rec(path: Path, rec: dict):
    rec = {**rec, "git": git_hash(), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)) + "\n")


def read_recs(path: Path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def save_result(out: Path, name: str, canon, info=None, extra=None):
    """print + computed reflection + computed scene from the SAME final print."""
    out.mkdir(parents=True, exist_ok=True)
    to_pil(canon).save(out / f"{name}__paper.png")
    to_pil(reflect(canon.to(DEV).float()).clamp(-1, 1)).save(out / f"{name}__mirror.png")
    to_pil(scene(canon.to(DEV).float()).clamp(-1, 1)).save(out / f"{name}__scene.png")
