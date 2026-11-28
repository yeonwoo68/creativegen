"""Trunk + branch generation used by E5-E9.

trunk:  full LookingGlass run, keeps checkpoints (z, RNG state) and predicted-clean snapshots.
branch: continue a trunk checkpoint with a different late-stage configuration (E7-A).
plain:  plain SDXL of A or B (reference images for normalisation and figures).
Every saved print gets its computed reflection and computed scene from the same final print.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from v8.common import model, to_pil, save_result, write_rec, read_recs, PAIRS, VIEWS, ROOT, REPO
from v8.sampler8 import Cfg8

BASE = dict(method="lg", steps=30, alpha=0.3, tt_range=(0.2, 0.8), tt_repeat=2)
TRUNKS = {  # E6-A settings (CFG, single-view prioritisation)
    "C0": dict(cfg=7.5, prio=0.2), "C1": dict(cfg=7.5, prio=0.0), "C2": dict(cfg=10.0, prio=0.2),
    "C3": dict(cfg=10.0, prio=0.0), "C4": dict(cfg=8.5, prio=0.1),
}
SNAPS = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8)
CKPTS = (0.4, 0.5, 0.6, 0.7, 0.8)


def cfg_of(trunk: str, **over):
    d = {**BASE, **TRUNKS.get(trunk, {}), **over}
    if "tt_range" in d:
        d["tt_range"] = tuple(d["tt_range"])
    return Cfg8(**d)


class Runner:
    def __init__(self, exp: str):
        self.exp = exp
        self.dir = ROOT / "experiments" / exp
        self.img = self.dir / "images"
        self.ck = self.dir / "ckpt"
        self.img.mkdir(parents=True, exist_ok=True)
        self.ck.mkdir(parents=True, exist_ok=True)
        self.rec = self.dir / "records.jsonl"
        self.done = {r["name"] for r in read_recs(self.rec)}
        self.M = model()

    def _log(self, name, kind, pid, seed, cfg, info, **kw):
        info = {k: v for k, v in info.items() if k not in ("bands",)}
        write_rec(self.rec, {"name": name, "exp": self.exp, "kind": kind, "pair": pid, "seed": seed, "config": cfg, **info, **kw})
        self.done.add(name)
        print(f"[{self.exp}] {name} {info.get('seconds', 0):.1f}s nfe={info.get('unet_evals')} vae={info.get('vae_calls')} "
              f"peak={info.get('peak_gb', 0):.1f}GB", flush=True)

    def plain(self, pid, seed, which="A", cfg=7.5):
        name = f"{pid}__plain{which}__s{seed}"
        if name in self.done:
            return
        p = PAIRS[pid]
        c = Cfg8(method="plain", steps=30, cfg=cfg)
        x, _, info = self.M.sample([p["a"] if which == "A" else p["b"]], ["identity"], seed, c)
        save_result(self.img, name, x)
        self._log(name, f"plain{which}", pid, seed, c, info)

    def trunk(self, pid, seed, trunk="C3", tag=None, **over):
        tag = tag or trunk
        name = f"{pid}__{tag}__s{seed}"
        ckf = self.ck / f"{name}.pt"
        if name in self.done and ckf.exists():
            return torch.load(ckf, weights_only=False)
        p = PAIRS[pid]
        c = cfg_of(trunk, snap_fracs=SNAPS, ckpt_fracs=CKPTS, **over)
        x, _, info = self.M.sample([p["a"], p["b"]], VIEWS, seed, c)
        save_result(self.img, name, x)
        for f, im in self.M.snaps.items():
            to_pil(im).save(self.img / f"{name}__snap{int(f * 100):02d}.png")
        ck = {"ckpts": self.M.ckpts, "snaps": {f: v.half() for f, v in self.M.snaps.items()}, "cfg": c}
        torch.save(ck, ckf)
        self._log(name, "trunk", pid, seed, c, info, trunk=trunk, tag=tag)
        return ck

    def branch(self, pid, seed, ck, at: float, bname: str, trunk="C3", anchor_snap=None, **over):
        name = f"{pid}__{bname}__s{seed}"
        if name in self.done:
            return
        p = PAIRS[pid]
        base = ck["cfg"]
        c = replace(base, snap_fracs=(), ckpt_fracs=(), **over)
        anchor = ck["snaps"][anchor_snap].float() if anchor_snap is not None else None
        x, _, info = self.M.sample([p["a"], p["b"]], VIEWS, seed, c, resume=ck["ckpts"][at], anchor_img=anchor)
        save_result(self.img, name, x)
        self._log(name, "branch", pid, seed, c, info, trunk=trunk, branch_at=at, variant=bname)


def items_for(exp: str, extra_dirs=()):
    """AnamorphosisEvaluation items (paper layout).  plainA images of the same pair are the references."""
    recs = read_recs(ROOT / "experiments" / exp / "records.jsonl")
    for d in extra_dirs:
        recs += read_recs(ROOT / "experiments" / d / "records.jsonl")
    out, seen = [], set()
    for r in recs:
        if r["name"] in seen or r["kind"] == "plainB":
            continue
        seen.add(r["name"])
        p = PAIRS[r["pair"]]
        e = r["exp"]
        path = f"{ROOT.name}/experiments/{e}/images/{r['name']}__paper.png"
        out.append({"pair": r["pair"], "target": p["target"], "paper": path, "ref_key": r["pair"], "seed": r["seed"],
                    "source": e, "label_a": p["label_a"], "label_b": p["label_b"], "id": r["name"],
                    "kind": "plainA" if r["kind"] == "plainA" else "lg", "layout": "paper",
                    "method": r.get("variant") or r.get("tag") or r["kind"],
                    "mirror": f"{ROOT.name}/experiments/{e}/images/{r['name']}__mirror.png"})
    return out
