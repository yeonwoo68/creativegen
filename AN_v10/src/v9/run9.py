"""AN_v9 generation helpers (Runner9): plain A/B, full runs (checkpoints 0.5/0.6, snapshots), branches at a
checkpoint, and E21 candidate selection.  The base pipeline is AN_v8 RSc2_P3 (blur 2, per-view CFG 7.5/10) =
v8.pipe.rsc2p3() with AN_v8 decisions (configs/decisions.json copied from AN_v8)."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from v8.common import to_pil, save_result, write_rec, read_recs, PAIRS, VIEWS, ROOT
from v8.runner import BASE, TRUNKS
from v8.pipe import rsc2p3
from v9.sampler9 import Cfg9
from v9.leak9 import PARTS

SNAPS = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8)
CKPTS = (0.5, 0.6)
REINT_SUFFIX = "densely filled with many small separate objects and fine textures"
_M = None


def model9():
    global _M
    if _M is None:
        from v9.sampler9 import LG9
        _M = LG9()
    return _M


def neg_b(pid):
    p = PAIRS[pid]
    return ", ".join([p["label_b"].replace("a ", "", 1) if p["label_b"].startswith("a ") else p["label_b"]] + PARTS.get(p["target"], []))


def reint_prompt(pid):
    return f"{PAIRS[pid]['a']}, {REINT_SUFFIX}"


def expand(pid, over):
    """turn symbolic options into concrete ones: neg='B' -> per-view negative prompt; reint -> prompts."""
    o = dict(over)
    ns = o.pop("negB_start", None)
    if ns is not None:
        o["neg_views"] = (neg_b(pid), "")
        o["neg_start"] = float(ns)
    if o.get("reint_fracs"):
        o.setdefault("reint_prompt", reint_prompt(pid))
        o.setdefault("reint_neg", neg_b(pid))
        o["reint_fracs"] = tuple(o["reint_fracs"])
        o["reint_strength"] = tuple(o.get("reint_strength", (0.35,)))
    return o


def cfg9(**over):
    d = {**BASE, **TRUNKS["C3"], **rsc2p3()}
    d.update(over)
    for k in ("tt_range", "cfg_views", "neg_views"):
        if d.get(k) is not None:
            d[k] = tuple(d[k])
    return Cfg9(**d)


class Runner9:
    def __init__(self, exp: str):
        self.exp = exp
        self.dir = ROOT / "experiments" / exp
        self.img = self.dir / "images"
        self.ck = self.dir / "ckpt"
        for d in (self.img, self.ck):
            d.mkdir(parents=True, exist_ok=True)
        self.rec = self.dir / "records.jsonl"
        self.done = {r["name"] for r in read_recs(self.rec)}
        self.M = model9()

    def _log(self, name, kind, pid, seed, cfg, info, **kw):
        info = {k: v for k, v in info.items() if k not in ("bands", "timesteps")}
        write_rec(self.rec, {"name": name, "exp": self.exp, "kind": kind, "pair": pid, "seed": seed, "config": cfg, **info, **kw})
        self.done.add(name)
        print(f"[{self.exp}] {name} {info.get('seconds', 0):.1f}s nfe={info.get('unet_evals')} peak={info.get('peak_gb', 0):.1f}GB", flush=True)

    def _save_reint(self, name):
        if getattr(self.M, "reint_log", None):
            for d in self.M.reint_log:
                to_pil(d["before"].float()).save(self.img / f"{name}__reint{int(d['frac'] * 100):02d}_before.png")
                to_pil(d["after"].float()).save(self.img / f"{name}__reint{int(d['frac'] * 100):02d}_after.png")

    def plain(self, pid, seed, which="A"):
        name = f"{pid}__plain{which}__s{seed}"
        if name in self.done:
            return
        p = PAIRS[pid]
        c = Cfg9(method="plain", steps=30, cfg=7.5)
        x, _, info = self.M.sample([p["a"] if which == "A" else p["b"]], ["identity"], seed, c)
        save_result(self.img, name, x)
        self._log(name, f"plain{which}", pid, seed, c, info)

    def full(self, pid, seed, tag, **over):
        name = f"{pid}__{tag}__s{seed}"
        ckf = self.ck / f"{name}.pt"
        if name in self.done and ckf.exists():
            return torch.load(ckf, weights_only=False)
        p = PAIRS[pid]
        c = cfg9(snap_fracs=SNAPS, ckpt_fracs=CKPTS, **expand(pid, over))
        x, _, info = self.M.sample([p["a"], p["b"]], VIEWS, seed, c)
        save_result(self.img, name, x)
        for f, im in self.M.snaps.items():
            to_pil(im).save(self.img / f"{name}__snap{int(f * 100):02d}.png")
        self._save_reint(name)
        ck = {"ckpts": self.M.ckpts, "cfg": c}
        torch.save(ck, ckf)
        self._log(name, "full", pid, seed, c, info, tag=tag)
        return ck

    def branch(self, pid, seed, ck, at, tag, **over):
        name = f"{pid}__{tag}__s{seed}"
        if name in self.done:
            return
        p = PAIRS[pid]
        c = replace(cfg9(**expand(pid, over)), snap_fracs=(0.7, 0.8), ckpt_fracs=())
        x, _, info = self.M.sample([p["a"], p["b"]], VIEWS, seed, c, resume=ck["ckpts"][at])
        save_result(self.img, name, x)
        for f, im in self.M.snaps.items():
            to_pil(im).save(self.img / f"{name}__snap{int(f * 100):02d}.png")
        self._save_reint(name)
        self._log(name, "branch", pid, seed, c, info, tag=tag, branch_at=at)

    def candidates(self, pid, seed, ck, tag, scorer, K=4, at=0.5, stop=0.7, finish_all=True, **over):
        """E21: K candidates from checkpoint `at` to `stop`, score the predicted print, continue the best (and,
        for the control, every candidate) to the end.  scorer(x_pred, pid) -> dict with 'score' (higher better)."""
        p = PAIRS[pid]
        sel = f"{pid}__{tag}__s{seed}"
        if sel in self.done:
            return
        base = cfg9(**expand(pid, over))
        rows, stops = [], {}
        for c in range(K):
            cc = replace(base, snap_fracs=(), ckpt_fracs=(), stop_frac=stop, cand_seed=1000 * seed + c + 1)
            x, _, info = self.M.sample([p["a"], p["b"]], VIEWS, seed, cc, resume=ck["ckpts"][at])
            stops[c] = self.M.ckpts[stop]
            to_pil(x).save(self.img / f"{pid}__{tag}c{c}__s{seed}__pred{int(stop * 100)}.png")
            sc = scorer(x, pid)
            rows.append({"cand": c, **sc, "seconds_to_stop": info["seconds"]})
            print(f"[{self.exp}] {pid} s{seed} cand{c} {sc}", flush=True)
        best = max(rows, key=lambda r: r["score"])["cand"]
        order = [best] + [c for c in range(K) if c != best] if finish_all else [best]
        for c in order:
            name = f"{pid}__{tag}c{c}__s{seed}"
            cc = replace(base, snap_fracs=(), ckpt_fracs=(), stop_frac=2.0, cand_seed=None)
            x, _, info = self.M.sample([p["a"], p["b"]], VIEWS, seed, cc, resume=stops[c])
            save_result(self.img, name, x)
            self._log(name, "cand", pid, seed, cc, info, tag=f"{tag}c", cand=c, selected=(c == best), cand_scores=rows)
            if c == best:
                save_result(self.img, sel, x)
                self._log(sel, "selected", pid, seed, cc, info, tag=tag, cand=c, cand_scores=rows)


def items9(exp: str):
    """AnamorphosisEvaluation items for one AN_v9 experiment (plain B excluded; plain A = references)."""
    recs = read_recs(ROOT / "experiments" / exp / "records.jsonl")
    out, seen = [], set()
    for r in recs:
        if r["name"] in seen or r["kind"] == "plainB":
            continue
        seen.add(r["name"])
        p = PAIRS[r["pair"]]
        path = f"{ROOT.name}/experiments/{exp}/images/{r['name']}__paper.png"
        out.append({"pair": r["pair"], "target": p["target"], "paper": path, "ref_key": r["pair"], "seed": r["seed"],
                    "source": exp, "label_a": p["label_a"], "label_b": p["label_b"], "id": r["name"],
                    "kind": "plainA" if r["kind"] == "plainA" else "lg", "layout": "paper",
                    "method": r.get("tag") or r["kind"], "mirror": f"{ROOT.name}/experiments/{exp}/images/{r['name']}__mirror.png"})
    return out


def write_items(exp):
    (ROOT / "experiments" / exp / "items.json").write_text(json.dumps(items9(exp), indent=1))
