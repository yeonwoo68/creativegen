"""AN_v9 sampler = AN_v8 sampler (v8/sampler8.py, unchanged copy) + semantic-reinterpretation options.
With every new option at its default the loop is the AN_v8 computation (checked in tests/test_equiv9.py).

New options (Cfg9)
  neg_views / neg_start   E19: one negative prompt per view (view 0 = print) used from trajectory fraction neg_start;
                          before that cfg.neg for every view
  reint_fracs             E20: at these fractions (first pass of the step, synchronised views) the print prediction
                          inside the mirror footprint is re-drawn by a footprint-masked SDXL img2img
                          (reint_prompt / reint_neg, strength per fraction in reint_strength, plain DDIM, known
                          region kept by x0 replacement), blended back with a feathered footprint mask, and then
                          projected again onto the mirror low-pass (P3: psync2_cut / psync2_beta) so the mirror
                          still shows B
  stop_frac               E21: stop at this fraction; returns the predicted clean print of the last step and keeps a
                          checkpoint at the stop in self.ckpts[stop_frac]
  cand_seed / cand_gamma  E21: after resume, re-seed the generator (time-travel noise) and mix a fraction
                          cand_gamma of the latent noise inside the footprint with fresh noise (variance kept)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from lg import lpw
from v8.sampler8 import Cfg8, LG8, band_energy  # noqa: F401


@dataclass
class Cfg9(Cfg8):
    neg_views: tuple | None = None
    neg_start: float = 0.0
    reint_fracs: tuple = ()
    reint_strength: tuple = (0.35,)
    reint_prompt: str = ""
    reint_neg: str = ""
    reint_cfg: float = 7.5
    reint_seed: int = 1234
    stop_frac: float = 2.0
    cand_seed: int | None = None
    cand_gamma: float = 0.5


class LG9(LG8):
    def _neg(self, cfg, frac, V):
        if cfg.neg_views and frac >= cfg.neg_start:
            return list(cfg.neg_views[:V])
        return cfg.neg

    def soft_footprint(self, warp, R, r=None, blur=3):
        m = self.footprint(warp, R)
        if r is not None:
            m = torch.nn.functional.interpolate(m, size=(r, r), mode="area")
        for _ in range(blur):
            m = lpw.blur(m)
        return m.clamp(0, 1)

    @torch.no_grad()
    def reinterpret(self, canon, cfg, strength, seed, ts, mpix, mlat):
        """footprint-only img2img of the print prediction canon (1,3,R,R) -> new print (same size)."""
        n = len(ts)
        k_s = min(max(int(round((1 - strength) * n)), 0), n - 1)
        zc = self.encode(canon.clamp(-1, 1))
        g = torch.Generator(device=self.device).manual_seed(seed)
        a = self.alphas[ts[k_s]]
        z = a.sqrt() * zc + (1 - a).sqrt() * torch.randn(zc.shape, generator=g, device=self.device)
        for k in range(k_s, n):
            t = ts[k]
            a_t = self.alphas[t]
            a_p = self.alphas[ts[k + 1]] if k + 1 < n else torch.tensor(1.0, device=self.device)
            e = LG8.eps(self, z, t, [cfg.reint_prompt], cfg.reint_cfg, cfg.reint_neg)
            x0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
            x0 = mlat * x0 + (1 - mlat) * zc
            z = a_p.sqrt() * x0 + (1 - a_p).sqrt() * e
        xr = self.decode(z).clamp(-1, 1)
        return mpix * xr + (1 - mpix) * canon

    # -------------------------------------------------------------- main
    @torch.no_grad()
    def sample(self, prompts, views, seed: int, cfg: Cfg9 = Cfg9(), init_img=None, strength: float = 1.0,
               resume=None, anchor_img=None):
        """resume: a checkpoint dict from self.ckpts (E7-A branching).  anchor_img: print image
        (1,3,R,R) whose mirror low-pass is the fixed anchor (psync_anchor='fixed')."""
        assert views[0] == "identity" and len(prompts) == len(views)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        self.n_vae = 0
        dev = self.device
        R = cfg.res
        r = R // 8
        V = len(views)
        m = cfg.method
        weights = list(cfg.view_weights) if cfg.view_weights else None
        if m in ("lpw", "lg"):
            pix_w = self.warps(views, R, lpw.default_levels(R))
            lat_w = self.warps(views, r, lpw.default_levels(r, 8))
        else:
            pix_w = self.warps(views, R, 1)
            lat_w = self.warps(views, r, 1)
        alpha = cfg.alpha if m in ("lpw", "lg") else 0.0
        phys_w = self.warps(views, R, lpw.default_levels(R))
        mirror_w = phys_w[1] if V > 1 and not phys_w[1].identity else None
        fp = self.footprint(mirror_w, R) if (mirror_w is not None and (cfg.band_every or cfg.trace_fracs)) else None
        reg_mask = None
        if cfg.region_lambda > 0 and mirror_w is not None:
            rm = torch.nn.functional.interpolate(self.footprint(mirror_w, R), size=(r, r), mode="area")
            for _ in range(3):
                rm = lpw.blur(rm)                      # feathered footprint in latent resolution
            reg_mask = rm.clamp(0, 1)
        mpix = mlat = None                             # v9: feathered footprint for reinterpretation / candidates
        if mirror_w is not None and (cfg.reint_fracs or cfg.cand_seed is not None):
            mpix = self.soft_footprint(mirror_w, R, blur=6)
            mlat = self.soft_footprint(mirror_w, R, r, blur=2)
        self.reint_log = []

        self.pipe.scheduler.set_timesteps(cfg.steps, device=dev)
        ts = self.pipe.scheduler.timesteps.tolist()
        g = torch.Generator(device=dev).manual_seed(seed)
        if m in ("plain", "eps_latent"):
            z = torch.randn(1, 4, r, r, generator=g, device=dev)
        else:
            z = torch.randn(V, 4, r, r, generator=g, device=dev)
        nfe = 0
        n_steps = len(ts)
        snap_steps = {int(round(f * n_steps)): f for f in cfg.snap_fracs}
        trace_steps = {int(round(f * n_steps)): f for f in cfg.trace_fracs}
        ckpt_steps = {int(round(f * n_steps)): f for f in cfg.ckpt_fracs}
        self.snaps, self.trace, self.ckpts, bands = {}, {}, {}, []
        st = cfg.reint_strength if isinstance(cfg.reint_strength, (list, tuple)) else (cfg.reint_strength,)
        reint_steps = {int(round(f * n_steps)): (f, st[i] if i < len(st) else st[-1]) for i, f in enumerate(cfg.reint_fracs)}
        last_x0 = None
        k0 = 0
        if init_img is not None:
            k0 = min(int(round((1 - strength) * n_steps)), n_steps - 1)
            xs = self.spread(init_img.to(dev).float(), phys_w if m not in ("lpw", "lg") else pix_w)
            if m in ("plain", "eps_latent"):
                xs = xs[:1]          # single latent; extra views only define the anchor geometry
            x0i = self.encode(xs.clamp(-1, 1))
            a0 = self.alphas[ts[k0]]
            z = a0.sqrt() * x0i + (1 - a0).sqrt() * torch.randn(x0i.shape, generator=g, device=dev)
        if resume is not None:
            k0 = resume["k"]
            z = resume["z"].to(dev).clone()
            g.set_state(resume["gen"])
            if cfg.cand_seed is not None:          # v9 E21: new candidate from the same checkpoint
                g.manual_seed(int(cfg.cand_seed))
                a = self.alphas[ts[k0]]
                gm = cfg.cand_gamma * (1 - a)
                n_ = torch.randn(z.shape, generator=g, device=dev)
                z = mlat * ((1 - gm).sqrt() * z + gm.sqrt() * n_) + (1 - mlat) * z
        anchor_m = None
        if anchor_img is not None and mirror_w is not None:
            anchor_m = lpw.forward_warp(anchor_img.to(dev).float(), mirror_w)
        for k, t in enumerate(ts):
            if k < k0:
                continue
            if k / n_steps >= cfg.stop_frac:       # v9 E21: early stop with a checkpoint
                self.ckpts[cfg.stop_frac] = {"k": k, "t": int(t), "z": z.cpu().clone(), "gen": g.get_state(),
                                             "alpha_t": float(self.alphas[t])}
                break
            if k in ckpt_steps:
                self.ckpts[ckpt_steps[k]] = {"k": k, "t": int(t), "z": z.cpu().clone(), "gen": g.get_state(),
                                             "alpha_t": float(self.alphas[t])}
            a_t = self.alphas[t]
            a_p = self.alphas[ts[k + 1]] if k + 1 < n_steps else torch.tensor(1.0, device=dev)
            frac = k / n_steps
            repeats = cfg.tt_repeat if (m == "lg" and cfg.tt_range[0] <= frac < cfg.tt_range[1]) else 1
            solo = m != "plain" and (frac >= 1 - cfg.prio or frac >= cfg.solo_after)
            if m in ("lpw", "lg"):
                w_pix = self.band_weights(cfg, V, frac, pix_w[0].levels)
                w_lat = self.band_weights(cfg, V, frac, lat_w[0].levels, lat=True)
            else:
                w_pix = w_lat = weights
            psync = m in ("lpw", "lg") and frac >= cfg.psync_start and mirror_w is not None
            for rep in range(repeats):
                tr = {} if (rep == 0 and k in trace_steps) else None
                if m == "plain":
                    e = self.eps(z, t, prompts[:1], cfg.cfg, cfg.neg)
                    x0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                    if anchor_m is not None and frac >= cfg.psync_start:
                        # constrained img2img (E7-C): fixed mirror low-pass anchor on the print
                        xv = self.decode(x0)
                        dz = x0 - self.encode(xv)
                        xc = self.project(xv.clamp(-1, 1), anchor_m, mirror_w, cfg.psync_cut, cfg.psync_beta, cfg.psync_blur)
                        x0 = self.encode(xc.clamp(-1, 1)) + dz
                elif m == "eps_latent":
                    zv = self.spread(z, lat_w)
                    ev = self.eps(zv, t, prompts if not solo else prompts[:1], cfg.cfg, cfg.neg)
                    e = ev[:1] if solo else self.sync(ev, lat_w, 0.0, weights)
                    x0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                else:
                    if solo:
                        e = self.eps(z[:1], t, prompts[:1], cfg.cfg_views[0] if cfg.cfg_views else cfg.cfg, self._neg(cfg, frac, 1))
                        e = torch.cat([e, e.new_zeros((V - 1,) + e.shape[1:])]) if V > 1 else e
                        x0v = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                        x0 = x0v.clone()
                    else:
                        e = self.eps(z, t, prompts, cfg.cfg_views if cfg.cfg_views else cfg.cfg, self._neg(cfg, frac, V))
                        if cfg.region_lambda > 0 and cfg.region_prompt and reg_mask is not None:
                            cA = cfg.cfg_views[0] if cfg.cfg_views else cfg.cfg
                            e_r = self.eps(z[:1], t, [cfg.region_prompt], cA, cfg.neg)
                            e = torch.cat([e[:1] + cfg.region_lambda * reg_mask * (e_r - e[:1]), e[1:]])
                        x0v = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                        if m == "x0_latent":
                            canon = self.sync(x0v, lat_w, 0.0, weights)
                            x0 = self.spread(canon, lat_w)
                            x0[0] = canon[0]
                        else:
                            xv = self.decode(x0v)
                            dz = x0v - self.encode(xv)
                            if psync:
                                tgt = anchor_m if (cfg.psync_anchor == "fixed" and anchor_m is not None) else xv[1:2].clamp(-1, 1)
                                late = frac >= cfg.psync2_start
                                canon = self.project(xv[:1].clamp(-1, 1), tgt, mirror_w, cfg.psync2_cut if late else cfg.psync_cut,
                                                     cfg.psync2_beta if late else cfg.psync_beta, cfg.psync_blur)
                            else:
                                canon = self.sync(xv.clamp(-1, 1), pix_w, alpha, w_pix)
                            if rep == 0 and k in reint_steps and mirror_w is not None:   # v9 E20
                                f_r, s_r = reint_steps[k]
                                before = canon
                                canon = self.reinterpret(canon.clamp(-1, 1), cfg, s_r, cfg.reint_seed + k, ts, mpix, mlat)
                                canon = self.project(canon.clamp(-1, 1), xv[1:2].clamp(-1, 1), mirror_w, cfg.psync2_cut,
                                                     cfg.psync2_beta, cfg.psync_blur)
                                self.reint_log.append({"k": k, "frac": f_r, "strength": s_r, "before": before.half().cpu(),
                                                       "after": canon.half().cpu()})
                            dz_c = self.sync(dz, lat_w, 0.0, w_lat)
                            xh = self.spread(canon.clamp(-1, 1), pix_w)
                            zh = self.encode(xh)
                            x0 = zh + self.spread(dz_c, lat_w)
                            if tr is not None:
                                inv = []
                                for i in range(1, V):
                                    laps, masks = lpw.inverse_warp(xv[i:i + 1].clamp(-1, 1), pix_w[i])
                                    inv.append(lpw.collapse(laps).cpu())
                                tr.update(xA=xv[:1].cpu(), xB=xv[1:2].cpu(), invB=inv[0] if inv else None,
                                          canon=canon.cpu(), reenc=self.decode(zh[:1]).cpu(),
                                          vae_rt_A=self.decode(self.encode(xv[:1])).cpu())
                nfe += 1
                last_x0 = x0
                if tr is not None:
                    tr.update(final=self.decode(x0[:1]).cpu(), t=int(t), alpha_t=float(a_t),
                              sigma=float(((1 - a_t) / a_t).sqrt()), frac=frac, k=k)
                    self.trace[trace_steps[k]] = tr
                if rep == 0 and k in snap_steps:
                    self.snaps[snap_steps[k]] = self.decode(x0[:1]).clamp(-1, 1).cpu()
                if rep == 0 and cfg.band_every and fp is not None and m in ("lpw", "lg") and not solo:
                    # per-step: identity U-Net prediction vs synced print, inside / outside footprint
                    xa = xv[:1].clamp(-1, 1)
                    xs = canon.clamp(-1, 1)
                    bands.append({"k": k, "frac": frac, "t": int(t),
                                  "unet_in": band_energy(xa, fp), "unet_out": band_energy(xa, 1 - fp),
                                  "sync_in": band_energy(xs, fp), "sync_out": band_energy(xs, 1 - fp)})
                e2 = (z - a_t.sqrt() * x0) / (1 - a_t).sqrt()
                z_prev = a_p.sqrt() * x0 + (1 - a_p).sqrt() * e2
                if rep < repeats - 1:
                    ratio = a_t / a_p
                    noise = torch.randn(z_prev.shape, generator=g, device=dev)
                    z = ratio.sqrt() * z_prev + (1 - ratio).sqrt() * noise
                else:
                    z = z_prev
        stopped = cfg.stop_frac in self.ckpts
        canon_img = self.decode((last_x0 if stopped else z)[:1]).clamp(-1, 1)
        view_imgs = self.spread(canon_img, phys_w)
        info = {"seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                "unet_evals": nfe, "vae_calls": self.n_vae, "timesteps": ts,
                "stopped": stopped, "reint": [{k: v for k, v in d.items() if k in ("k", "frac", "strength")} for d in self.reint_log]}
        if bands:
            info["bands"] = bands
        return canon_img, view_imgs, info
