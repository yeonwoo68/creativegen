"""AN_v8 sampler: AnamorphosisEvaluation/src/lg/sampler.py (= AN_v7 + snapshots) with
diagnostic hooks and late-stage variants.  With every new option at its default the
loop is the same computation as the base sampler (checked in tests/test_equiv.py).

New options (Cfg8)
  trace_fracs     E4-F: at these trajectory fractions store every intermediate of one
                  synchronisation step (U-Net x0 per view, decode, inverse warp, pyramid
                  blend, re-encode, final synced x0) -> self.trace[frac] (CPU tensors)
  band_every      E4-F: per-step band energies of the identity-view U-Net x0 and of the
                  synced canonical image inside / outside the mirror footprint -> info
  ckpt_fracs      E7-A: keep (z, generator state, x0) at these fractions -> self.ckpts
  band_share      E6-C: target mirror share per band group (high, mid, low) reached at the
                  end; pixel-pyramid levels [0,g0) high, [g0,g1) mid, rest low.  Share s
                  is turned into the mask weight m = s/(1-s) of blend() (base: m=1 <-> 0.5)
  band_start / band_mode   when the schedule starts, "hard" or "gradual" (smoothstep)
  psync_start     E6/E7 (new): from this fraction on, replace the pixel-space average by a
                  mirror-space low-pass projection
                      canon = x_A + beta * Winv( LPF_m(x_B) - LPF_m(W x_A) )
                  x_A = identity-view prediction, x_B = mirror-view prediction (anchor="pred")
                  or the mirror image of the checkpoint print (anchor="fixed").  LPF_m keeps
                  mirror-pyramid levels >= psync_cut.  The latent residual keeps the base
                  synchronisation.
  solo_after      R1: identity view only from this fraction (same as prio=1-solo_after)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from lg import lpw
from lg.sampler import LookingGlassSDXL, SampleConfig, LATENT_SCALE  # noqa: F401


@dataclass
class Cfg8(SampleConfig):
    trace_fracs: tuple = ()
    band_every: bool = False
    ckpt_fracs: tuple = ()
    band_share: tuple | None = None      # (high, mid, low) mirror share at the end
    band_groups: tuple = (2, 4)
    band_start: float = 0.6
    band_mode: str = "gradual"
    psync_start: float = 2.0
    psync_cut: int = 3
    psync_beta: float = 1.0
    psync_anchor: str = "pred"           # pred | fixed
    solo_after: float = 2.0
    psync_blur: int = 0                  # E10: smooth the print-space projection correction (binomial blur passes)
    psync2_start: float = 2.0            # E11+: switch projection settings inside one run (RSc2_P3 without a branch)
    psync2_cut: int = 3
    psync2_beta: float = 1.0
    cfg_views: tuple | None = None       # E14: per-view guidance scale (view 0 = print, 1 = mirror)
    region_prompt: str = ""              # E15: extra print prompt applied only inside the mirror footprint
    region_lambda: float = 0.0


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def band_energy(x, mask, levels=7):
    """mean |Laplacian band| per level inside mask (print coords).  x: (1,3,H,W)."""
    lap = lpw.laplacian_pyramid(x.float(), levels)
    out = []
    for l in lap[:-1]:
        m = torch.nn.functional.interpolate(mask, size=l.shape[-2:], mode="area") > 0.99
        a = l.abs().mean(1, keepdim=True)
        out.append(float(a[m].mean()) if m.any() else float("nan"))
    return out


class LG8(LookingGlassSDXL):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_vae = 0

    def decode(self, z):
        self.n_vae += z.shape[0]
        return super().decode(z)

    def encode(self, x):
        self.n_vae += x.shape[0]
        return super().encode(x)

    @torch.no_grad()
    def eps(self, z, t, prompts, cfg, neg=""):
        if isinstance(cfg, (list, tuple)):
            V = z.shape[0]
            un, co = self._eps_raw(z, t, prompts, neg)     # one batched U-Net call, then per-view guidance
            w = torch.tensor([float(c) for c in cfg[:V]], device=z.device).view(V, 1, 1, 1)
            return un + w * (co - un)
        return super().eps(z, t, prompts, cfg, neg)

    @torch.no_grad()
    def _eps_raw(self, z, t, prompts, neg=""):
        """same U-Net call as LookingGlassSDXL.eps but returns (uncond, cond)."""
        V = z.shape[0]
        negs = list(neg) if isinstance(neg, (list, tuple)) else [neg] * V
        conds = [self.cond(p, n) for p, n in zip(prompts, negs)]
        pe = torch.cat([c[1] for c in conds] + [c[0] for c in conds])
        ppe = torch.cat([c[3] for c in conds] + [c[2] for c in conds])
        res = z.shape[-1] * 8
        tid = torch.tensor([[res, res, 0, 0, res, res]], device=self.device, dtype=pe.dtype).repeat(2 * V, 1)
        zin = torch.cat([z, z]).to(torch.float16)
        tt = torch.full((2 * V,), t, device=self.device)
        outs = []
        chunk = 2 if res > 1024 else 6
        for a in range(0, 2 * V, chunk):
            b = min(a + chunk, 2 * V)
            outs.append(self.unet(zin[a:b], tt[a:b], encoder_hidden_states=pe[a:b],
                                  added_cond_kwargs={"text_embeds": ppe[a:b], "time_ids": tid[a:b]}).sample.float())
        out = torch.cat(outs)
        return out[:V], out[V:]

    # -------------------------------------------------------------- helpers
    def footprint(self, warp, R):
        """print-space mask (1,1,R,R) of pixels the mirror view samples (scatter of the uv grid + closing),
        same construction as AnamorphosisEvaluation metrics.core.footprint."""
        uv = (warp.grid[0] + 1) / 2
        ok = warp.valid[0, 0] > 0
        x = (uv[..., 0][ok] * R).long().clamp(0, R - 1)
        y = (uv[..., 1][ok] * R).long().clamp(0, R - 1)
        m = torch.zeros(1, 1, R, R, device=self.device)
        m[0, 0, y, x] = 1
        F = torch.nn.functional
        m = F.max_pool2d(m, 7, 1, 3)
        return -F.max_pool2d(-m, 7, 1, 3)

    @staticmethod
    def mirror_lowpass(y, cut, levels):
        if cut <= 0:
            return y
        g = lpw.gaussian_pyramid(y, levels)
        x = g[cut]
        for l in range(cut - 1, -1, -1):
            x = lpw.up(x, g[l].shape[-2:])
        return x

    def project(self, xa, target_m, warp, cut, beta, blur=0):
        """xa (1,3,R,R) print; target_m (1,3,Hv,Wv) desired mirror low-pass. Returns corrected print."""
        L = warp.levels
        cur = lpw.forward_warp(xa, warp)
        d = (self.mirror_lowpass(target_m, cut, L) - self.mirror_lowpass(cur, cut, L)) * warp.valid
        laps, masks = lpw.inverse_warp(d, warp)
        corr = lpw.collapse(laps)
        for _ in range(blur):          # anti-aliasing of the scattered correction (E10)
            corr = lpw.blur(corr)
        return xa + beta * corr

    def band_weights(self, cfg, V, frac, L, lat=False):
        base = self.level_weights(cfg, V, frac, L, cfg.lat_fine_levels if lat else cfg.fine_levels)
        if cfg.band_share is None or V < 2:
            return base
        if cfg.band_mode == "hard":
            u = 1.0 if frac >= cfg.band_start else 0.0
        else:
            u = smooth((frac - cfg.band_start) / max(1 - cfg.band_start, 1e-6))
        g0, g1 = cfg.band_groups
        out = [base[0]]
        for i in range(1, V):
            bi = base[i]
            row = []
            for l in range(L):
                pl = l + 3 if lat else l           # latent level j ~ pixel level j+3
                s_end = cfg.band_share[0] if pl < g0 else cfg.band_share[1] if pl < g1 else cfg.band_share[2]
                s = 0.5 + (s_end - 0.5) * u
                m = s / max(1 - s, 1e-6)
                b = bi[l] if isinstance(bi, (list, tuple)) else bi
                row.append(b * m)
            out.append(row)
        return out

    # -------------------------------------------------------------- main
    @torch.no_grad()
    def sample(self, prompts, views, seed: int, cfg: Cfg8 = Cfg8(), init_img=None, strength: float = 1.0,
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
        anchor_m = None
        if anchor_img is not None and mirror_w is not None:
            anchor_m = lpw.forward_warp(anchor_img.to(dev).float(), mirror_w)
        for k, t in enumerate(ts):
            if k < k0:
                continue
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
                        e = self.eps(z[:1], t, prompts[:1], cfg.cfg_views[0] if cfg.cfg_views else cfg.cfg, cfg.neg)
                        e = torch.cat([e, e.new_zeros((V - 1,) + e.shape[1:])]) if V > 1 else e
                        x0v = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                        x0 = x0v.clone()
                    else:
                        e = self.eps(z, t, prompts, cfg.cfg_views if cfg.cfg_views else cfg.cfg, cfg.neg)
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
        canon_img = self.decode(z[:1]).clamp(-1, 1)
        view_imgs = self.spread(canon_img, phys_w)
        info = {"seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                "unet_evals": nfe, "vae_calls": self.n_vae, "timesteps": ts}
        if bands:
            info["bands"] = bands
        return canon_img, view_imgs, info
