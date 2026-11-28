"""LookingGlass (Chang et al., CVPR 2025, Alg. 1) re-implemented for SDXL.
(AN_v3 copy of AN_v2/lg/sampler.py: chunked UNet batch for >3 views; AN_v4: per-view negative prompts.)

The paper uses a rectified-flow model (SD 3.5).  SDXL predicts noise, so the
"final estimate" of Eq. 4 becomes the Tweedie / DDIM x0 estimate
    x0 = (z_t - sqrt(1 - a_t) eps) / sqrt(a_t)
and the denoising step is DDIM (eta = 0) driven by the synchronised x0:
    eps' = (z_t - sqrt(a_t) x0_sync) / sqrt(1 - a_t)
    z_prev = sqrt(a_prev) x0_sync + sqrt(1 - a_prev) eps'.

Methods (for the ablation that mirrors the paper's Table 2):
    plain            single view, no synchronisation (reference images)
    eps_latent       Visual-Anagrams style: one canonical latent, views are
                     latent warps, noise predictions are inverse-warped and
                     averaged in latent space (Geng et al.)
    x0_latent        per-view latents, x0 estimates synchronised in latent
                     space with plain bilinear warps (no VAE)
    x0_pixel         + VAE: x0 decoded, synchronised in pixel space with plain
                     bilinear warps, re-encoded, latent residual correction
    lpw              + Laplacian Pyramid Warping and pyramid blending
    lg               + time travel (full LookingGlass)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from . import lpw
from .geometry import make_view

LATENT_SCALE = 0.13025  # SDXL VAE scaling factor


@dataclass
class SampleConfig:
    method: str = "lg"
    steps: int = 30
    cfg: float = 7.5
    tt_range: tuple = (0.2, 0.8)   # fraction of the trajectory with time travel
    tt_repeat: int = 2             # each step in range is run this many times
    alpha: float = 0.3             # Eq. 15 (0 = plain average)
    prio: float = 0.0              # last fraction of steps: identity view only
    view_weights: tuple | None = None
    res: int = 1024
    # AN_v2: band- and time-dependent weight of the mirror views.
    # Levels finer than `fine_levels` (pixel pyramid; finest = 1024 px) get the
    # factor f(t) that ramps 1 -> fine_w_end between fine_start and the end of
    # the trajectory (smoothstep).  Coarser levels keep weight mirror_w.
    # In the latent-residual pyramid the finest `lat_fine_levels` follow f(t).
    neg: str = ""                  # negative prompt for every view (AN_v2 pilot2)
    mirror_w: float = 1.0
    fine_levels: int = 3
    lat_fine_levels: int = 1
    fine_w_end: float = 1.0
    fine_start: float = 0.5
    # AnamorphosisEvaluation: save the predicted clean print (identity view x0,
    # after synchronisation) at these trajectory fractions -> self.snaps
    snap_fracs: tuple = ()


class LookingGlassSDXL:
    def __init__(self, model_id="stabilityai/stable-diffusion-xl-base-1.0", device="cuda"):
        from diffusers import StableDiffusionXLPipeline, DDIMScheduler
        self.device = device
        pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float16, use_safetensors=True,
                                                         variant="fp16")
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.to(device)
        # the SDXL VAE overflows in fp16 -> run it in fp32
        pipe.vae.to(torch.float32)
        self.pipe = pipe
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.alphas = pipe.scheduler.alphas_cumprod.to(device, torch.float32)
        self._warp_cache = {}
        self._cond_cache = {}

    # ------------------------------------------------------------------ text
    @torch.no_grad()
    def cond(self, prompt: str, neg: str = ""):
        key = (prompt, neg)
        if key not in self._cond_cache:
            pe, npe, ppe, nppe = self.pipe.encode_prompt(prompt, device=self.device, num_images_per_prompt=1,
                                                         do_classifier_free_guidance=True,
                                                         negative_prompt=neg or None)
            self._cond_cache[key] = (pe, npe, ppe, nppe)
        return self._cond_cache[key]

    # ------------------------------------------------------------------ unet
    @torch.no_grad()
    def eps(self, z: torch.Tensor, t: int, prompts, cfg: float, neg: str = ""):
        """z: (V,4,h,w) one latent per view, prompts: list of V strings."""
        V = z.shape[0]
        # AN_v4: ``neg`` may be one string per view (face-free print views)
        negs = list(neg) if isinstance(neg, (list, tuple)) else [neg] * V
        conds = [self.cond(p, n) for p, n in zip(prompts, negs)]
        pe = torch.cat([c[1] for c in conds] + [c[0] for c in conds])
        ppe = torch.cat([c[3] for c in conds] + [c[2] for c in conds])
        res = z.shape[-1] * 8
        tid = torch.tensor([[res, res, 0, 0, res, res]], device=self.device, dtype=pe.dtype).repeat(2 * V, 1)
        zin = torch.cat([z, z]).to(torch.float16)
        tt = torch.full((2 * V,), t, device=self.device)
        # AN_v3: up to 5 views -> UNet batch of 10; run in chunks of <= 6 to
        # bound activation memory (results are the same as one batch).
        outs = []
        for a in range(0, 2 * V, 6):
            b = min(a + 6, 2 * V)
            outs.append(self.unet(zin[a:b], tt[a:b], encoder_hidden_states=pe[a:b],
                                  added_cond_kwargs={"text_embeds": ppe[a:b], "time_ids": tid[a:b]}).sample.float())
        out = torch.cat(outs)
        un, co = out[:V], out[V:]
        return un + cfg * (co - un)

    # ------------------------------------------------------------------ vae
    @torch.no_grad()
    def decode(self, z):
        outs = [self.vae.decode(zi[None] / LATENT_SCALE).sample for zi in z]
        return torch.cat(outs).float()

    @torch.no_grad()
    def encode(self, x):
        outs = [self.vae.encode(xi[None]).latent_dist.mean * LATENT_SCALE for xi in x]
        return torch.cat(outs).float()

    # ------------------------------------------------------------------ warps
    def warps(self, views, res, levels, interp="trilinear"):
        key = (tuple(views), res, levels, interp)
        if key not in self._warp_cache:
            ws = []
            for v in views:
                if v == "identity":
                    ws.append(lpw.make_identity(res, levels, self.device))
                else:
                    uv, valid = make_view(v, res)
                    ws.append(lpw.Warp(uv, valid, res, levels, self.device, interp))
            self._warp_cache[key] = ws
        return self._warp_cache[key]

    def sync(self, xs, warps, alpha, weights):
        """xs: (V,C,H,W) per-view images -> canonical image (1,C,H,W)."""
        laps, masks = [], []
        for i, w in enumerate(warps):
            l, m = lpw.inverse_warp(xs[i:i + 1], w)
            laps.append(l)
            masks.append(m)
        return lpw.blend(laps, masks, alpha=alpha, weights=weights)

    def spread(self, canon, warps):
        return torch.cat([lpw.forward_warp(canon, w) for w in warps])

    @staticmethod
    def level_weights(cfg, V, frac, n_levels, n_fine):
        """Per-view weights for blend(): view 0 (the print) always 1."""
        if cfg.view_weights:
            base = list(cfg.view_weights)
        else:
            base = [1.0] + [cfg.mirror_w] * (V - 1)
        u = min(max((frac - cfg.fine_start) / max(1 - cfg.fine_start, 1e-6), 0.0), 1.0)
        f = 1 + (cfg.fine_w_end - 1) * (u * u * (3 - 2 * u))
        out = [base[0]]
        for i in range(1, V):
            out.append([base[i] * (f if l < n_fine else 1.0) for l in range(n_levels)])
        return out

    # ------------------------------------------------------------------ main
    @torch.no_grad()
    def sample(self, prompts, views, seed: int, cfg: SampleConfig = SampleConfig(), init_img=None, strength: float = 1.0):
        """init_img/strength (AN_v7): SDEdit - start from the print init_img (tensor in [-1, 1], 1x3xRxR)
        seen through every view, noised to the step at fraction (1 - strength) of the trajectory."""
        assert views[0] == "identity" and len(prompts) == len(views)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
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

        self.pipe.scheduler.set_timesteps(cfg.steps, device=dev)
        ts = self.pipe.scheduler.timesteps.tolist()
        g = torch.Generator(device=dev).manual_seed(seed)
        if m in ("plain", "eps_latent"):
            z = torch.randn(1, 4, r, r, generator=g, device=dev)
        else:
            z = torch.randn(V, 4, r, r, generator=g, device=dev)   # Alg. 1 line 1
        nfe = 0
        n_steps = len(ts)
        snap_steps = {int(round(f * n_steps)): f for f in cfg.snap_fracs}
        self.snaps = {}
        k0 = 0
        if init_img is not None:
            k0 = min(int(round((1 - strength) * n_steps)), n_steps - 1)
            xs = self.spread(init_img.to(dev).float(), pix_w if m in ("lpw", "lg") else self.warps(views, R, lpw.default_levels(R)))
            x0i = self.encode(xs.clamp(-1, 1))
            a0 = self.alphas[ts[k0]]
            z = a0.sqrt() * x0i + (1 - a0).sqrt() * torch.randn(x0i.shape, generator=g, device=dev)
        for k, t in enumerate(ts):
            if k < k0:
                continue
            a_t = self.alphas[t]
            a_p = self.alphas[ts[k + 1]] if k + 1 < n_steps else torch.tensor(1.0, device=dev)
            frac = k / n_steps
            repeats = cfg.tt_repeat if (m == "lg" and cfg.tt_range[0] <= frac < cfg.tt_range[1]) else 1
            solo = m != "plain" and frac >= 1 - cfg.prio
            if m in ("lpw", "lg"):
                w_pix = self.level_weights(cfg, V, frac, pix_w[0].levels, cfg.fine_levels)
                w_lat = self.level_weights(cfg, V, frac, lat_w[0].levels, cfg.lat_fine_levels)
            else:
                w_pix = w_lat = weights
            for rep in range(repeats):
                if m == "plain":
                    e = self.eps(z, t, prompts[:1], cfg.cfg, cfg.neg)
                    x0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                elif m == "eps_latent":
                    zv = self.spread(z, lat_w)
                    ev = self.eps(zv, t, prompts if not solo else prompts[:1], cfg.cfg, cfg.neg)
                    if solo:
                        e = ev[:1]
                    else:
                        e = self.sync(ev, lat_w, 0.0, weights)
                    x0 = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()
                else:
                    e = self.eps(z, t, prompts, cfg.cfg, cfg.neg)
                    x0v = (z - (1 - a_t).sqrt() * e) / a_t.sqrt()       # Eq. 4 (Tweedie)
                    if solo:
                        x0 = x0v.clone()
                    elif m == "x0_latent":
                        canon = self.sync(x0v, lat_w, 0.0, weights)
                        x0 = self.spread(canon, lat_w)
                        x0[0] = canon[0]
                    else:
                        xv = self.decode(x0v)                            # line 5
                        dz = x0v - self.encode(xv)                       # line 6
                        canon = self.sync(xv.clamp(-1, 1), pix_w, alpha, w_pix)   # line 8
                        dz_c = self.sync(dz, lat_w, 0.0, w_lat)        # line 9
                        xh = self.spread(canon.clamp(-1, 1), pix_w)     # line 11
                        x0 = self.encode(xh) + self.spread(dz_c, lat_w)  # lines 12-14
                nfe += 1
                if rep == 0 and k in snap_steps:
                    self.snaps[snap_steps[k]] = self.decode(x0[:1]).clamp(-1, 1).cpu()
                e2 = (z - a_t.sqrt() * x0) / (1 - a_t).sqrt()
                z_prev = a_p.sqrt() * x0 + (1 - a_p).sqrt() * e2         # DDIM step
                if rep < repeats - 1:
                    # time travel: re-noise back to t and redo the step
                    ratio = a_t / a_p
                    noise = torch.randn(z_prev.shape, generator=g, device=dev)
                    z = ratio.sqrt() * z_prev + (1 - ratio).sqrt() * noise
                else:
                    z = z_prev
        # final canonical picture = decoded identity latent (Alg. 1 line 18)
        canon_img = self.decode(z[:1]).clamp(-1, 1)
        # AN_v7: the model's own prediction of every view (what the paper shows as
        # "mirror view as predicted by the flow model"); not physically consistent
        self.last_pred = [self.decode(z[i:i + 1]).clamp(-1, 1) for i in range(z.shape[0])] if z.shape[0] > 1 else None
        # view images: the canonical picture seen through each view (physical)
        phys_w = self.warps(views, R, lpw.default_levels(R))
        view_imgs = self.spread(canon_img, phys_w)
        info = {"seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "unet_evals": nfe}
        return canon_img, view_imgs, info


def to_pil(x: torch.Tensor):
    from PIL import Image
    a = ((x[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(a)
