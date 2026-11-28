"""AN_v10 SDXL research sampler. Baseline loop derives from frozen local v9.
New branches: E25 target-state injection; E26 A-first and persistent B state;
E27 regional denoising and mirror band residual; E28 overlapping patch denoising.
"""
from __future__ import annotations
import time,json,hashlib
from pathlib import Path
from dataclasses import dataclass,asdict
import torch
import torch.nn.functional as F
from lg import lpw
from v8.sampler8 import LG8,band_energy
from v9.sampler9 import LG9,Cfg9
from ops import clean,noise,ddim,apg,lowpass,mirror_bands,regional_blend,region_masks,patch_boxes,aggregate_patches
from enhance import freeu,perturbed_attention

@dataclass
class Cfg10(Cfg9):
    guidance: str = 'cfg'              # cfg | apg | cfgpp | pagA | pagB | freeu
    guidance_start: float = 0.
    guidance_end: float = 1.
    cfg_end: tuple | None = None
    cfgpp_scale: float = .6
    pag_scale: float = 2.
    apg_scale: float = 15.
    transition: tuple | None = None
    a_only: float = 0.
    target_at: float = .2
    persistent_b: bool = False
    b_adapt: float = .5
    object_prompts: tuple = ()
    object_strength: float = 0.
    object_start: float = .2
    object_end: float = .85
    band_weights_m: tuple | None = None
    patch_size: int = 0                # pixels, multiple of 8
    patch_stride: int = 0
    patch_mix: float = .5
    patch_start: float = 0.
    patch_end: float = 1.
    checkpoint_every: int = 1

class LG10(LG9):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self._active=None; self._frac=0.; self.mom={};self.counts={};self.last_un=None
        self.unet.register_forward_hook(self._count_forward)

    def _count_forward(self,module,args,output):
        self.counts['unet_calls']=self.counts.get('unet_calls',0)+1
        self.counts['unet_samples']=self.counts.get('unet_samples',0)+args[0].shape[0]
        self.counts['unet_latent_pixels']=self.counts.get('unet_latent_pixels',0)+args[0].shape[0]*args[0].shape[-2]*args[0].shape[-1]

    def _raw_one(self,z,t,prompt,neg='',crop=None,conditional_only=False):
        c=self.cond(prompt,neg); R=z.shape[-1]*8
        pe=c[0] if conditional_only else torch.cat([c[1],c[0]])
        ppe=c[2] if conditional_only else torch.cat([c[3],c[2]])
        ids=crop or [R,R,0,0,R,R]
        tid=torch.tensor([ids],device=z.device,dtype=pe.dtype).repeat(pe.shape[0],1)
        zin=z if conditional_only else torch.cat([z,z])
        result=self.unet(zin.half(),torch.full((zin.shape[0],),int(t),device=z.device),encoder_hidden_states=pe,
                         added_cond_kwargs={'text_embeds':ppe,'time_ids':tid}).sample.float()
        return result if conditional_only else result.chunk(2)

    def _guide_one(self,z,t,prompt,scale,neg,view):
        c=self._active;active=c.guidance_start<=self._frac<c.guidance_end
        method=c.guidance if active else 'cfg'
        with freeu(self.unet,method=='freeu' and view==0):u,v=self._raw_one(z,t,prompt,neg)
        e=u+scale*(v-u)
        if view==0 and method=='apg':
            a=self.alphas[t]
            d,self.mom[view]=apg(clean(z,v,a),clean(z,u,a),c.apg_scale,self.mom.get(view))
            e=(z-a.sqrt()*d)/(1-a).sqrt()
        if view==0 and method=='cfgpp':e=u+c.cfgpp_scale*(v-u)
        if (method=='pagA' and view==0) or (method=='pagB' and view==1):
            with perturbed_attention(self.unet):vp=self._raw_one(z,t,prompt,neg,conditional_only=True)
            e=e+c.pag_scale*(v-vp)
            self.counts['pag_samples']=self.counts.get('pag_samples',0)+1
        return e,u

    @torch.no_grad()
    def eps(self,z,t,prompts,cfg,neg=''):
        c=self._active
        if c is None:return LG8.eps(self,z,t,prompts,cfg,neg)
        scales=list(cfg) if isinstance(cfg,(tuple,list)) else [cfg]*len(prompts)
        if c.cfg_end:
            u=min(max((self._frac-.6)/.4,0.),1.)
            scales=[s+(c.cfg_end[i]-s)*u for i,s in enumerate(scales)]
        negs=list(neg) if isinstance(neg,(tuple,list)) else [neg]*len(prompts)
        if c.guidance=='cfg':
            u,v=self._eps_raw(z,t,prompts,neg)
            e=u+torch.tensor(scales,device=z.device).view(-1,1,1,1)*(v-u)
        else:
            values=[self._guide_one(z[i:i+1],t,p,s,negs[i],i) for i,(p,s) in enumerate(zip(prompts,scales))]
            e=torch.cat([v[0] for v in values]);u=torch.cat([v[1] for v in values])
        self.last_un=u
        if c.object_prompts and c.object_strength and c.object_start<=self._frac<c.object_end:
            rs=[]
            for p in c.object_prompts:
                ru,rc=self._raw_one(z[:1],t,p,negs[0]);rs.append(ru+scales[0]*(rc-ru))
            e=torch.cat([regional_blend(e[:1],rs,self.regions,c.object_strength),e[1:]])
        if c.patch_size and c.patch_start<=self._frac<c.patch_end:
            boxes=patch_boxes(*z.shape[-2:],c.patch_size//8,c.patch_stride//8)
            ps=[];R=c.res
            for j,(y,x,y1,x1) in enumerate(boxes):
                p=c.object_prompts[j%len(c.object_prompts)] if c.object_prompts else prompts[0]
                u1,c1=self._raw_one(z[:1,:,y:y1,x:x1],t,p,negs[0],crop=[R,R,y*8,x*8,R,R]);ps.append(u1+scales[0]*(c1-u1))
            ep,_=aggregate_patches(z[:1].shape,boxes,ps)
            e=torch.cat([(1-c.patch_mix)*e[:1]+c.patch_mix*ep,e[1:]])
        return e

    def project10(self,xa,target,warp,cfg,frac):
        late=frac>=cfg.psync2_start
        if cfg.band_weights_m is not None and late:
            r=mirror_bands(target-lpw.forward_warp(xa,warp),cfg.band_weights_m,warp.levels)*warp.valid
            corr=lpw.collapse(lpw.inverse_warp(r,warp)[0])
            for _ in range(cfg.psync_blur):corr=lpw.blur(corr)
            return xa+corr
        if cfg.transition is not None:
            start,end=cfg.transition;u=min(max((frac-start)/(end-start),0.),1.)
            # Interpolate filtered corrections, never interpolate integer cut.
            early=self.project(xa,target,warp,cfg.psync_cut,cfg.psync_beta,cfg.psync_blur)
            late_x=self.project(xa,target,warp,cfg.psync2_cut,cfg.psync2_beta,cfg.psync_blur)
            return (1-u)*early+u*late_x
        return self.project(xa,target,warp,cfg.psync2_cut if late else cfg.psync_cut,
                            cfg.psync2_beta if late else cfg.psync_beta,cfg.psync_blur)

    def _state(self,k,z,g,last_x0):
        return {'k':k,'z':z.cpu(),'gen':g.get_state(),'last_x0':None if last_x0 is None else last_x0.cpu(),
                'momentum':{v:m.cpu() for v,m in self.mom.items()},'counts':dict(self.counts),'n_vae':self.n_vae,
                'b_initialized':self.b_initialized}

    @staticmethod
    def atomic_save(state,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)

    def sample(self,prompts,views,seed,cfg=None,init_img=None,strength=1.,resume=None,anchor_img=None,
               target_img=None,checkpoint_path=None,stop_after=None):
        self._active=cfg or Cfg10()
        try:
            with torch.no_grad():return self._sample(prompts,views,seed,self._active,init_img,strength,resume,anchor_img,target_img,checkpoint_path,stop_after)
        finally:self._active=None

    def _sample(self,prompts,views,seed,cfg,init_img,strength,resume,anchor_img,target_img,checkpoint_path,stop_after):
        assert views[0]=='identity' and len(prompts)==len(views)
        if cfg.method not in ('lg','lpw','plain'):raise ValueError('v10 supports lg/lpw/plain; legacy handles other methods')
        if cfg.prio or cfg.solo_after<1:raise ValueError('use legacy for late solo ablation')
        t0=time.time();torch.cuda.reset_peak_memory_stats();self.n_vae=0;self.counts={};self.mom={}
        dev=self.device;R=cfg.res;r=R//8;V=len(views);m=cfg.method
        weights=list(cfg.view_weights) if cfg.view_weights else None
        pix_w=self.warps(views,R,lpw.default_levels(R) if m!='plain' else 1)
        lat_w=self.warps(views,r,lpw.default_levels(r,8) if m!='plain' else 1)
        phys_w=self.warps(views,R,lpw.default_levels(R));mirror_w=phys_w[1] if V>1 else None
        mpix=self.soft_footprint(mirror_w,R,blur=6) if mirror_w is not None else torch.ones(1,1,R,R,device=dev)
        mlat=F.interpolate(mpix,size=(r,r),mode='area')
        self.regions=region_masks(mlat,len(cfg.object_prompts)) if cfg.object_prompts else []
        self.pipe.scheduler.set_timesteps(cfg.steps,device=dev);ts=self.pipe.scheduler.timesteps.tolist();n=len(ts)
        g=torch.Generator(device=dev).manual_seed(seed)
        z=torch.randn(1 if m=='plain' else V,4,r,r,generator=g,device=dev)
        snap_steps={int(round(f*n)):f for f in cfg.snap_fracs};trace_steps={int(round(f*n)):f for f in cfg.trace_fracs}
        ckpt_steps={int(round(f*n)):f for f in cfg.ckpt_fracs}
        self.snaps={};self.trace={};self.ckpts={};self.events=[];self.reint_log=[];self.b_initialized=False
        k0=0;last_x0=None;nfe=0
        if init_img is not None:
            k0=min(int(round((1-strength)*n)),n-1)
            xs=self.spread(init_img.to(dev).float(),phys_w if m=='plain' else pix_w)
            x0i=self.encode(xs[:1].clamp(-1,1) if m=='plain' else xs.clamp(-1,1))
            z=noise(x0i,torch.randn(x0i.shape,generator=g,device=dev),self.alphas[ts[k0]])
        if resume is not None:
            k0=resume['k'];z=resume['z'].to(dev).clone();g.set_state(resume['gen'])
            last_x0=resume.get('last_x0');last_x0=last_x0.to(dev) if last_x0 is not None else None
            self.mom={v:x.to(dev) for v,x in resume.get('momentum',{}).items()}
            self.counts=dict(resume.get('counts',{}));self.n_vae=resume.get('n_vae',0)
            self.snaps=dict(resume.get('snaps',{}));self.trace=dict(resume.get('trace',{}))
            self.events=list(resume.get('events',[]));self.reint_log=list(resume.get('reint_log',[]))
            self.b_initialized=resume.get('b_initialized',False)
        anchor_m=lpw.forward_warp(anchor_img.to(dev).float(),mirror_w) if anchor_img is not None and mirror_w is not None else None
        reint_steps={round(f*n):(f,cfg.reint_strength[min(i,len(cfg.reint_strength)-1)]) for i,f in enumerate(cfg.reint_fracs)}
        for k in range(k0,n):
            if k/n>=cfg.stop_frac or (stop_after is not None and k>=stop_after):break
            t=ts[k];a_t=self.alphas[t];a_p=self.alphas[ts[k+1]] if k+1<n else torch.tensor(1.,device=dev)
            frac=k/n;self._frac=frac
            if k in ckpt_steps:self.ckpts[ckpt_steps[k]]=self._state(k,z,g,last_x0)
            early=cfg.a_only>0 and frac<cfg.a_only
            initialize=(cfg.a_only>0 and not early) or (target_img is not None and frac>=cfg.target_at)
            if V>1 and initialize and not self.b_initialized:
                if target_img is not None:bi=target_img.to(dev).float()
                else:
                    # Obtain A clean at the CURRENT t; do not decode raw noisy latent.
                    ea=LG8.eps(self,z[:1],t,prompts[:1],cfg.cfg_views[0] if cfg.cfg_views else cfg.cfg,cfg.neg)
                    ai=self.decode(clean(z[:1],ea,a_t)).clamp(-1,1);bi=lpw.forward_warp(ai,mirror_w)
                bz=self.encode(bi.clamp(-1,1));z[1:2]=noise(bz,torch.randn(bz.shape,generator=g,device=dev),a_t)
                self.events.append({'kind':'B_state_initialized','k':k,'alpha':float(a_t),'image':bi.cpu(),'z_B':z[1:2].cpu()})
                self.b_initialized=True
            repeats=cfg.tt_repeat if m=='lg' and cfg.tt_range[0]<=frac<cfg.tt_range[1] else 1
            w_lat=self.band_weights(cfg,V,frac,lat_w[0].levels,lat=True) if m!='plain' else weights
            w_pix=self.band_weights(cfg,V,frac,pix_w[0].levels) if m!='plain' else weights
            for rep in range(repeats):
                tr={} if rep==0 and k in trace_steps else None
                if m=='plain' or early:
                    e=self.eps(z[:1],t,prompts[:1],cfg.cfg_views[0] if cfg.cfg_views else cfg.cfg,self._neg(cfg,frac,1))
                    xA=clean(z[:1],e,a_t)
                    if anchor_m is not None and frac>=cfg.psync_start:
                        xv=self.decode(xA);dz=xA-self.encode(xv)
                        xc=self.project10(xv.clamp(-1,1),anchor_m,mirror_w,cfg,frac)
                        xA=self.encode(xc.clamp(-1,1))+dz
                    x0=torch.cat([xA,z[1:]]) if early else xA
                else:
                    e=self.eps(z,t,prompts,cfg.cfg_views if cfg.cfg_views else cfg.cfg,self._neg(cfg,frac,V))
                    x0v=clean(z,e,a_t);xv=self.decode(x0v);dz=x0v-self.encode(xv)
                    if frac>=cfg.psync_start and mirror_w is not None:
                        tgt=anchor_m if cfg.psync_anchor=='fixed' and anchor_m is not None else xv[1:2].clamp(-1,1)
                        canon=self.project10(xv[:1].clamp(-1,1),tgt,mirror_w,cfg,frac)
                    else:canon=self.sync(xv.clamp(-1,1),pix_w,cfg.alpha,w_pix)
                    if rep==0 and k in reint_steps:
                        f_r,s_r=reint_steps[k];before=canon
                        edited=self.reinterpret(canon.clamp(-1,1),cfg,s_r,cfg.reint_seed+k,ts,mpix,mlat)
                        canon=self.project(edited.clamp(-1,1),xv[1:2].clamp(-1,1),mirror_w,cfg.psync2_cut,cfg.psync2_beta,cfg.psync_blur)
                        self.reint_log.append({'k':k,'before':before.cpu(),'edited':edited.cpu(),'projected':canon.cpu(),
                                               'mirror_target':xv[1:2].cpu(),'cut_sweep':{c:self.project(edited.clamp(-1,1),xv[1:2].clamp(-1,1),mirror_w,c,1.,cfg.psync_blur).cpu() for c in (2,3,4,5)}})
                    dz_c=self.sync(dz,lat_w,0.,w_lat)
                    xh=self.spread(canon.clamp(-1,1),pix_w);zh=self.encode(xh);x0=zh+self.spread(dz_c,lat_w)
                    if cfg.persistent_b:
                        b=xv[1:2].clamp(-1,1);wa=lpw.forward_warp(xv[:1].clamp(-1,1),mirror_w)
                        bc=b+cfg.b_adapt*(1-frac)*lowpass((wa-b)*mirror_w.valid,3,mirror_w.levels)
                        x0[1:2]=self.encode(bc.clamp(-1,1))+dz[1:2]
                    if tr is not None:tr.update(xA=xv[:1].cpu(),xB=xv[1:2].cpu(),canon=canon.cpu(),reenc=self.decode(zh[:1]).cpu(),vae_rt_A=self.decode(self.encode(xv[:1])).cpu())
                    if rep==0 and k in reint_steps:
                        self.reint_log[-1].update(reencoded=self.decode(zh[:1]).cpu(),residual_corrected=self.decode(x0[:1]).cpu())
                nfe+=1;last_x0=x0
                if tr is not None:
                    tr.update(final=self.decode(x0[:1]).cpu(),k=k,frac=frac,t=int(t));self.trace[trace_steps[k]]=tr
                if rep==0 and k in snap_steps:self.snaps[snap_steps[k]]=self.decode(x0[:1]).clamp(-1,1).cpu()
                direction=(z-a_t.sqrt()*x0)/(1-a_t).sqrt()
                if cfg.guidance=='cfgpp' and cfg.guidance_start<=frac<cfg.guidance_end:direction[:1]=self.last_un[:1]
                zp=ddim(z,x0,a_t,a_p,direction)
                if rep<repeats-1:
                    ratio=a_t/a_p;z=noise(zp,torch.randn(zp.shape,generator=g,device=dev),ratio)
                else:z=zp
            self.counts['denoising_evals']=self.counts.get('denoising_evals',0)+repeats
            if checkpoint_path and ((k+1)%cfg.checkpoint_every==0 or k==n-1):
                self.atomic_save({**self._state(k+1,z,g,last_x0),'snaps':self.snaps,'trace':self.trace,'events':self.events,'reint_log':self.reint_log},checkpoint_path)
        done=(k0>=n or k==n-1) and (stop_after is None or stop_after>=n) and cfg.stop_frac>=1
        out=self.decode((z if done else last_x0)[:1]).clamp(-1,1)
        if not done:self.ckpts['stopped']=self._state(k,z,g,last_x0)
        torch.cuda.synchronize()
        info={'seconds':time.time()-t0,'peak_gb':torch.cuda.max_memory_allocated()/2**30,
              'vae_calls':self.n_vae,'completed':done,**self.counts}
        return out,self.spread(out,phys_w),info
