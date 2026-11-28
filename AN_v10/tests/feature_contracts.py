"""Actual SDXL prediction contracts beyond finite-output smoke tests."""
import sys,json
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from sampler import LG10,Cfg10
from runner import ROOT,VIEWS,base,dump

def run(m):
 path=ROOT/'results/feature_contracts.json'
 if path.exists():return
 results=[]
 g=torch.Generator(device=m.device).manual_seed(901);z=torch.randn((1,4,64,64),generator=g,device=m.device);t=500
 p=['a colorful miniature garden with flowers and tiny houses'];c=Cfg10(res=512)
 m.counts={};m._frac=.5;m._active=c
 original=m.eps(z,t,p,7.5);processors=dict(m.unet.attn_processors)
 for method in ('apg','cfgpp','pagA','freeu'):
  m.mom={};m._active=replace(c,guidance=method);before=m.counts['unet_samples']
  out=m.eps(z,t,p,7.5);cost=m.counts['unet_samples']-before
  diff=float((out-original).abs().mean());assert diff>1e-5,(method,diff)
  assert all(m.unet.attn_processors[k] is v for k,v in processors.items())
  assert all(not getattr(b,'s1',None) for b in m.unet.up_blocks)
  results.append({'test':method+'_real_prediction_change_restore','mean_noise_change':diff,'unet_samples':cost,'passed':True})
  if method=='pagA':assert cost==3
 m._active=c;restored=m.eps(z,t,p,7.5);torch.testing.assert_close(original,restored,atol=0,rtol=0)
 # PAG B must add exactly one sample only to B (sequential normal=4 plus perturbed=1).
 m._active=replace(c,guidance='pagB');before=m.counts['unet_samples']
 out=m.eps(torch.cat([z,z]),t,p+p,(7.5,10.));cost=m.counts['unet_samples']-before;assert cost==5
 results.append({'test':'PAG_B_actual_branch','unet_samples':cost,'passed':True})
 m._active=None
 # Show persisted B affects the real next denoiser, at the same next timestep.
 import deterministic_warp as dw
 from lg import lpw
 oldinv=lpw.inverse_warp;oldup=lpw._up_adjoint
 lpw.inverse_warp=dw.inverse;lpw._up_adjoint=dw.up_adjoint
 try:
  cc=base(res=256,steps=8,tt_repeat=1,a_only=.25,ckpt_fracs=(.75,),snap_fracs=())
  prompts=['a paper collage of rocks and mountains','a paper collage of a lion']
  m.sample(prompts,VIEWS,81,cc);s0=m.ckpts[.75]
  m.sample(prompts,VIEWS,81,replace(cc,persistent_b=True));s1=m.ckpts[.75]
  next_t=m.pipe.scheduler.timesteps[s0['k']]
  m._active=None
  _,pred0=m._raw_one(s0['z'][1:2].cuda(),next_t,prompts[1])
  _,pred1=m._raw_one(s1['z'][1:2].cuda(),next_t,prompts[1])
  change=float((pred0-pred1).abs().mean());assert change>1e-4
  results.append({'test':'persistent_B_changes_next_real_denoiser','mean_noise_change':change,'passed':True})
 finally:
  lpw.inverse_warp=oldinv;lpw._up_adjoint=dw.original_up_adjoint;m._active=None
 dump(path,results);print('FEATURE CONTRACTS PASSED',results,flush=True)
if __name__=='__main__':run(LG10())
