"""Real SDXL interrupted restart must retain earlier search branches and native plotting.
Run after the production source version has been archived and storage fixes applied.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from dataclasses import replace
from PIL import Image
from sampler import LG10,Cfg10
from runner import Runner,ROOT,VIEWS,filehash
import deterministic_warp as dw
from lg import lpw
from ops import noise
lpw.inverse_warp=dw.inverse
out=ROOT/'results/resume_artifact_test';out.mkdir(exist_ok=True)
m=LG10();c=Cfg10(method='lg',res=256,steps=10,cfg_views=(7.5,10.),guidance='apg',a_only=.2,persistent_b=True,
 psync_start=0.,psync_cut=2,psync_beta=.5,psync2_start=.6,psync2_cut=3,psync2_beta=1.,psync_blur=2,
 ckpt_fracs=(.3,.5,.7),snap_fracs=(.2,.4,.6,.8),trace_fracs=(.3,.7),patch_size=128,patch_stride=64,patch_mix=.35)
p=['a paper collage of mountain scenery with small trees','a paper collage of a lion']
full,_,_=m.sample(p,VIEWS,9,c)
expected={k:v['z'].clone() for k,v in m.ckpts.items()}
cp=out/'interrupted.pt';m.sample(p,VIEWS,9,c,checkpoint_path=cp,stop_after=6)
st=torch.load(cp,weights_only=False);assert set(st['ckpts'])=={.3,.5}
res,_,info=m.sample(p,VIEWS,9,c,resume=st,checkpoint_path=cp)
assert info['completed'] and set(m.ckpts)=={.3,.5,.7}
err=float((full-res).abs().max());assert err<1e-6,err
for k in expected:assert torch.equal(expected[k],m.ckpts[k]['z']),k
r=object.__new__(Runner);r.m=m;r.scenes={};r._save(out,res,c)
assert Image.open(out/'patch_layout.png').size==(256,256)
assert (out/'trace30_xB_MODEL_B.png').exists() and not (out/'trace30_xB_paper.png').exists()
assert (out/'trace70_xB_MODEL_B.png').exists() and not (out/'trace70_xB_mirror.png').exists()
branches_hash=filehash(out/'branches.pt');m.ckpts={};r._save(out,res,c)
assert filehash(out/'branches.pt')==branches_hash,'completed-checkpoint recovery erased branches'
# E25 actual sampler wiring: reconstruct the injected B state from its BEFORE-injection RNG.
target=torch.linspace(-.7,.7,256,device='cuda')[None,None,None,:].expand(1,3,256,256).clone()
c2=replace(c,steps=6,guidance='cfg',a_only=0.,persistent_b=False,patch_size=0,patch_stride=0,
 trace_fracs=(),snap_fracs=(),ckpt_fracs=(.5,),target_at=.5)
_,_,composition_info=m.sample(p,VIEWS,19,c2,target_img=target)
assert len(m.events)==1
event=m.events[0];before=m.ckpts[.5];g=torch.Generator(device='cuda');g.set_state(before['gen'])
enc=m.encode(target);fresh=torch.randn(enc.shape,generator=g,device='cuda')
alpha=m.alphas[m.pipe.scheduler.timesteps[before['k']]]
expected_z=noise(enc,fresh,alpha).cpu();target_err=float((expected_z-event['z_B']).abs().max())
assert target_err<2e-6,target_err
assert abs(float(fresh.std())-1)<.1 and event['k']==before['k']
result={'passed':True,'final_image_max_error':err,'branch_keys':[.3,.5,.7],
 'prior_branch_latents_exact':True,'native_patch_layout':True,'empty_recovery_preserves_branches':True,'model_B_coordinate_labels':True,
 'composition_matching_alpha_max_error':target_err,'composition_noise_std':float(fresh.std()),'composition_sanity':composition_info,
 'gpu':'SDXL GPU with CPU deterministic inverse/down audit operators','generation':info}
(ROOT/'results/resume_artifacts.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
