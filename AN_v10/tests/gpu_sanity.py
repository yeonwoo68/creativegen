import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from dataclasses import replace
from sampler import LG10,Cfg10
from v9.sampler9 import LG9,Cfg9
from v8.sampler8 import LG8,Cfg8
ROOT=Path(__file__).resolve().parents[1]
layout=json.load(open(ROOT.parent/'AnamorphosisEvaluation/configs/geometry_fit.json'))['name']
prompts=['a paper collage of colorful mountain scenery','a paper collage of a lion in profile']
m=LG10();results=[]
import deterministic_warp as dw
from lg import lpw
lpw.inverse_warp=dw.inverse
base=Cfg10(method='lg',steps=6,res=256,cfg_views=(7.5,10.),psync_start=0.,psync_cut=2,psync_beta=.5,psync2_start=.6,psync2_cut=3,psync2_beta=1.,psync_blur=2)
# Legacy algorithm comparisons use SAME loaded model, no additional weights.
for legacy in ('v8','v9'):
 vals={k:v for k,v in base.__dict__.items() if k in (Cfg8 if legacy=='v8' else Cfg9).__dataclass_fields__}
 if legacy=='v9':vals.update(neg_views=('lion, face',''),neg_start=.6)
 oldcfg=(Cfg8 if legacy=='v8' else Cfg9)(**vals)
 m._active=None
 old,_,_= (LG8 if legacy=='v8' else LG9).sample(m,prompts,['identity',layout],8,oldcfg)
 c=replace(base,**({'neg_views':('lion, face',''),'neg_start':.6} if legacy=='v9' else {}))
 new,_,info=m.sample(prompts,['identity',layout],8,c)
 err=float((old-new).abs().max());assert err<1e-6,(legacy,err)
 results.append({'test':legacy+'_off_equivalence','max_error':err,'inverse_warp_backend':'CPU deterministic audit only','passed':True})
 print(results[-1],flush=True)
for method in ['cfg','apg','cfgpp','pagA','pagB','freeu']:
 c=replace(base,method='plain',guidance=method,res=256,steps=4,cfg_views=None)
 out,_,info=m.sample(prompts[:1],['identity'],8,c)
 assert torch.isfinite(out).all()
 results.append({'test':'single_'+method,'passed':True,**info});print(results[-1],flush=True)
for name,over in [('composition',{'target_at':.25}),('a_first',{'a_only':.4}),('persistent',{'a_only':.4,'persistent_b':True}),
 ('regional',{'object_prompts':('angular paper rocks','layered paper trees','paper flowers','small paper houses'),'object_strength':2.}),
 ('patch',{'patch_size':128,'patch_stride':64,'patch_mix':.5}),('bands',{'band_weights_m':(1,.5,.25,0)}),('transition',{'transition':(.3,.7)})]:
 c=replace(base,**over);kw={'target_img':out} if name=='composition' else {}
 y,_,info=m.sample(prompts,['identity',layout],8,c,**kw)
 assert torch.isfinite(y).all()
 if name in ('composition','a_first','persistent'):assert len(m.events)==1
 results.append({'test':name,'passed':True,**info});print(results[-1],flush=True)
# Restart with APG momentum AND RNG through time travel.
c=replace(base,guidance='apg',a_only=.2,persistent_b=True)
full,_,_=m.sample(prompts,['identity',layout],9,c)
p=ROOT/'results/sanity_resume.pt'
m.sample(prompts,['identity',layout],9,c,checkpoint_path=p,stop_after=3)
res,_,_=m.sample(prompts,['identity',layout],9,c,resume=torch.load(p,weights_only=False))
err=float((full-res).abs().max());assert err<1e-6,err
results.append({'test':'resume_apg_persistent','max_error':err,'inverse_warp_backend':'CPU deterministic audit only','passed':True})
# Real operating resolution: both old baseline and disabled v10 at 1024, abbreviated 4-step sanity only.
c=replace(base,res=1024,steps=4,tt_repeat=1)
vals={k:v for k,v in c.__dict__.items() if k in Cfg9.__dataclass_fields__}
m._active=None
old,_,_=LG9.sample(m,prompts,['identity',layout],8,Cfg9(**vals))
new,_,info=m.sample(prompts,['identity',layout],8,c)
err=float((old-new).abs().max());assert err<1e-6,err
results.append({'test':'1024_off_equivalence','max_error':err,'inverse_warp_backend':'CPU deterministic audit only','passed':True,**info})
lpw.inverse_warp=dw.original
(ROOT/'results/gpu_sanity.json').write_text(json.dumps(results,indent=2));print('ALL GPU SANITY PASSED',flush=True)
