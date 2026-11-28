exec(open('AN_v10/tests/gpu_sanity.py').read().split('# Legacy algorithm')[0])
import deterministic_warp as dw
from lg import lpw
lpw.inverse_warp=dw.inverse
base=replace(base,trace_fracs=(0.,1/6,2/6,3/6,4/6,5/6),ckpt_fracs=(0.,1/6,2/6,3/6,4/6,5/6),tt_repeat=1)
vals={k:v for k,v in base.__dict__.items() if k in Cfg9.__dataclass_fields__}
m._active=None
old,_,_=LG9.sample(m,prompts,['identity',layout],8,Cfg9(**vals));ot=m.trace;oc=m.ckpts
new,_,_=m.sample(prompts,['identity',layout],8,base);nt=m.trace;nc=m.ckpts
for f in ot:
 print('frac',f,'z',float((oc[f]['z']-nc[f]['z']).abs().max()),flush=True)
 for k in ('xA','xB','canon','reenc','final'):
  print(k,float((ot[f][k]-nt[f][k]).abs().max()),flush=True)
