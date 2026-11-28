import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from sampler import LG10
from v9.sampler9 import LG9,Cfg9
from runner import ROOT,base,VIEWS,pil,tensor,dump

def run(m):
 out=ROOT/'results/production_equiv';out.mkdir(exist_ok=True)
 if (out/'result.json').exists():return
 path=ROOT/'experiments/E23_baselines/lego_cheetah_p1__v8__s8'
 ma=json.load(open(path/'manifest.json'));c=base();vals={k:v for k,v in c.__dict__.items() if k in Cfg9.__dataclass_fields__}
 cfg=Cfg9(**vals)
 m._active=None
 a,_,i=LG9.sample(m,ma['prompts'],VIEWS,8,cfg);pil(a).save(out/'legacy_repeat1.png')
 m._active=None
 b,_,j=LG9.sample(m,ma['prompts'],VIEWS,8,cfg);pil(b).save(out/'legacy_repeat2.png')
 x=tensor(path/'paper.png')
 def stats(a,b):
  mse=float((a-b).square().mean());return {'mean_abs':float((a-b).abs().mean()),'max_abs':float((a-b).abs().max()),'psnr_2range':10*__import__('math').log10(4/max(mse,1e-12))}
 dump(out/'result.json',{'cross_legacy_new':stats(a,x),'repeat_legacy_legacy':stats(a,b),'legacy_seconds':[i['seconds'],j['seconds']],
 'note':'Production CUDA atomic scatter repeats are not bitwise equal. Exact formula/loop equivalence is tested separately with deterministic audit operators.'})
 print('PRODUCTION EQUIV',json.load(open(out/'result.json')),flush=True)
if __name__=='__main__':run(LG10())
