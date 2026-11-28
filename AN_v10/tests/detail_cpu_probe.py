"""Full-resolution operator/convergence probe on existing images; NOT a generation experiment."""
import sys,time,json,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'src'),str(R/'experiments')]
import torch,numpy as np
from PIL import Image
from lg import lpw
from lg.geometry import make_view
from runner import VIEWS
from constrained_detail import MirrorLowpass,preserve_detail
from runner import filehash

def image(path):return torch.from_numpy(np.array(Image.open(path).convert('RGB'),dtype='float32')).permute(2,0,1)[None]/127.5-1
ap=argparse.ArgumentParser();ap.add_argument('--maxiter',type=int,default=24);args=ap.parse_args()
pid='collage_lion_p1';p=R/'experiments/E23_baselines'/f'{pid}__v8__s8/paper.png';q=R/'experiments/E28_patches'/f'{pid}__patch__s8/paper.png'
a=image(p);d=image(q)-a;uv,v=make_view(VIEWS[1],1024);w=lpw.Warp(uv,v,1024,lpw.default_levels(1024),'cpu');op=MirrorLowpass(w,d.shape,4)
t=time.perf_counter();out,info=preserve_detail(d,op,maxiter=args.maxiter,regularizer=.01)
info.update(seconds=time.perf_counter()-t,finite=bool(torch.isfinite(out).all()),paper=str(p.relative_to(R)),edit=str(q.relative_to(R)),
 source_hashes={str(x.relative_to(R)):filehash(x) for x in (p,q,R/'experiments/constrained_detail.py')},
 note='CPU full-resolution linear-operator probe on EXISTING images. Not new diffusion generation; no artistic success implied.')
assert info['finite'];(R/f'results/detail_cpu_probe{args.maxiter}.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
