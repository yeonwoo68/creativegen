"""Separate native CUDA repeat variability from checkpoint reconstruction; diagnostic, not a passing test."""
import sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'experiments'),str(R/'src')]
from run import *
from constrained_detail import detail_constraint
out=ROOT/'results/detail_resume_probe3';out.mkdir(exist_ok=True)
m=LG10();a,_=loaded('E23_baselines',PILOT[1],'v8',8);a=torch.nn.functional.interpolate(a,size=(256,256),mode='area')
c=base(res=256,steps=6,method='plain',cfg_views=None,tt_repeat=1,patch_size=128,patch_stride=64,patch_mix=.65,
 psync_start=0.,psync_cut=3,psync_beta=.5,psync2_cut=3,psync2_beta=.5,snap_fracs=(),ckpt_fracs=(.5,2/3,5/6))
p=[PAIRS[PILOT[1]]['a'],PAIRS[PILOT[1]]['b']]
records={};states={};images={}
for tag in ('full1','full2'):
 with detail_constraint(m,a,cut=3,maxiter=64):
  im,_,rec=m.sample(p,VIEWS,44,c,init_img=a,strength=.5,anchor_img=a)
 assert len(rec['detail_projection_steps'])==3
 states[tag]=m.ckpts.copy();images[tag]=im.clone();records[tag]=rec;pil(im).save(out/(tag+'.png'))
 print(tag,rec,flush=True)
cp=out/'resume.pt'
with detail_constraint(m,a,cut=3,maxiter=64):
 m.sample(p,VIEWS,44,c,init_img=a,strength=.5,anchor_img=a,checkpoint_path=cp,stop_after=4)
 st=torch.load(cp,weights_only=False);torch.save(st,out/'partial.pt')
 print('partial',st['counts'],flush=True)
 im,_,rec=m.sample(p,VIEWS,44,c,init_img=a,strength=.5,anchor_img=a,checkpoint_path=cp,resume=st)
states['resumed']=m.ckpts.copy();images['resumed']=im.clone();records['resumed']=rec;pil(im).save(out/'resumed.png')
def diff(x,y):return {'max':float((x-y).abs().max()),'mean':float((x-y).abs().mean())}
stats={'full1_full2':diff(images['full1'],images['full2']),'full1_resumed':diff(images['full1'],images['resumed']),
 'initial_z_repeat':diff(states['full1'][.5]['z'],states['full2'][.5]['z']),
 'step4_z_repeat':diff(states['full1'][2/3]['z'],states['full2'][2/3]['z']),
 'partial_vs_full1_step4':diff(st['z'],states['full1'][2/3]['z']),
 'partial_vs_full2_step4':diff(st['z'],states['full2'][2/3]['z']),
 'records':records,'note':'Diagnostic evidence; not a passed resume validation.'}
dump(ROOT/'results/detail_resume_probe3.json',stats);print(json.dumps(stats,indent=2),flush=True)
