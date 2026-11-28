"""Reproducible run manifests, incremental checkpoint resume, output verification."""
from pathlib import Path
from dataclasses import asdict
import json,time,hashlib,os
import numpy as np
import torch
from PIL import Image,ImageDraw
from sampler import LG10,Cfg10
from lg import lpw,papercyl
from ops import patch_boxes
ROOT=Path(__file__).resolve().parents[1]
LAYOUT=json.load(open(ROOT.parent/'AnamorphosisEvaluation/configs/geometry_fit.json'))['name']
VIEWS=['identity',LAYOUT]

def pil(x):
    a=((x[0].detach().float().cpu().permute(1,2,0).numpy()+1)*127.5).round().clip(0,255).astype('uint8')
    return Image.fromarray(a)
def tensor(path,dev='cuda',res=None):
    im=Image.open(path).convert('RGB')
    if res and im.size!=(res,res):im=im.resize((res,res),Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(im,dtype='float32').copy()/127.5-1).permute(2,0,1)[None].to(dev)
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str));tmp.replace(path)
def filehash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def source_hash():
    return hashlib.sha256(''.join(p.name+filehash(p) for p in sorted((ROOT/'src').rglob('*.py'))).encode()).hexdigest()

def base(**over):
    return Cfg10(**{**dict(method='lg',steps=30,cfg=10.,alpha=.3,tt_range=(.2,.8),tt_repeat=2,
        psync_start=0.,psync_cut=2,psync_beta=.5,psync2_start=.6,psync2_cut=3,psync2_beta=1.,psync_blur=2,
        cfg_views=(7.5,10.),snap_fracs=(.2,.4,.6,.7,.8,.9),ckpt_fracs=(.3,.5,.7)),**over})

class Runner:
 def __init__(self,exp,model=None):
    self.exp=exp;self.root=ROOT/'experiments'/exp;self.root.mkdir(parents=True,exist_ok=True)
    self.m=model or LG10();self.scenes={}
 def reflection(self,x):
    return lpw.forward_warp(x,self.m.warps(VIEWS,x.shape[-1],lpw.default_levels(x.shape[-1]))[1])
 def scene(self,x):
    R=x.shape[-1]
    if R not in self.scenes:
        uv,valid,on,cap=papercyl.scene(papercyl.parse(LAYOUT),768)
        self.scenes[R]=(lpw.Warp(uv,valid,R,lpw.default_levels(R),self.m.device),torch.as_tensor(valid,device=x.device)[None,None],torch.as_tensor(on,device=x.device)[None,None],torch.as_tensor(cap,device=x.device)[None,None])
    w,valid,on,cap=self.scenes[R];y=lpw.forward_warp(x,w)
    y=torch.where(valid,y,.85);y=y*(1-.06*on.float())+.06*on.float();return torch.where(cap,-.6,y)
 def save_views(self,out,stem,x):
    pp=out/(stem+'paper.png');pil(x).save(pp)
    # Calculate reflection of exactly the quantized file delivered to the user.
    xx=tensor(pp,dev=self.m.device)
    pil(self.reflection(xx)).save(out/(stem+'mirror.png'))
    if stem=='':pil(self.scene(xx)).save(out/'scene.png')
 def _save(self,out,x,cfg):
    self.save_views(out,'',x)
    warp=self.m.warps(VIEWS,cfg.res,lpw.default_levels(cfg.res))[1]
    fp=self.m.footprint(warp,cfg.res)[0,0].cpu().numpy()
    Image.fromarray((fp*255).astype('uint8')).save(out/'footprint.png')
    yy,xx=np.nonzero(fp>.5);size=cfg.res//4
    cx=int(np.median(xx));cy=int(np.median(yy));x0=max(0,min(cfg.res-size,cx-size//2));y0=max(0,min(cfg.res-size,cy-size//2))
    im=Image.open(out/'paper.png');im.crop((x0,y0,x0+size,y0+size)).save(out/'crop_inside.png')
    outside=(0,cfg.res-size)
    for y in range(cfg.res-size,-1,-size//4):
      candidates=[xx for xx in range(0,cfg.res-size+1,size//4) if fp[y:y+size,xx:xx+size].max()==0]
      if candidates:outside=(candidates[0],y);break
    ox,oy=outside;im.crop((ox,oy,ox+size,oy+size)).save(out/'crop_outside.png')
    dump(out/'crops.json',{'inside':[x0,y0,size],'outside':[ox,oy,size]})
    if self.m.snaps:
      sheet=Image.new('RGB',(512*len(self.m.snaps),1050),'white');dr=ImageDraw.Draw(sheet)
      for j,(f,s) in enumerate(sorted(self.m.snaps.items())):
        im=pil(s);im.thumbnail((512,512));sheet.paste(im,(512*j,26));dr.text((512*j+10,5),f'{f:.0%}',fill='black')
        ref=pil(self.reflection(s.to(self.m.device)));ref.thumbnail((512,512));sheet.paste(ref,(512*j,538))
      sheet.save(out/'trajectory.jpg',quality=93)
    for f,tr in self.m.trace.items():
      for key,v in tr.items():
        if isinstance(v,torch.Tensor) and v.ndim==4 and v.shape[1]==3:self.save_views(out,f'trace{round(f*100):02d}_{key}_',v.to(self.m.device))
    if self.m.reint_log:
      torch.save(self.m.reint_log,out/'diagnostics.pt')
      for item in self.m.reint_log:
        for key,v in item.items():
          if isinstance(v,torch.Tensor) and v.ndim==4:self.save_views(out,f'reint{item["k"]}_{key}_',v.to(self.m.device))
        for cut,v in item['cut_sweep'].items():self.save_views(out,f'reint{item["k"]}_cut{cut}_',v.to(self.m.device))
    for i,e in enumerate(self.m.events):
      pil(e['image']).save(out/f'event{i}_Binit.png')
    if self.m.events:torch.save([{k:v for k,v in e.items() if k!='image'} for e in self.m.events],out/'events.pt')
    if cfg.object_prompts:
      for i,m in enumerate(self.m.regions):
        Image.fromarray((m[0,0].cpu().numpy()*255).round().astype('uint8')).resize((cfg.res,cfg.res)).save(out/f'region{i}.png')
    if cfg.patch_size:
      draw=ImageDraw.Draw(im)
      for i,(y,x,y1,x1) in enumerate(patch_boxes(cfg.res,cfg.res,cfg.patch_size,cfg.patch_stride)):
        draw.rectangle((x,y,x1-1,y1-1),outline='red',width=3);draw.text((x+8,y+8),str(i),fill='black')
      im.save(out/'patch_layout.png')
    torch.save(self.m.ckpts,out/'branches.pt')
 def run(self,name,prompts,seed,cfg,views=None,init=None,strength=1.,anchor=None,target=None,resume=None,dependencies=None):
    out=self.root/name;out.mkdir(parents=True,exist_ok=True)
    manifest={'name':name,'experiment':self.exp,'prompts':prompts,'seed':seed,'config':asdict(cfg),'views':views or VIEWS,
              'strength':strength,'source_hash':source_hash(),'dependencies':dependencies or {},
              'init_sha':self._tensorhash(init),'target_sha':self._tensorhash(target),'anchor_sha':self._tensorhash(anchor)}
    if resume is not None:manifest['branch_state_sha']=self._tensorhash(resume['z'])
    fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    manifest['fingerprint']=fingerprint
    mp=out/'manifest.json';done=out/'result.json';cp=out/'checkpoint.pt'
    if mp.exists() and json.loads(mp.read_text())['fingerprint']!=fingerprint:
      raise ValueError(f'run changed; use a NEW run name: {out}')
    if done.exists():
      rec=json.loads(done.read_text())
      if rec.get('completed') and all((out/f).is_file() and filehash(out/f)==h for f,h in rec['artifacts'].items()):
        print('REUSE',name,flush=True);return tensor(out/'paper.png',self.m.device),rec,out
    dump(mp,manifest)
    if cp.exists():resume=torch.load(cp,weights_only=False)
    print('START',name,'resume k',resume['k'] if resume else 0,flush=True)
    start=time.time()
    try:
      x,_,info=self.m.sample(prompts,views or VIEWS,seed,cfg,init_img=init,strength=strength,resume=resume,anchor_img=anchor,target_img=target,checkpoint_path=cp)
      assert info['completed'] and torch.isfinite(x).all()
      self._save(out,x,cfg)
      final_state=torch.load(cp,weights_only=False)
      for key in ('snaps','trace','events','reint_log'):final_state.pop(key,None)
      self.m.atomic_save(final_state,cp)
      info.update(name=name,experiment=self.exp,seed=seed,manifest=str(mp.relative_to(ROOT)),wall_seconds_including_save=time.time()-start,
                  artifacts={p.name:filehash(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.png','.jpg')})
      dump(done,info)
      with open(self.root/'records.jsonl','a') as f:f.write(json.dumps(info)+'\n')
      print('DONE',name,round(info['seconds'],1),'s',info['unet_samples'],'samples',round(info['peak_gb'],2),'GiB',flush=True)
      return tensor(out/'paper.png',self.m.device),info,out
    except Exception as e:
      dump(out/'failure.json',{'type':type(e).__name__,'message':str(e),'seconds':time.time()-start})
      raise
 @staticmethod
 def _tensorhash(x):return None if x is None else hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
