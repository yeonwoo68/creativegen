"""AN_v10 explicit mathematical operators; no model weights or hidden global state."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from lg import lpw


def clean(z, eps, a):
    return (z - (1-a).sqrt()*eps)/a.sqrt()


def noise(clean_latent, n, a):
    return a.sqrt()*clean_latent+(1-a).sqrt()*n


def ddim(z, x0, a, ap, direction=None):
    if direction is None:
        direction=(z-a.sqrt()*x0)/(1-a).sqrt()
    return ap.sqrt()*x0+(1-ap).sqrt()*direction


def mix_noise(n, fresh, rho):
    if not 0 <= rho <= 1:
        raise ValueError('rho outside [0,1]')
    return math.sqrt(1-rho*rho)*n+rho*fresh


def apg(dc, du, scale, previous=None, momentum=-0.5, radius=15., eta=0.):
    """Paper Algorithm 1 in denoised space. Returns guided clean and UNCLIPPED momentum."""
    m=dc-du
    if previous is not None:
        m=m+momentum*previous
    d=m
    if radius>0:
        d=d*(radius/d.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp(max=1).view(-1,1,1,1)
    # Double precision projection, as in published algorithm.
    base=dc.double(); v=d.double(); dims=tuple(range(1,dc.ndim))
    parallel=(v*base).sum(dims,keepdim=True)/base.square().sum(dims,keepdim=True).clamp_min(1e-24)*base
    update=(v+(eta-1)*parallel).to(dc.dtype)
    return dc+(scale-1)*update,m


def lowpass(x, cut, levels=None):
    if cut==0:return x
    g=lpw.gaussian_pyramid(x,levels or max(cut+1,lpw.default_levels(x.shape[-1])))
    if cut>=len(g):raise ValueError('cut beyond pyramid')
    y=g[cut]
    for k in range(cut-1,-1,-1):y=lpw.up(y,g[k].shape[-2:])
    return y


def mirror_bands(x, weights=(1.,1.,0.,0.), levels=None):
    """Coarse L5, midcoarse L4-L5, mid L3-L4, fine x-L3.
    P3 is weights (1,1,1,0), exactly L3. F1=(1,.5,0,0).
    These are overlapping filter responses, NOT ideal frequency rectangles.
    """
    l3,l4,l5=[lowpass(x,c,max(levels or 0,6)) for c in (3,4,5)]
    return weights[0]*l5+weights[1]*(l4-l5)+weights[2]*(l3-l4)+weights[3]*(x-l3)


def regional_blend(global_eps, regional_eps, masks, strength):
    if len(regional_eps)!=len(masks):raise ValueError('mask/prompt count mismatch')
    numerator=global_eps.clone(); denominator=torch.ones_like(global_eps[:,:1])
    for e,m in zip(regional_eps,masks):
        numerator=numerator+strength*m*e;denominator=denominator+strength*m
    return numerator/denominator


def region_masks(footprint, count=4):
    """Algorithmic spatial bins; no manual subject segmentation/layout, no VLM.
    Soft Voronoi bins on observed footprint bounding box. Sum equals footprint.
    """
    _,_,h,w=footprint.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=footprint.device),torch.arange(w,device=footprint.device),indexing='ij')
    pts=torch.nonzero(footprint[0,0]>.1)
    if not len(pts):return [footprint.clone() for _ in range(count)]
    lo=pts.amin(0).float();hi=pts.amax(0).float(); span=(hi-lo).clamp_min(2)
    centers=[(.25,.25),(.25,.75),(.75,.25),(.75,.75)]
    scores=[]
    for fy,fx in centers[:count]:
        dist=((yy-lo[0]-fy*span[0])/(span[0]*.35))**2+((xx-lo[1]-fx*span[1])/(span[1]*.35))**2
        scores.append(-dist)
    weights=torch.stack(scores).softmax(0)
    return [weights[i][None,None]*footprint for i in range(count)]


def patch_boxes(h,w,size,stride):
    if not 0<stride<=size:raise ValueError('patch stride must be in (0,size]')
    size=min(size,h,w)
    def starts(n):return sorted(set(list(range(0,n-size+1,stride))+[n-size]))
    return [(y,x,y+size,x+size) for y in starts(h) for x in starts(w)]


def patch_window(h,w,device):
    # Positive floor prevents undefined boundary pixels. Normalization is explicit.
    a=torch.hann_window(h,periodic=False,device=device).clamp_min(.05)
    b=torch.hann_window(w,periodic=False,device=device).clamp_min(.05)
    return (a[:,None]*b[None,:])[None,None]


def aggregate_patches(shape,boxes,predictions):
    if len(boxes)!=len(predictions):raise ValueError('patch count mismatch')
    acc=predictions[0].new_zeros(shape);den=acc[:,:1].clone()
    for (y,x,y1,x1),p in zip(boxes,predictions):
        win=patch_window(y1-y,x1-x,p.device)
        acc[:,:,y:y1,x:x1]+=p*win;den[:,:,y:y1,x:x1]+=win
    if (den==0).any():raise ValueError('uncovered pixels')
    return acc/den,den


def compatibility(a,b,warp,footprint):
    """A frozen before candidate evaluation; proxy of required geometry correction, not semantics."""
    wa=lpw.forward_warp(a,warp);r=b-wa
    l4=lowpass(r,4,warp.levels)*warp.valid
    inv=lpw.collapse(lpw.inverse_warp(lowpass(r,3,warp.levels)*warp.valid,warp)[0])
    def mean_mask(x,m):return float((x.abs()*m).sum()/(m.sum()*x.shape[1]).clamp_min(1))
    def edge(x):return x[:,:,:,1:]-x[:,:,:,:-1]
    comp={'mirror_l4':mean_mask(l4,warp.valid),'paper_correction':mean_mask(inv,footprint),
          'edge_mismatch':mean_mask(edge(b)-edge(wa),warp.valid[:,:,:,1:])}
    comp['cost']=comp['mirror_l4']+.5*comp['paper_correction']+.25*comp['edge_mismatch']
    return comp,inv
