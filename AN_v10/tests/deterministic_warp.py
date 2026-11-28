"""CPU inverse-scatter for exact algorithmic comparisons only, NEVER production generation.
CUDA grid_sample backward uses atomic reductions; same-seed bit equality is not expected.
"""
import torch
from lg import lpw
original=lpw.inverse_warp
cache={}
def inverse(y,w,*args,**kwargs):
    if w.identity:return original(y,w,*args,**kwargs)
    key=id(w)
    if key not in cache:
        c=object.__new__(lpw.Warp);c.__dict__={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in w.__dict__.items()};cache[key]=c
    l,m=original(y.cpu(),cache[key],*args,**kwargs)
    return [x.to(y.device) for x in l],[x.to(y.device) for x in m]
original_up_adjoint=lpw._up_adjoint
def up_adjoint(x):return original_up_adjoint(x.cpu()).to(x.device)
lpw._up_adjoint=up_adjoint
