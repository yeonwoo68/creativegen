import sys,unittest,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'src'),str(R/'experiments')]
import torch
from lg import lpw
from lg.geometry import make_view
from runner import VIEWS
from ops import lowpass
from constrained_detail import down_graph,graph_forward,graph_lowpass,MirrorLowpass,preserve_detail

torch.set_num_threads(2)
class AdjointTests(unittest.TestCase):
 def setUp(self):torch.manual_seed(41)
 def test_down_value_and_graph(self):
  for n in (4,16,64,128):
   x=torch.randn(1,3,n,n,requires_grad=True);y=down_graph(x)
   torch.testing.assert_close(y,lpw.down(x),atol=2e-7,rtol=2e-5)
   g,=torch.autograd.grad(y.square().sum(),x);self.assertGreater(float(g.norm()),0)
 def test_forward_and_lowpass_values(self):
  uv,v=make_view(VIEWS[1],128);w=lpw.Warp(uv,v,128,5,'cpu');x=torch.randn(1,3,128,128)
  torch.testing.assert_close(graph_forward(x,w),lpw.forward_warp(x,w),atol=4e-7,rtol=3e-5)
  torch.testing.assert_close(graph_lowpass(x,3),lowpass(x,3),atol=2e-7,rtol=2e-5)
 def test_actual_mirror_adjoint_and_finite_difference(self):
  uv,v=make_view(VIEWS[1],64);w=lpw.Warp(uv,v,64,4,'cpu');x=torch.randn(1,3,64,64);y=torch.randn_like(x);op=MirrorLowpass(w,x.shape,3)
  left=(op(x)*y).sum();right=(x*op.adjoint(y)).sum()
  torch.testing.assert_close(left,right,atol=2e-5,rtol=2e-5)
  direction=torch.randn_like(x);h=1e-3
  fd=((op(x+h*direction)-op(x-h*direction))*y).sum()/(2*h)
  exact=(direction*op.adjoint(y)).sum();torch.testing.assert_close(fd,exact,atol=.003,rtol=.003)
 def test_float64_geometry_agreement_and_adjoint(self):
  uv,v=make_view(VIEWS[1],128);w=lpw.Warp(uv,v,128,5,'cpu');x=torch.randn(1,3,128,128)
  torch.testing.assert_close(graph_forward(x.double(),w).float(),lpw.forward_warp(x,w),atol=2e-6,rtol=5e-5)
  op=MirrorLowpass(w,x.shape,4);y=torch.randn_like(x).double();xd=x.double()
  torch.testing.assert_close((op(xd)*y).sum(),(xd*op.adjoint(y)).sum(),atol=1e-11,rtol=1e-11)
 def test_normalized_inverse_is_not_adjoint_up_to_scale(self):
  uv,v=make_view(VIEWS[1],64);w=lpw.Warp(uv,v,64,4,'cpu');y=torch.randn(1,3,64,64);op=MirrorLowpass(w,y.shape,3)
  true_transpose=op.adjoint(y);normalized_inverse=lpw.collapse(lpw.inverse_warp(graph_lowpass(y,3),w)[0])
  scale=(normalized_inverse*true_transpose).sum()/true_transpose.square().sum()
  residual=(normalized_inverse-scale*true_transpose).norm()/normalized_inverse.norm()
  self.assertGreater(float(residual),.05)
 def test_dense_regularized_formula(self):
  A=torch.randn(12,20,dtype=torch.float64);d=torch.randn(20,dtype=torch.float64);reg=.03
  class Dense:
   def __call__(self,x):return A@x
   def adjoint(self,y):return A.T@y
  got,info=preserve_detail(d,Dense(),rho=.7,regularizer=reg,maxiter=30,rtol=1e-10)
  expected=d-.7*A.T@torch.linalg.solve(A@A.T+reg*torch.eye(12,dtype=A.dtype),A@d)
  torch.testing.assert_close(got,expected,atol=1e-8,rtol=1e-8);self.assertTrue(info['converged'])
 def test_zero_and_rho_zero(self):
  class Identity:
   def __call__(self,x):return x
   def adjoint(self,x):return x
  z=torch.zeros(3);x=torch.randn(3)
  self.assertTrue(torch.equal(preserve_detail(z,Identity())[0],z));self.assertTrue(torch.equal(preserve_detail(x,Identity(),rho=0)[0],x))
 def test_suppression_and_detail_retention(self):
  uv,v=make_view(VIEWS[1],64);w=lpw.Warp(uv,v,64,4,'cpu');x=torch.randn(1,3,64,64);op=MirrorLowpass(w,x.shape,3)
  y,info=preserve_detail(x,op,maxiter=64,regularizer=.001)
  self.assertLess(info['lowpass_delta_rms_after'],.2*info['lowpass_delta_rms_before'])
  self.assertGreater(info['detail_energy_ratio'],.8)
if __name__=='__main__':unittest.main(verbosity=2)
