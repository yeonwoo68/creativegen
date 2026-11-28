import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from ops import *
from enhance import IdentitySelfAttention,perturbed_attention,freeu

torch.set_num_threads(2)
class MathTests(unittest.TestCase):
 def setUp(self):torch.manual_seed(7)
 def test_apg_cfg_equivalence(self):
  c,u=torch.randn(2,4,8,8),torch.randn(2,4,8,8)
  d,_=apg(c,u,7.5,momentum=0,radius=0,eta=1)
  torch.testing.assert_close(d,u+7.5*(c-u))
 def test_apg_orthogonal_and_cap(self):
  c,u=torch.randn(2,4,8,8),torch.randn(2,4,8,8)
  d,_=apg(c,u,2,radius=3,eta=0);delta=d-c
  self.assertLess(float((delta*c).sum((1,2,3)).abs().max()),1e-4)
  self.assertLessEqual(float(delta.flatten(1).norm(dim=1).max()),3.00001)
 def test_apg_momentum_not_clipped(self):
  c=torch.ones(1,4,8,8);u=-c
  _,m=apg(c,u,3,previous=c,momentum=-.5,radius=.1)
  torch.testing.assert_close(m,1.5*c)
 def test_apg_zero(self):
  z=torch.zeros(1,4,8,8);d,_=apg(z,z,15);self.assertTrue(torch.isfinite(d).all())
 def test_noise_clean_inverse(self):
  x,n=torch.randn(2,4,8,8),torch.randn(2,4,8,8);a=torch.tensor(.4)
  torch.testing.assert_close(clean(noise(x,n,a),n,a),x)
 def test_cfgpp_unconditional(self):
  z=torch.randn(1,4,8,8);a=torch.tensor(.3);ap=torch.tensor(.5);u=torch.randn_like(z);v=torch.randn_like(z)
  x=clean(z,u+.6*(v-u),a)
  torch.testing.assert_close(ddim(z,x,a,ap,u),ap.sqrt()*x+(1-ap).sqrt()*u)
  self.assertGreater(float((ddim(z,x,a,ap,u)-ddim(z,x,a,ap)).abs().mean()),.01)
 def test_terminal(self):
  z=torch.randn(1,4,8,8);x=torch.randn_like(z)
  torch.testing.assert_close(ddim(z,x,torch.tensor(.9),torch.tensor(1.)),x)
 def test_noise_mixing_variance(self):
  x,y=torch.randn(300000),torch.randn(300000);n=mix_noise(x,y,.7)
  self.assertLess(abs(float(n.var())-1),.01)
  torch.testing.assert_close(mix_noise(x,y,0),x)
 def test_composition_cost_identity_and_constant(self):
  from lg.geometry import make_view
  uv,valid=make_view('identity',128);w=lpw.Warp(uv,valid,128,6,'cpu');w.identity=True
  a=torch.zeros(1,3,128,128);fp=torch.ones(1,1,128,128)
  score,inv=compatibility(a,a,w,fp);self.assertEqual(score['cost'],0.);self.assertEqual(float(inv.abs().sum()),0.)
  # Identity optics + constant .2 discrepancy: lowpasses preserve DC and edge mismatch is zero.
  score,_=compatibility(a,a+.2,w,fp)
  self.assertAlmostEqual(score['cost'],.3,places=6)
  self.assertAlmostEqual(score['edge_mismatch'],0.,places=7)
 def test_band_sum_is_p3(self):
  x=torch.randn(1,3,128,128)
  torch.testing.assert_close(mirror_bands(x,(1,1,1,0)),lowpass(x,3),atol=1e-7,rtol=1e-5)
 def test_band_full_identity(self):
  x=torch.randn(1,3,128,128)
  torch.testing.assert_close(mirror_bands(x,(1,1,1,1)),x)
 def test_region_partition(self):
  fp=torch.rand(1,1,32,32);m=region_masks(fp)
  torch.testing.assert_close(sum(m),fp)
 def test_region_outside_and_locality(self):
  g=torch.randn(1,4,32,32);mask=torch.zeros(1,1,32,32);mask[:,:,5:10,3:10]=1
  out=regional_blend(g,[g+2],[mask],2)
  torch.testing.assert_close(out[:,:,:5],g[:,:,:5]);self.assertGreater(float((out-g).abs().sum()),1)
 def test_region_zero(self):
  g=torch.randn(1,4,32,32);torch.testing.assert_close(regional_blend(g,[g+1],[torch.ones_like(g[:,:1])],0),g)
 def test_patch_overlap_identity(self):
  x=torch.randn(1,4,31,37);boxes=patch_boxes(31,37,16,8);ps=[x[:,:,y:y1,x0:x1] for y,x0,y1,x1 in boxes]
  r,den=aggregate_patches(x.shape,boxes,ps);torch.testing.assert_close(r,x);self.assertTrue((den>0).all())
 def test_patch_order(self):
  boxes=patch_boxes(32,32,16,8);ps=[torch.randn(1,4,16,16) for b in boxes]
  a,_=aggregate_patches((1,4,32,32),boxes,ps);b,_=aggregate_patches((1,4,32,32),boxes[::-1],ps[::-1]);torch.testing.assert_close(a,b)
 def test_patch_hole_rejected(self):
  with self.assertRaises(ValueError):aggregate_patches((1,4,32,32),[(0,0,16,16)],[torch.ones(1,4,16,16)])
 def test_freeu_installed_formula(self):
  from diffusers.utils.torch_utils import apply_freeu
  # Installed diffusers variant: constant scaling of first half of backbone channels.
  x=torch.randn(1,8,16,16);skip=torch.ones(1,4,16,16)
  for stage,beta,scale in ((0,1.3,.9),(1,1.4,.2),(2,1.,1.)):
   got_h,got_skip=apply_freeu(stage,x.clone(),skip.clone(),b1=1.3,b2=1.4,s1=.9,s2=.2)
   expected=x.clone();expected[:,:4]*=beta
   torch.testing.assert_close(got_h,expected)
   # A constant skip tensor has only DC; central-frequency filter must multiply it by s.
   torch.testing.assert_close(got_skip,skip*scale)
 def test_pag_identity(self):
  from diffusers.models.attention_processor import Attention
  a=Attention(query_dim=16,heads=2,dim_head=8,residual_connection=True)
  x=torch.randn(1,12,16);y=IdentitySelfAttention()(a,x)
  torch.testing.assert_close(y,(a.to_out[1](a.to_out[0](a.to_v(x)))+x)/a.rescale_output_factor)
 def test_small_guidance_state_is_not_beta_scaling(self):
  # With an explicit nonlinear next-step B denoiser, persistent B changes next prediction.
  a=torch.tensor([.3,-.2]);b=torch.tensor([.9,.4]);gamma=.5;beta=.8
  compatible=b+gamma*(a-b)
  # Same-step mixture IS beta shrink; document the identity rather than call it new.
  torch.testing.assert_close(a+beta*(compatible-a),a+beta*(1-gamma)*(b-a))
  next_b=lambda x: x.square()+.1*x
  self.assertFalse(torch.allclose(next_b(compatible),next_b(b)))
if __name__=='__main__':unittest.main(verbosity=2)
