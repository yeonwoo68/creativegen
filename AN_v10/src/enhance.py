"""Training-free attention and U-Net modifications. Sources: audit/sources.json."""
from contextlib import contextmanager

class IdentitySelfAttention:
    """PAG perturbation branch only: attention matrix = identity, hence output=V.
    Called in a separate conditional forward; original attention processors are restored.
    """
    def __call__(self,attn,hidden_states,encoder_hidden_states=None,attention_mask=None,temb=None,*args,**kwargs):
        if encoder_hidden_states is not None:raise ValueError('PAG must not replace cross attention')
        residual=hidden_states
        if attn.spatial_norm is not None:hidden_states=attn.spatial_norm(hidden_states,temb)
        ndim=hidden_states.ndim
        if ndim==4:
            b,c,h,w=hidden_states.shape; hidden_states=hidden_states.view(b,c,h*w).transpose(1,2)
        if attn.group_norm is not None:hidden_states=attn.group_norm(hidden_states.transpose(1,2)).transpose(1,2)
        out=attn.to_out[1](attn.to_out[0](attn.to_v(hidden_states)))
        if ndim==4:out=out.transpose(1,2).reshape(b,c,h,w)
        if attn.residual_connection:out=out+residual
        return out/attn.rescale_output_factor

@contextmanager
def perturbed_attention(unet):
    old=dict(unet.attn_processors)
    keys=[k for k in old if k.startswith('mid_block.') and k.endswith('attn1.processor')]
    if not keys:raise ValueError('no midblock self attention found')
    new=dict(old)
    for k in keys:new[k]=IdentitySelfAttention()
    unet.set_attn_processor(new)
    try:yield keys
    finally:unet.set_attn_processor(dict(old))

@contextmanager
def freeu(unet,enabled):
    if enabled:unet.enable_freeu(s1=.9,s2=.2,b1=1.3,b2=1.4)
    try:yield
    finally:
        if enabled:unet.disable_freeu()
