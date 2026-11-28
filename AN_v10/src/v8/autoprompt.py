"""P3 automatic structure-based prompt selection (E11/E16).
Unwrap the plain-SDXL B image onto the print (LPW inverse warp = what B looks like on the paper), crop the
mirror footprint, and rank a fixed vocabulary of scene objects (no animals/faces) by CLIP ViT-L/14 similarity.
The top-3 object phrases are appended to the short A prompt:  A + ", with o1, o2 and o3".
The vocabulary was fixed before any E11 generation."""
import numpy as np
import torch
from PIL import Image

from lg import lpw
from v8.common import warp, footprint_np, to_t, DEV

VOCAB = ["dark caves", "curved rock ridges", "rounded boulders", "round flower beds", "stone arches", "round rosettes",
         "haystacks", "a winding river", "a waterfall", "tree trunks", "ferns", "hanging vines", "mushrooms", "round windows",
         "domes", "towers", "bridges", "rooftops", "stairs", "cliffs", "sand dunes", "ocean waves", "small ponds",
         "round stones", "pebbles", "fallen logs", "shrubs", "flower bushes", "sunflowers", "large leaves", "pine cones",
         "clouds", "a full moon", "rolling hills", "terraced fields", "wooden fences", "winding paths", "paper lanterns",
         "wagon wheels", "gears", "seashells", "coral branches", "crystals", "icicles", "snowdrifts", "tents", "boats",
         "barrels", "columns", "fountains", "rock pillars", "tree stumps", "moss mounds", "palm fronds", "cactus",
         "swirling clouds", "mountain peaks", "a cave entrance", "arched doorways", "market stalls"]
_CLIP = None


def _clip():
    global _CLIP
    if _CLIP is None:
        from transformers import CLIPModel, CLIPProcessor
        m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).to(DEV).eval()
        _CLIP = (m, CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14"))
    return _CLIP


def unwrap(b_img_path):
    """plain B (mirror-frame image) -> print-space picture inside the footprint (grey outside)."""
    w = warp()
    y = to_t(b_img_path)
    laps, _ = lpw.inverse_warp(y * w.valid, w)
    x = lpw.collapse(laps).clamp(-1, 1)
    fp = torch.from_numpy(footprint_np()).to(DEV)[None, None]
    x = torch.where(fp, x, torch.zeros_like(x))
    a = ((x[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    ys, xs = np.nonzero(footprint_np())
    return Image.fromarray(a).crop((xs.min(), ys.min(), xs.max(), ys.max()))


@torch.no_grad()
def select(b_img_path, k=3):
    m, p = _clip()
    im = unwrap(b_img_path)
    ie = m.get_image_features(**p(images=[im], return_tensors="pt").to(DEV, torch.float16) if False else
                              {"pixel_values": p(images=[im], return_tensors="pt")["pixel_values"].to(DEV, torch.float16)})
    te = m.get_text_features(**p(text=[f"a picture of {v}" for v in VOCAB], return_tensors="pt", padding=True).to(DEV))
    ie = ie / ie.norm(dim=-1, keepdim=True); te = te / te.norm(dim=-1, keepdim=True)
    s = (ie @ te.T)[0].float().cpu().numpy()
    order = np.argsort(-s)[:k]
    return [VOCAB[i] for i in order], [float(s[i]) for i in order], im


def compose(a_prompt, objs):
    return f"{a_prompt}, with {objs[0]}, {objs[1]} and {objs[2]}"
