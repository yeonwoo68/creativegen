"""AN_v9 E18: footprint leak score (누출 점수 v9).
The v0 leak (AnamorphosisEvaluation leakage) looks at whole-print crops in one orientation with whole-object
phrases.  Visible leaks in AN_v8 were parts of B (a lion face, owl wings) inside the mirror footprint, often
rotated by the unwrapping.  v9 score:
  crops   windows of 1/2, 1/3, 1/4 print size (stride half the size) whose footprint coverage >= 0.5,
          + the footprint bounding box, + its 48-px low-pass, + the bounding box with the outside greyed
  rotations 0/90/180/270 (the unwrapped B is rotated around the cylinder)
  text    the 65 concept groups; the TARGET group gets extra part phrases (PARTS) - same for every method,
          so the plain-A reference absorbs the bias (excess = score - mean plain-A score of the same pair)
  leak_fp = max over crops and rotations of softmax(100 * group sims)[target]
  leak_fp_top5 = mean of the 5 largest crop values (less sensitive to one lucky crop)"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "AnamorphosisEvaluation"))
from metrics import core  # noqa: E402

PARTS = {
    "panther": ["a black panther's face", "a big cat's head", "black panther fur", "a panther's eyes"],
    "lion": ["a lion's face", "a lion's mane", "a lion's eyes and nose"],
    "cheetah": ["a cheetah's face", "cheetah spots fur", "a cheetah's head"],
    "polar_bear": ["a polar bear's face", "a polar bear's head", "white bear fur"],
    "fox": ["a fox's face", "a fox's ears and snout", "a fox's tail"],
    "cougar": ["a cougar's face", "a big cat's head", "a puma's eyes"],
    "turtle": ["a turtle's shell", "a turtle's head", "a turtle's flippers"],
    "iguana": ["an iguana's head", "lizard scales", "a lizard's eye"],
    "butterfly": ["butterfly wings", "a butterfly wing pattern"],
    "octopus": ["octopus tentacles", "an octopus head", "suction cups on a tentacle"],
    "owl": ["an owl's face", "owl eyes", "owl wings and feathers", "an owl's beak"],
    "small_bird": ["a hummingbird's beak", "bird wings", "a small bird's head"],
    "parrot": ["a parrot's head", "parrot wings", "a parrot's beak"],
    "woman_face": ["a woman's eyes", "a woman's lips", "a human face", "a woman's nose"],
}
N = core.N


class Leak9:
    def __init__(self, clip: core.Clip | None = None, layout="paper"):
        self.clip = clip or core.Clip("openai/clip-vit-large-patch14")
        self.layout = layout
        F = core.footprint(layout).astype(bool)
        self.F = F
        self.boxes = []
        for frac in (1 / 2, 1 / 3, 1 / 4):
            s = int(N * frac); st = s // 2
            for y in range(0, N - s + 1, st):
                for x in range(0, N - s + 1, st):
                    if F[y:y + s, x:x + s].mean() >= 0.5:
                        self.boxes.append((x, y, s))
        ys, xs = np.nonzero(F)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        s = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        self.bb = (int(np.clip(cx - s // 2, 0, N - s)), int(np.clip(cy - s // 2, 0, N - s)), int(s))
        self._T = {}

    def text(self, target):
        if target not in self._T:
            T, owner = self.clip.G
            ti = core.GROUPS.index(target)
            extra = self.clip.text(PARTS.get(target, []))
            T2 = torch.cat([T, extra]) if len(extra) else T
            o2 = torch.cat([owner, torch.full((len(extra),), ti, device=owner.device)]) if len(extra) else owner
            self._T[target] = (T2, o2, ti)
        return self._T[target]

    def crops(self, a):
        out = [a[y:y + s, x:x + s] for x, y, s in self.boxes]
        x, y, s = self.bb
        bb = a[y:y + s, x:x + s]
        out.append(bb)
        out.append(np.asarray(Image.fromarray((bb * 255).astype(np.uint8)).resize((48, 48), Image.LANCZOS)
                              .resize((224, 224), Image.BICUBIC), np.float32) / 255)
        m = self.F[y:y + s, x:x + s, None]
        out.append(np.where(m, bb, 0.5).astype(np.float32))
        return out

    @torch.no_grad()
    def score(self, a: np.ndarray, target: str) -> dict:
        """a: (1024,1024,3) float in [0,1]."""
        T, owner, ti = self.text(target)
        cs = self.crops(a)
        allc = []
        for k in range(4):
            allc += [np.rot90(c, k).copy() for c in cs]
        e = self.clip.image(allc)
        s = e @ T.T
        g = torch.full((e.shape[0], len(core.GROUPS)), -1.0, device=e.device)
        g = g.scatter_reduce(1, owner[None].expand_as(s), s, reduce="amax", include_self=True)
        p = torch.softmax(g * 100.0, 1)[:, ti].cpu().numpy()
        n = len(cs)
        p0 = p[:n]
        return {"leak_fp": float(p.max()), "leak_fp_top5": float(np.sort(p)[-5:].mean()),
                "leak_fp_rot0": float(p0.max()), "leak_fp_bb": float(p[n - 3::n].max()),
                "leak_fp_n": n}

    def score_path(self, path, target):
        return self.score(core.load(path), target)

    def score_tensor(self, x, target):
        """x: (1,3,H,W) in [-1,1]."""
        a = ((x[0].permute(1, 2, 0).float().cpu().numpy() + 1) / 2).clip(0, 1)
        if a.shape[0] != N:
            a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((N, N), Image.BICUBIC), np.float32) / 255
        return self.score(a, target)

    def reveal_tensor(self, x, target):
        """reveal on the computed reflection of print x: dict(rank, p) as in v0."""
        a = ((x[0].permute(1, 2, 0).float().cpu().numpy() + 1) / 2).clip(0, 1)
        R = core.reflect(a, self.layout)
        sims = self.clip.group_sims(self.clip.image([R]))
        return core.recog(sims[0], target)


def add_columns(csv_path, repo=REPO):
    """append v9 leak columns (+ excess vs plain A of the same ref_key) to a metrics CSV."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    L = Leak9()
    rows = [L.score_path(repo / p, t) for p, t in zip(df.paper, df.target)]
    for k in rows[0]:
        df[k] = [r[k] for r in rows]
    refs = df[(df.kind == "plainA") & (df.snap == "final")]
    for k in ("leak_fp", "leak_fp_top5"):
        df[k + "_excess"] = [r[k] - refs[(refs.ref_key == r.ref_key) & (refs.id != r.id)][k].mean() for _, r in df.iterrows()]
    df.to_csv(csv_path, index=False)
    return df


if __name__ == "__main__":
    add_columns(sys.argv[1])
    print("leak9 columns added", sys.argv[1])
