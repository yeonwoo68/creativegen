"""items_*.json -> 이미지별 지표 CSV (+ 누출 히트맵).

사용: python metrics/evaluate.py OUT.csv items_a.json [items_b.json ...] [--snaps] [--heat DIR]
  --snaps : lg item의 중간 시점 예측 이미지(snapXX)도 같은 방식으로 평가 (id에 @snapXX)
기준 정규화(같은 ref_key·배치의 plainA 대조군):
  q_rel   = q_sharp / median(ref q_sharp)        (자기 자신은 제외)
  out_rel = q_out   / median(ref q_out)          (거울 영역 밖 절대 선명도; 속임수 감시)
  leak_excess = leak_max - mean(ref leak_max)
  gain    = rv_p - leak_global ;  gain_ctrl = mean(ref rv_p - ref leak_global) ; gain_corr = gain - gain_ctrl
대조군이 없는 묶음은 같은 배치의 모든 대조군을 쓰고 ref_fallback=1 로 표시한다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
from metrics.core import Clip, load, reflect, recog, leakage, sharp_parts, legacy_ac  # noqa: E402


def eval_one(clip, clip_b, it, paper_path, heat_dir=None, tag=""):
    A = load(REPO / paper_path)
    R = reflect(A, it["layout"])
    emb = clip.image([A, R])
    sims = clip.group_sims(emb)
    ra, rv = recog(sims[0], it["target"]), recog(sims[1], it["target"])
    L = leakage(clip, A, it["target"])
    heat = L.pop("_heat")
    qi, qo = sharp_parts(A, it["layout"])
    qi2, qo2 = sharp_parts(A, it["layout"], 2)
    row = {k: v for k, v in it.items() if k not in ("snaps",)}
    row.update(id=it["id"] + tag, snap=tag[5:] if tag else "final", paper=paper_path,
               a_top1=ra["top1"], a_rank=ra["rank"],
               rv_rank=rv["rank"], rv_p=rv["p"], rv_sim=rv["sim"], rv_margin=rv["margin"], rv_top1=rv["top1"], rv_rank_obj=rv["rank_obj"], rv_p_obj=rv["p_obj"],
               rv_top5="|".join(rv["top5"]),
               q_in=qi, q_out=qo, q_sharp=qi / qo, q_sharp2=qi2 / qo2, **L)
    if it.get("label_a"):
        for name, c in (("L14", clip), ("B32", clip_b)):
            e = emb if c is clip else c.image([A, R])
            ac = legacy_ac(c, e[0], e[1], it["label_a"], it["label_b"])
            row.update({f"legacy_A_{name}": ac["A"], f"legacy_Crow_{name}": ac["C_row"], f"legacy_Ccol_{name}": ac["C_col"]})
    if heat_dir is not None and it["kind"] == "lg":
        h = (np.clip(heat, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(h).resize((256, 256)).save(Path(heat_dir) / f"{it['id']}{tag.replace('@', '_')}.png")
    return row


def normalise(df):
    refs = df[(df.kind == "plainA") & (df.snap == "final")]
    out = []
    for _, r in df.iterrows():
        g = refs[(refs.ref_key == r.ref_key) & (refs.layout == r.layout) & (refs.id != r.id)]
        fb = 0
        if len(g) == 0:
            g = refs[(refs.layout == r.layout) & (refs.id != r.id)]
            fb = 1
        out.append(dict(
            q_rel=r.q_sharp / g.q_sharp.median(), q_rel2=r.q_sharp2 / g.q_sharp2.median(),
            out_rel=r.q_out / g.q_out.median(),
            leak_excess=r.leak_max - g.leak_max.mean(),
            leak_obj_excess=r.leak_obj_max - g.leak_obj_max.mean(),
            gain=r.rv_p - r.leak_global, gain_ctrl=(g.rv_p - g.leak_global).mean(),
            n_refs=len(g), ref_fallback=fb))
    extra = pd.DataFrame(out, index=df.index)
    df = pd.concat([df, extra], axis=1)
    df["gain_corr"] = df.gain - df.gain_ctrl
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("items", nargs="+")
    ap.add_argument("--snaps", action="store_true")
    ap.add_argument("--heat", default=None)
    args = ap.parse_args()
    items = []
    for f in args.items:
        items += json.loads(Path(f).read_text())
    if args.heat:
        Path(args.heat).mkdir(parents=True, exist_ok=True)
    clip = Clip("openai/clip-vit-large-patch14")
    clip_b = Clip("openai/clip-vit-base-patch32")
    rows = []
    for n, it in enumerate(items):
        rows.append(eval_one(clip, clip_b, it, it["paper"], args.heat))
        if args.snaps and it.get("snaps"):
            for k, p in sorted(it["snaps"].items()):
                rows.append(eval_one(clip, clip_b, it, p, args.heat, tag=f"@snap{int(k):02d}"))
        if n % 20 == 0:
            print(f"{n + 1}/{len(items)}", flush=True)
    df = normalise(pd.DataFrame(rows))
    df.to_csv(args.out, index=False)
    print("wrote", args.out, len(df))


if __name__ == "__main__":
    main()
