"""평가 대상 목록(items) 만들기. 원본 파일은 옮기지 않고 경로만 기록한다.

item = {id, set, source, kind, pair, layout, target, paper, mirror?, ref_key, method, seed}
  kind  : lg (아나모르포시스) | plainA (배경만 그린 일반 SDXL) | plainB (숨은 대상만 그린 일반 SDXL)
  ref_key: 같은 A 프롬프트 대조군 묶음 키
사용: python benchmark/build_items.py existing|E2|E3
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
AN1 = {"canyon_bull": "bull", "dunes_jellyfish": "jellyfish", "hills_turtle": "turtle", "pass_lion": "lion",
       "street_cheetah": "cheetah", "tulips_fox": "fox"}
AN1_LABEL = {"hills_turtle": ("rolling hills in golden light", "a turtle"),
             "canyon_bull": ("a sunlit canyon with straight cliffs", "a bull"),
             "dunes_jellyfish": ("desert dunes at sunset", "a jellyfish"),
             "street_cheetah": ("a cobblestone street", "a cheetah"),
             "tulips_fox": ("a flower garden with rows of tulips", "a fox"),
             "pass_lion": ("a mountain pass", "a lion")}
AN7 = {"p00": "iguana", "p01": "seal", "p02": "cheetah", "p03": "polar_bear", "p04": "helmet", "p05": "otter",
       "p06": "panther", "p07": "fox", "p08": "bat", "p09": "iguana"}


def rel(p):
    return str(Path(p).relative_to(REPO))


def existing():
    items = []
    an7 = {e["id"]: (e["a"], e["b"]) for e in json.loads((REPO / "AN_v7/paper_ref/index.json").read_text())}
    R = REPO / "AN_v1/results"
    for pair, tgt in AN1.items():
        for f in sorted((R / "cylinder").glob(f"cyl_{pair}__lg__s*__canon.png")):
            s = int(re.search(r"__s(\d+)__", f.name).group(1))
            items.append(dict(id=f"an1_{pair}_lg_s{s}", source="AN_v1", kind="lg", pair=f"an1_{pair}", layout="v1",
                              target=tgt, paper=rel(f), mirror=rel(str(f).replace("__canon", "__cylinder")),
                              ref_key=f"an1_{pair}", method="lg", seed=s))
        for m in ("eps_latent", "x0_latent"):
            for f in sorted((R / "ablation").glob(f"cyl_{pair}__{m}__s*__canon.png")):
                s = int(re.search(r"__s(\d+)__", f.name).group(1))
                items.append(dict(id=f"an1_{pair}_{m}_s{s}", source="AN_v1", kind="lg", pair=f"an1_{pair}", layout="v1",
                                  target=tgt, paper=rel(f), mirror=rel(str(f).replace("__canon", "__cylinder")),
                                  ref_key=f"an1_{pair}", method=m, seed=s))
        for ab, kind in (("A", "plainA"), ("B", "plainB")):
            for f in sorted((R / "reference").glob(f"cyl_{pair}_{ab}__plain__s*__canon.png")):
                s = int(re.search(r"__s(\d+)__", f.name).group(1))
                items.append(dict(id=f"an1_{pair}_{kind}_s{s}", source="AN_v1", kind=kind, pair=f"an1_{pair}",
                                  layout="v1", target=tgt, paper=rel(f), ref_key=f"an1_{pair}", method="plain", seed=s))
    R = REPO / "AN_v7/results"
    for pid, tgt in AN7.items():
        for f in sorted((R / "repro").glob(f"{pid}__s*__canon.png")):
            s = int(re.search(r"__s(\d+)__", f.name).group(1))
            items.append(dict(id=f"an7_{pid}_lg_s{s}", source="AN_v7", kind="lg", pair=f"an7_{pid}", layout="paper",
                              target=tgt, paper=rel(f), mirror=rel(str(f).replace("__canon", "__mirror")),
                              ref_key=f"an7_{pid}", method="lg", seed=s))
        for f in sorted((R / "plain").glob(f"{pid}__s*__plainA.png")):
            s = int(re.search(r"__s(\d+)__", f.name).group(1))
            items.append(dict(id=f"an7_{pid}_plainA_s{s}", source="AN_v7", kind="plainA", pair=f"an7_{pid}",
                              layout="paper", target=tgt, paper=rel(f), ref_key=f"an7_{pid}", method="plain", seed=s))
            items.append(dict(id=f"an7_{pid}_plainB_s{s}", source="AN_v7", kind="plainB", pair=f"an7_{pid}",
                              layout="paper", target=tgt, paper=rel(str(f).replace("plainA", "plainB")),
                              ref_key=f"an7_{pid}", method="plain", seed=s))
    for it in items:
        key = it["pair"][4:]
        it["label_a"], it["label_b"] = AN1_LABEL[key] if it["source"] == "AN_v1" else an7[key]
    return items


def generated(exp):
    pairs = {p["id"]: p for p in json.loads((ROOT / "configs/pairs.json").read_text())["pairs"]}
    items = []
    d = ROOT / "experiments" / exp / "images"
    for f in sorted(d.glob("*__paper.png")):
        pid, kind, s = re.match(r"(.+?)__(.+?)__s(\d+)__paper", f.name).groups()
        s = int(s)
        base = dict(pair=pid, target=pairs[pid]["target"], paper=rel(f), ref_key=pid, seed=s, source=exp,
                    label_a=pairs[pid]["label_a"], label_b=pairs[pid]["label_b"])
        if kind in ("plainA", "plainB"):
            for lay in ("v1", "paper"):          # 대조군은 두 배치 모두의 기준으로 쓴다
                items.append(dict(base, id=f"{exp}_{pid}_{kind}_{lay}_s{s}", kind=kind, layout=lay, method="plain"))
        else:
            snaps = {int(g.name[-6:-4]): rel(g) for g in d.glob(f"{pid}__{kind}__s{s}__snap*.png")}
            items.append(dict(base, id=f"{exp}_{pid}_{kind}_s{s}", kind="lg", layout=kind.split("-")[0],
                              method="lg" + (("-" + kind.split("-")[1]) if "-" in kind else ""),
                              mirror=rel(str(f).replace("__paper", "__mirror")), snaps=snaps))
    return items


if __name__ == "__main__":
    which = sys.argv[1]
    items = existing() if which == "existing" else generated(which)
    out = ROOT / "benchmark" / f"items_{which}.json"
    out.write_text(json.dumps(items, indent=1, ensure_ascii=False))
    from collections import Counter
    print(out, len(items), Counter((i["source"], i["kind"], i["layout"]) for i in items))
