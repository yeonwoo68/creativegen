"""사람 평가 그림 목록 (benchmark/human_set.json) 과 그 지표 (results/metrics_human_set.csv).

split (프롬프트 쌍 단위로 나눔. 같은 쌍의 다른 seed가 양쪽에 섞이지 않는다)
  calibration : 기존 AN_v1(해파리 쌍 제외 - E2와 같은 프롬프트) + AN_v7  -> 사람 기준으로 임계값 재보정에 쓴다
  validation  : 새 E2 + E3                                               -> 고정한 임계값의 최종 검증
선택 규칙 (결과의 좋고 나쁨이 아니라 조건으로 고른다; 실패 유형이 고루 들어가게)
  AN_v1 LookingGlass seed 0,1 (5쌍) / x0_latent seed 0 (3쌍) / eps_latent seed 0 (2쌍) / 일반 A seed 0 (5쌍)
  AN_v7 논문 배치 10쌍 / 일반 A 2쌍
  E2 두 배치 x 4쌍 x seed 0,1 / 일반 A seed 0 (4쌍) / E2b(CFG 10, prio 0) seed 0 (4쌍)
  E3 쌍마다 기존 CLIP 최고점, 새 기준 최고점, 첫 seed(무작위 대표)
Block C(정답 공개 후, 선택): 새 기준 점수 상위 8장
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from e2_analysis import gates  # noqa: E402

sel = []
add = lambda i, split: sel.append({"item_id": i, "split": split}) if i not in {s["item_id"] for s in sel} else None
for p in ("canyon_bull", "hills_turtle", "pass_lion", "street_cheetah", "tulips_fox"):
    for s in (0, 1):
        add(f"an1_{p}_lg_s{s}", "calibration")
    add(f"an1_{p}_plainA_s0", "calibration")
for p in ("canyon_bull", "tulips_fox", "pass_lion"):
    add(f"an1_{p}_x0_latent_s0", "calibration")
for p in ("hills_turtle", "street_cheetah"):
    add(f"an1_{p}_eps_latent_s0", "calibration")
for k in range(10):
    add(f"an7_p{k:02d}_lg_s0", "calibration")
for p in ("p05", "p07"):
    add(f"an7_{p}_plainA_s0", "calibration")
for p in ("wheat_woman", "mosaic_owl", "leaves_fox", "dunes_jellyfish"):
    for lay in ("v1", "paper"):
        for s in (0, 1):
            add(f"E2_{p}_{lay}_s{s}", "validation")
    add(f"E2_{p}_plainA_paper_s0", "validation")
    add(f"E2b_{p}_paper-strong_s0", "validation")
e3p = ROOT / "results/e3_summary.json"
e3 = json.loads(e3p.read_text()) if e3p.exists() else {"picks_full_pool": {}}
for p, pk in e3["picks_full_pool"].items():
    add(pk["clip_best"], "validation"); add(pk["gate_best"], "validation")
    first = [x["id"] for x in json.loads((ROOT / "benchmark/items_E3.json").read_text()) if x["pair"] == p and x["seed"] == 100]
    add(first[0], "validation")

# 60% 시점 예측 이미지 (E3, 고정 seed 101·102; 결과를 보고 고르지 않음) - '마무리 전 상태'가 사람 눈에도 나은지 확인
snap_items = []
for x in json.loads((ROOT / "benchmark/items_E3.json").read_text()) if (ROOT / "benchmark/items_E3.json").exists() else []:
    if x["seed"] in (101, 102) and x.get("snaps", {}).get("60"):
        it = dict(x, id=x["id"] + "@snap60", paper=x["snaps"]["60"], pair=x["pair"] + "_snap", method="lg-snap60")
        it.pop("snaps", None); snap_items.append(it); add(it["id"], "validation")
(ROOT / "benchmark/items_snaps.json").write_text(json.dumps(snap_items, indent=1))
M = pd.concat([pd.read_csv(ROOT / f"results/metrics_{n}.csv") for n in ("existing", "E2", "E2b", "E3") if (ROOT / f"results/metrics_{n}.csv").exists()])
M = gates(M.drop_duplicates("id"))
ids = [s["item_id"] for s in sel]
missing = [i for i in ids if i not in set(M.id)]
assert not missing, missing
H = M.set_index("id").loc[ids].reset_index()
H.to_csv(ROOT / "results/metrics_human_set.csv", index=False)
top = H[H.kind == "lg"].sort_values(["gate_score"], ascending=False).id.head(8)
for s in sel:
    s["blockC"] = s["item_id"] in set(top)
(ROOT / "benchmark/human_set.json").write_text(json.dumps(sel, indent=1))
print(len(sel), pd.Series([s["split"] for s in sel]).value_counts().to_dict(), "blockC", sum(s["blockC"] for s in sel))
