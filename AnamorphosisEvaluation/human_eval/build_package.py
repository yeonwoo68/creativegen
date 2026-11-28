"""사람 평가 배포 패키지 만들기.

입력  benchmark/human_set.json : [{"item_id", "split", "blockC": bool}, ...]  (어떤 그림을 넣을지)
      benchmark/items_*.json    : item 정보
출력  human_eval/app/manifest.js       평가자용 (정답·알고리즘·출처 없음, 익명 파일 이름)
      human_eval/app/images/*.jpg      원본(종이)과 계산한 반사, 768px
      human_eval/admin/key.json        관리자용 uid -> item 정보 (배포 금지)
      human_eval/dist/<version>.zip    팀원에게 보낼 ZIP (app 폴더만)
"""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
from metrics.core import load, reflect  # noqa: E402

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1-20261127"
SALT = "anaeval-" + VERSION
SCENE = {"an1_canyon_bull": "canyon", "an1_hills_turtle": "hills", "an1_pass_lion": "mountain_pass",
         "an1_street_cheetah": "street", "an1_tulips_fox": "tulips", "an1_dunes_jellyfish": "desert",
         "an7_p00": "ski", "an7_p01": "plateau", "an7_p02": "street", "an7_p03": "aquarium", "an7_p04": "aquarium",
         "an7_p05": "levee", "an7_p06": "rainforest", "an7_p07": "rocky", "an7_p08": "frozen_pond", "an7_p09": "meadow"}
for p in json.loads((ROOT / "configs/pairs.json").read_text())["pairs"]:
    SCENE[p["id"]] = p["scene"]
TARGET_KO = {"woman_face": "여자 얼굴", "owl": "부엉이", "fox": "여우", "jellyfish": "해파리", "bull": "황소", "turtle": "거북",
             "lion": "사자", "cheetah": "치타", "iguana": "이구아나", "seal": "물개", "polar_bear": "북극곰",
             "helmet": "기사 투구", "otter": "수달", "panther": "흑표범", "bat": "박쥐"}


def anon(s, n=10):
    return hashlib.sha256((SALT + s).encode()).hexdigest()[:n]


def main():
    items = {}
    for f in (ROOT / "benchmark").glob("items_*.json"):
        for it in json.loads(f.read_text()):
            items.setdefault(it["id"], it)
    sel = json.loads((ROOT / "benchmark/human_set.json").read_text())
    app = HERE / "app"; img_dir = app / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    units, key, blockC = [], {}, []
    for s in sel:
        it = items[s["item_id"]]
        uid = "u" + anon(it["id"], 6)
        A = load(REPO / it["paper"])
        R = reflect(A, it["layout"])
        fa, fb = anon("a" + it["id"]) + ".jpg", anon("b" + it["id"]) + ".jpg"
        for arr, fn in ((A, fa), (R, fb)):
            Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).resize((768, 768), Image.LANCZOS).save(img_dir / fn, quality=90)
        group = "g" + anon(it["pair"] + ("_ctrl" if it["kind"] != "lg" else ""), 5)
        units.append({"uid": uid, "group": group, "a": fa, "b": fb})
        key[uid] = {"item_id": it["id"], "kind": it["kind"], "pair": it["pair"], "target": it["target"],
                    "scene": SCENE[it["pair"].replace("_snap", "")], "split": s["split"], "source": it["source"], "layout": it["layout"],
                    "method": it.get("method"), "seed": it.get("seed"), "paper": it["paper"], "img_a": fa, "img_b": fb,
                    "blockC": bool(s.get("blockC"))}
        if s.get("blockC"):
            blockC.append({"cid": "c" + anon("c" + it["id"], 6), "uid": uid, "a": fa, "b": fb, "target_ko": TARGET_KO[it["target"]]})
    blockC = sorted(blockC, key=lambda c: c["cid"])
    # 3부 정보(숨은 대상 이름)는 별도 파일에 인코딩해 두고 3부에 들어갈 때만 불러온다 (1·2부 중 정답 노출 방지)
    import base64
    cdata = base64.b64encode(json.dumps({c["cid"]: c["target_ko"] for c in blockC}, ensure_ascii=False).encode("utf-8")).decode()
    (app / "manifest_c.js").write_text(f'window.MANIFEST_C = "{cdata}";\n', encoding="utf-8")
    body = {"units": sorted(units, key=lambda u: u["uid"]), "blockC": [{k: v for k, v in c.items() if k != "target_ko"} for c in blockC],
            "blockC_hash": hashlib.sha256(cdata.encode()).hexdigest()[:12]}
    h = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    M = {"version": VERSION, "hash": h, **body}
    (app / "manifest.js").write_text("window.MANIFEST = " + json.dumps(M, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    (HERE / "admin").mkdir(exist_ok=True)
    (HERE / "admin/key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "admin/manifest_admin.json").write_text(json.dumps({"version": VERSION, "hash": h, "n_units": len(units),
                                                                "n_blockC": len(blockC)}, indent=1), encoding="utf-8")
    readme = (HERE / "평가방법.txt").read_text(encoding="utf-8")
    (app / "평가방법.txt").write_text(readme, encoding="utf-8")
    dist = HERE / "dist"; dist.mkdir(exist_ok=True)
    zp = dist / f"anaeval_human_{VERSION}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(app.rglob("*")):
            if f.is_file():
                z.write(f, Path(f"anaeval_human_{VERSION}") / f.relative_to(app))
    # 평가자용 파일에 정답이 섞여 들어가지 않았는지 확인
    txt = (app / "manifest.js").read_text(encoding="utf-8")
    leaked = [w for w in ("item_id", "AN_v", "E2_", "E3_", "plain", "layout", "seed", "target") if w in txt]
    assert not leaked, f"manifest에 관리자 정보가 섞임: {leaked}"
    print(f"{VERSION}: units {len(units)}, blockC {len(blockC)}, hash {h}, zip {zp} ({zp.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
