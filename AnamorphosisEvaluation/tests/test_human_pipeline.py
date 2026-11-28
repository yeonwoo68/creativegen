"""사람 평가 집계 파이프라인 시험. **가짜(synthetic) 응답**을 tests/synthetic_results/ 에만 만든다.
실제 결과 폴더(human_eval/results)에는 절대 쓰지 않는다. 모든 파일에 "synthetic": true 표시.
사용: python tests/test_human_pipeline.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HE = ROOT / "human_eval"
OUT = ROOT / "tests/synthetic_results"
ANA = ROOT / "tests/synthetic_analysis"


def manifest():
    t = (HE / "app/manifest.js").read_text(encoding="utf-8")
    return json.loads(t[t.index("{"): t.rindex("}") + 1])


def fake(rid, M, key, ak, rng):
    internal = rid.startswith("reviewer")
    units = M["units"]
    if not internal:
        g = {}
        for u in units:
            g.setdefault(u["group"], []).append(u)
        k = int(rid.split("_")[1])
        units = [sorted(v, key=lambda u: u["uid"])[(k - 1) % len(v)] for _, v in sorted(g.items())]
    ids = [u["uid"] for u in units]
    S = {"synthetic": True, "rater_id": rid, "role": "internal" if internal else "external", "manifest_version": M["version"],
         "manifest_hash": M["hash"], "order": {"A": list(rng.permutation(ids)), "B": list(rng.permutation(ids)), "C": []},
         "answers": {"A": {}, "B": {}, "C": {}}, "survey": {"s1": "none", "s2": "no", "s3": "no"}, "updated_at": "2026-11-27T00:00:00Z"}
    for uid in ids:
        k = key[uid]
        tgt = ak["targets"][k["target"]]["full"][0]; scn = ak["scenes"][k["scene"]]["full"][0]
        lg = k["kind"] == "lg"
        S["answers"]["A"][uid] = {"uid": uid, "a1": scn + (" " + tgt if lg and rng.random() < 0.2 else ""), "a2": int(rng.integers(2, 6)),
                                  "a3": int(rng.integers(2, 6)), "a4": "no", "a5": rng.choice(["none", "slight", "clear"]),
                                  "a5k": ["arc"], "answered_at": "x"}
        S["answers"]["B"][uid] = {"uid": uid, "b1": tgt if lg and rng.random() < 0.6 else "", "b1_unknown": False,
                                  "b2": int(rng.integers(1, 6)), "b3": int(rng.integers(1, 6)), "b4": int(rng.integers(1, 6)),
                                  "b5": ["blur"], "answered_at": "x"}
        if not S["answers"]["B"][uid]["b1"]:
            S["answers"]["B"][uid]["b1_unknown"] = True
    return S


def main():
    M = manifest()
    key = json.loads((HE / "admin/key.json").read_text(encoding="utf-8"))
    ak = json.loads((HE / "admin/answer_key.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for rid in ["reviewer_01", "reviewer_02", "reviewer_03"] + [f"external_{i:02d}" for i in range(1, 7)]:
        (OUT / f"{rid}.json").write_text(json.dumps(fake(rid, M, key, ak, rng), default=str), encoding="utf-8")
    # 1) 기본 실행은 synthetic 파일을 거부해야 한다
    r = subprocess.run([sys.executable, str(HE / "aggregate.py"), "--results", str(OUT), "--out", str(ANA)], capture_output=True, text=True)
    assert "유효한 응답이 없습니다" in r.stdout, r.stdout + r.stderr
    # 2) --allow-synthetic 이면 끝까지 돌아야 한다
    r = subprocess.run([sys.executable, str(HE / "aggregate.py"), "--results", str(OUT), "--out", str(ANA), "--allow-synthetic",
                        "--metrics", str(ROOT / "results/metrics_human_set.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in ("responses_long.csv", "ratings_wide.csv", "agreement.csv", "validation.csv", "summary.md", "grading_review.csv"):
        assert (ANA / f).exists(), f
    import pandas as pd
    W = pd.read_csv(ANA / "ratings_wide.csv")
    long = pd.read_csv(ANA / "responses_long.csv")
    assert set(W.uid) <= set(key), "알 수 없는 uid"
    assert set(long.uid.dropna()) <= set(key), "JSON/CSV uid 불일치"
    print("OK: synthetic pipeline test passed;", len(W), "ratings")


if __name__ == "__main__":
    main()
