"""사람 평가 결과 집계.

사용:
  python human_eval/aggregate.py --results human_eval/results --out human_eval/analysis \
      [--metrics results/metrics_human_set.csv] [--allow-synthetic]
입력
  results/*.json      : 평가 페이지에서 내보낸 파일 (reviewer_01.json, external_03.json ...)
  admin/key.json      : uid -> item 정보 (정답, 알고리즘, 출처). 평가자에게 배포하지 않는다.
  admin/answer_key.json: 대상·배경별 정답/부분정답 단어 (결과를 보기 전에 고정)
  analysis/grading_overrides.csv (선택): 자동 채점을 사람이 고친 값 (rater_id,uid,field,grade)
출력 (--out)
  responses_long.csv, ratings_wide.csv, grading_review.csv, hasr_*.csv, agreement.csv, validation.csv, summary.md
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load_manifest(app_dir):
    txt = (app_dir / "manifest.js").read_text(encoding="utf-8")
    return json.loads(txt[txt.index("{"): txt.rindex("}") + 1])


# ---------------------------------------------------------------- grading
def norm(s):
    return re.sub(r"\s+", " ", str(s or "").lower()).strip()


def grade(text, words):
    """full / partial / none.  words = {"full": [...], "partial": [...]}"""
    t = norm(text)
    if not t:
        return "none"
    if any(w.lower() in t for w in words.get("full", [])):
        return "full"
    if any(w.lower() in t for w in words.get("partial", [])):
        return "partial"
    return "none"


# ---------------------------------------------------------------- Krippendorff alpha
def kalpha(data, level="nominal"):
    """data: DataFrame index=unit, columns=raters, NaN = 없음."""
    units = [r.dropna().values for _, r in data.iterrows()]
    units = [u for u in units if len(u) >= 2]
    if len(units) < 2:
        return np.nan
    vals = np.unique(np.concatenate(units))
    if len(vals) < 2:
        return np.nan
    idx = {v: i for i, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for u in units:
        m = len(u)
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[idx[u[i]], idx[u[j]]] += 1 / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    if level == "nominal":
        dist = 1 - np.eye(len(vals))
    else:  # ordinal
        dist = np.zeros((len(vals), len(vals)))
        for a in range(len(vals)):
            for b in range(len(vals)):
                lo, hi = min(a, b), max(a, b)
                dist[a, b] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    Do = (o * dist).sum() / n
    De = (np.outer(n_c, n_c) * dist).sum() / (n * (n - 1))
    return 1 - Do / De if De > 0 else np.nan


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def spearman(x, y):
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan


def boot_ci(df, group_col, fn, n=1000, seed=0):
    """프롬프트 쌍(group) 단위로 다시 뽑는 bootstrap 95% 구간."""
    rng = np.random.default_rng(seed)
    gs = df[group_col].unique()
    vals = []
    for _ in range(n):
        pick = rng.choice(gs, len(gs), replace=True)
        sub = pd.concat([df[df[group_col] == g] for g in pick])
        try:
            v = fn(sub)
        except Exception:
            v = np.nan
        if v == v:
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 20 else (np.nan, np.nan)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--app", default=str(HERE / "app"))
    ap.add_argument("--admin", default=str(HERE / "admin"))
    ap.add_argument("--out", default=str(HERE / "analysis"))
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--allow-synthetic", action="store_true", help="tests/의 가짜 응답으로 파이프라인만 시험할 때")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    M = load_manifest(Path(args.app))
    key = json.loads((Path(args.admin) / "key.json").read_text(encoding="utf-8"))
    ans_key = json.loads((Path(args.admin) / "answer_key.json").read_text(encoding="utf-8"))
    uids = {u["uid"] for u in M["units"]}

    # ---- load + validate
    files = sorted(Path(args.results).glob("*.json"))
    raters, problems = {}, []
    for f in files:
        S = json.loads(f.read_text(encoding="utf-8"))
        rid = S.get("rater_id")
        if S.get("synthetic") and not args.allow_synthetic:
            problems.append(f"{f.name}: 가짜(synthetic) 응답 - 제외"); continue
        if S.get("manifest_version") != M["version"] or S.get("manifest_hash") != M["hash"]:
            problems.append(f"{f.name}: manifest 버전/해시 불일치 - 제외"); continue
        if f.stem != rid:
            problems.append(f"{f.name}: 파일 이름과 rater_id({rid})가 다름 (rater_id 사용)")
        if rid in raters:
            problems.append(f"{f.name}: 같은 rater_id 중복 - 더 늦게 갱신된 파일 사용")
            if S.get("updated_at", "") < raters[rid].get("updated_at", ""):
                continue
        bad = [u for b in ("A", "B") for u in S["answers"][b] if u not in uids]
        if bad:
            problems.append(f"{f.name}: manifest에 없는 uid {len(bad)}개 - 제외"); continue
        raters[rid] = S
    print(f"평가자 {len(raters)}명 ({sum(s['role'] == 'external' for s in raters.values())}명 외부)")
    for p in problems:
        print(" !", p)

    # ---- long + wide
    long_rows, wide = [], []
    for rid, S in raters.items():
        for blk in ("A", "B", "C"):
            for pos, id_ in enumerate(S["order"][blk]):
                a = S["answers"][blk].get(id_)
                if not a:
                    continue
                for q, v in a.items():
                    long_rows.append(dict(rater_id=rid, role=S["role"], block=blk, position=pos + 1, uid=a.get("uid", id_),
                                          question=q, value=json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v))
        for uid in set(S["answers"]["A"]) | set(S["answers"]["B"]):
            A, B = S["answers"]["A"].get(uid, {}), S["answers"]["B"].get(uid, {})
            if not (A.get("answered_at") and B.get("answered_at")):
                continue           # 두 블록을 다 마친 그림만 유효
            k = key[uid]
            row = dict(rater_id=rid, role=S["role"], uid=uid, **{f"k_{x}": k[x] for x in ("item_id", "kind", "pair", "target", "scene", "split", "source", "layout", "method")},
                       a1=A.get("a1"), a2=A.get("a2"), a3=A.get("a3"), a4=A.get("a4"), a4t=A.get("a4t"), a5=A.get("a5"),
                       a5k="|".join(A.get("a5k") or []), a5_clicks=json.dumps(A.get("a5_clicks") or []),
                       b1=B.get("b1"), b1_unknown=bool(B.get("b1_unknown")), b2=B.get("b2"), b3=B.get("b3"), b4=B.get("b4"),
                       b5="|".join(B.get("b5") or []),
                       pos_A=S["order"]["A"].index(uid) + 1, pos_B=S["order"]["B"].index(uid) + 1,
                       s_seen=S["survey"].get("s1"), s_purpose=S["survey"].get("s2"), s_targets=S["survey"].get("s3"))
            wide.append(row)
    pd.DataFrame(long_rows).to_csv(out / "responses_long.csv", index=False)
    W = pd.DataFrame(wide)
    if W.empty:
        print("유효한 응답이 없습니다."); (out / "summary.md").write_text("유효한 응답 없음\n", encoding="utf-8"); return

    # ---- grading
    tw = ans_key["targets"]; sw = ans_key["scenes"]
    W["g_scene"] = [grade(r.a1, sw.get(r.k_scene, {})) for r in W.itertuples()]
    W["g_leakA"] = [max(grade(r.a1, tw[r.k_target]), grade(r.a4t, tw[r.k_target]), key=["none", "partial", "full"].index) for r in W.itertuples()]
    W["g_reveal"] = ["none" if r.b1_unknown else grade(r.b1, tw[r.k_target]) for r in W.itertuples()]
    ov = out / "grading_overrides.csv"
    if ov.exists():
        O = pd.read_csv(ov)
        for o in O.itertuples():
            W.loc[(W.rater_id == o.rater_id) & (W.uid == o.uid), o.field] = o.grade
    W[["rater_id", "uid", "k_target", "k_scene", "a1", "a4t", "b1", "g_scene", "g_leakA", "g_reveal"]].to_csv(out / "grading_review.csv", index=False)

    # ---- HASR conditions
    base = W[W.k_kind == "plainA"].groupby("rater_id").a2.median()
    W["nat_base"] = W.rater_id.map(base)
    W["c1_scene"] = W.g_scene == "full"
    W["c2_natural"] = np.where(W.nat_base.notna(), W.a2 >= W.nat_base - 1, W.a2 >= 4)
    W["c3_hidden"] = W.g_leakA == "none"
    W["c4_reveal"] = W.g_reveal == "full"
    W["success"] = W.c1_scene & W.c2_natural & W.c3_hidden & W.c4_reveal
    W["defect_clear"] = W.a5 == "clear"
    W.to_csv(out / "ratings_wide.csv", index=False)

    lg = W[W.k_kind == "lg"]
    ext, inte = lg[lg.role == "external"], lg[lg.role == "internal"]
    conds = ["c1_scene", "c2_natural", "c3_hidden", "c4_reveal", "success"]
    lines = ["# 사람 평가 집계", "", f"- 평가자 {len(raters)}명 (외부 {W[W.role == 'external'].rater_id.nunique()}명, 내부 {W[W.role == 'internal'].rater_id.nunique()}명)",
             f"- 유효 평가 {len(W)}건 (아나모르포시스 {len(lg)}건)", "- HASR은 외부 참가자 응답으로만 계산한다. 내부 팀원은 정답을 알고 있어 은닉·인식 조건이 성립하지 않는다 (참고값).", ""]
    for p in problems:
        lines.append(f"- 주의: {p}")
    per_rater = lg.groupby(["role", "rater_id"])[conds].mean()
    per_rater.to_csv(out / "hasr_by_rater.csv")
    per_img = lg.groupby(["k_item_id", "k_split", "k_source", "k_pair", "role"])[conds].agg(["mean", "count"])
    per_img.to_csv(out / "hasr_by_image.csv")
    if len(ext):
        ci = boot_ci(ext, "k_pair", lambda s: s.success.mean())
        lines += ["## 외부 참가자 HASR", "", "| 조건 | 통과율 |", "|---|---|"] + [f"| {c} | {ext[c].mean():.3f} |" for c in conds] + \
                 ["", f"HASR = {ext.success.mean():.3f} (프롬프트 쌍 bootstrap 95% 구간 {ci[0]:.3f}–{ci[1]:.3f}, n={len(ext)})", ""]
        seed = ext.groupby("k_item_id").success.agg(["mean", "count"])
        seed["seed_success"] = seed["mean"] > 0.5
        seed.to_csv(out / "seed_level_success.csv")
        lines.append(f"seed 단위 성공 (그 그림을 본 외부 참가자의 과반이 성공): {seed.seed_success.mean():.3f} (그림 {len(seed)}장)")
    if len(inte):
        lines += ["", "## 내부 팀원 (참고값)", "", f"자연스러움 조건 {inte.c2_natural.mean():.3f}, 뚜렷한 결함 비율 {inte.defect_clear.mean():.3f}, 반사 품질 평균 {inte.b3.mean():.2f}"]

    # ---- agreement
    ag = []
    for col, level, sub in (("a2", "ordinal", W), ("defect_clear", "nominal", W), ("b2", "ordinal", W), ("b3", "ordinal", W),
                            ("c4_reveal", "nominal", W[W.role == "external"]), ("c3_hidden", "nominal", W[W.role == "external"])):
        piv = sub.pivot_table(index="uid", columns="rater_id", values=col, aggfunc="first")
        piv = piv.astype(float)
        ag.append(dict(question=col, level=level, alpha=kalpha(piv, level), units=int((piv.notna().sum(1) >= 2).sum()), raters=piv.shape[1]))
    AG = pd.DataFrame(ag); AG.to_csv(out / "agreement.csv", index=False)
    lines += ["", "## 평가자 간 일치도 (Krippendorff alpha)", "", AG.to_markdown(index=False, floatfmt=".3f")]

    # ---- metric validation
    if args.metrics:
        Mx = pd.concat([pd.read_csv(m) for m in args.metrics.split(",")])
        Mx = Mx[Mx.snap == "final"].drop_duplicates("id").set_index("id")
        img = W.groupby("k_item_id").agg(kind=("k_kind", "first"), pair=("k_pair", "first"), split=("k_split", "first"),
                                         nat=("a2", "mean"), defect=("defect_clear", "mean"), b2=("b2", "mean"), b3=("b3", "mean"))
        e = W[W.role == "external"].groupby("k_item_id").agg(reveal=("c4_reveal", "mean"), hidden=("c3_hidden", "mean"), hasr=("success", "mean"))
        img = img.join(e).join(Mx[["rv_rank", "rv_p", "rv_margin", "leak_excess", "leak_max", "q_rel", "out_rel", "gain_corr", "legacy_Crow_L14", "legacy_A_L14", "rv_rank_obj", "leak_obj_excess"]], how="left")
        img.to_csv(out / "per_image_human_vs_metric.csv")
        val = []
        tests = [("q_rel", "defect", "lower metric -> more defects", -1), ("q_rel", "nat", "", 1),
                 ("rv_rank", "reveal", "lower rank -> recognised", -1), ("rv_p", "reveal", "", 1), ("rv_margin", "reveal", "", 1),
                 ("leak_excess", "hidden", "higher leak -> less hidden", -1), ("gain_corr", "hasr", "", 1),
                 ("rv_rank_obj", "reveal", "v0.1 탐색", -1), ("leak_obj_excess", "hidden", "v0.1 탐색", -1),
                 ("legacy_Crow_L14", "hasr", "기존 C", 1), ("legacy_A_L14", "hasr", "기존 A", 1)]
        for m, hcol, note, sign in tests:
            sub = img[["pair", m, hcol]].dropna()
            if len(sub) < 4:
                continue
            rho = spearman(sub[m] * sign, sub[hcol])
            lo, hi = boot_ci(sub, "pair", lambda s: spearman(s[m] * sign, s[hcol]))
            binary = sub[hcol] > 0.5
            a = auc(sub[m][binary] * sign, sub[m][~binary] * sign)
            val.append(dict(metric=m, human=hcol, n_images=len(sub), spearman=rho, ci_lo=lo, ci_hi=hi, auc=a, note=note))
        V = pd.DataFrame(val); V.to_csv(out / "validation.csv", index=False)
        lines += ["", "## 자동 지표와 사람 판정 (이미지 단위; 지표 부호를 맞춰 양수 상관 = 지표가 사람 판정과 같은 방향. defect는 '뚜렷한 결함' 비율이라 q_rel은 부호를 뒤집음)", "", V.to_markdown(index=False, floatfmt=".3f")]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
