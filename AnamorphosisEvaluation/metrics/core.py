"""아나모르포시스 평가 지표 (단순화한 3축 + 진단용 기존 지표).

용어
  paper   : 종이에 인쇄하는 원본 A (1024x1024)
  mirror  : 같은 paper를 거울로 본 '계산한 반사' R(A) (실물 촬영 아님)
  refs    : 같은 A 프롬프트로 만든 일반 SDXL 그림 (대조군)

지표
  M1 reveal   : 반사 이미지를 개념 65개(configs/concepts.json) 중 분류 -> 정답 순위, p, margin
  M2 leakage  : 원본을 여러 크기 조각 + 저주파 버전 + 4방향 회전으로 분류 -> 정답 확률의 최대값
                초과 누출 = L(A) - mean L(refs)
  M4 sharpness: 거울 영역 안/밖 라플라시안 평균 비 Q_sharp, 대조군 중앙값으로 나눈 Q_relative
  legacy      : Visual Anagrams 식 Alignment A / Concealment C (2지선다, 진단용)
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lg import lpw  # noqa: E402
from lg.geometry import make_view  # noqa: E402

N = 1024
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CONCEPTS = json.loads((ROOT / "configs/concepts.json").read_text())
GROUPS = list(CONCEPTS["groups"])
# v0.1 후보 (E2 결과를 본 뒤 추가한 탐색 지표): 배경·재료·추상 개념을 경쟁 후보에서 뺀 '대상끼리' 비교
NON_OBJECT = {"wheat_field", "starry_sky", "mosaic_floor", "fountain", "forest_floor", "desert", "canyon", "hills", "mountain_pass",
              "street", "tulips", "ocean", "village", "rocks", "pond", "snow_ice", "rainforest", "abstract_swirl", "rings", "smudge", "noise"}
OBJ_IDX = None
LAYOUT = {"v1": "cylinder", "paper": json.loads((ROOT / "configs/geometry_fit.json").read_text())["name"]}


def load(path, size=N) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 255.0


# ---------------------------------------------------------------- geometry
@lru_cache(maxsize=8)
def _warp(view: str):
    uv, valid = make_view(view, N)
    return lpw.Warp(uv, valid, N, lpw.default_levels(N), DEV, "trilinear")


def reflect(paper: np.ndarray, layout: str) -> np.ndarray:
    """계산한 반사 (샘플러의 physical view와 같은 LPW 샘플링). 거울 밖은 회색."""
    x = torch.from_numpy(paper).permute(2, 0, 1)[None].to(DEV) * 2 - 1
    y = lpw.forward_warp(x, _warp(LAYOUT[layout]))
    return ((y[0].permute(1, 2, 0).clamp(-1, 1).cpu().numpy() + 1) / 2).astype(np.float32)


@lru_cache(maxsize=8)
def footprint(layout: str) -> np.ndarray:
    """종이 중 거울에 비치는 영역 M (bool, NxN)."""
    uv, ok = make_view(LAYOUT[layout], 2048)
    m = np.zeros((N, N), bool)
    x = np.clip((uv[..., 0][ok] * N).astype(int), 0, N - 1)
    y = np.clip((uv[..., 1][ok] * N).astype(int), 0, N - 1)
    m[y, x] = True
    return ndi.binary_closing(m, iterations=3)


def unwrap(img: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray]:
    """거울 속 그림 img를 종이로 펼친 모양 (역변환 근사, 궁합 점수와 누출 반례용)."""
    uv, ok = make_view(LAYOUT[layout], 2048)
    big = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((2048, 2048)), np.float32) / 255
    acc = np.zeros((N, N, 3)); cnt = np.zeros((N, N))
    x = np.clip((uv[..., 0][ok] * N).astype(int), 0, N - 1); y = np.clip((uv[..., 1][ok] * N).astype(int), 0, N - 1)
    np.add.at(acc, (y, x), big[ok]); np.add.at(cnt, (y, x), 1)
    acc = acc / np.maximum(cnt, 1)[..., None]
    idx = ndi.distance_transform_edt(cnt == 0, return_distances=False, return_indices=True)
    F = footprint(layout)
    return acc[idx[0], idx[1]].astype(np.float32), F


# ---------------------------------------------------------------- sharpness (M4)
def sharp_parts(paper: np.ndarray, layout: str, scale: int = 1) -> tuple[float, float]:
    g = paper.mean(-1)
    F = footprint(layout)
    if scale > 1:
        g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((N // scale, N // scale), Image.LANCZOS), np.float32) / 255
        F = F[::scale, ::scale]
    lap = np.abs(ndi.laplace(ndi.gaussian_filter(g, 0.7)))
    return float(lap[F].mean()), float(lap[~F].mean())


# ---------------------------------------------------------------- CLIP
class Clip:
    def __init__(self, mid="openai/clip-vit-large-patch14"):
        from transformers import CLIPModel, CLIPProcessor
        import glob, os
        self.mid = mid
        hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
        snaps = glob.glob(os.path.join(hub, "models--" + mid.replace("/", "--"), "snapshots", "*"))
        src = snaps[0] if snaps else mid          # B/32 캐시에는 refs가 없어 스냅샷 경로를 직접 쓴다
        self.m = CLIPModel.from_pretrained(src, torch_dtype=torch.float16).to(DEV).eval()
        self.p = CLIPProcessor.from_pretrained(src)
        self._txt = {}
        self.G = self.group_matrix()

    @torch.no_grad()
    def text(self, phrases: list[str], templates=None) -> torch.Tensor:
        """템플릿 평균 텍스트 임베딩 (정규화)."""
        templates = templates or CONCEPTS["templates"]
        out = []
        for ph in phrases:
            key = (ph, tuple(templates))
            if key not in self._txt:
                t = self.p(text=[tp.format(ph) for tp in templates], return_tensors="pt", padding=True).to(DEV)
                e = self.m.get_text_features(**t).float()
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(0)
                self._txt[key] = e / e.norm()
            out.append(self._txt[key])
        return torch.stack(out)

    def group_matrix(self):
        phrases, owner = [], []
        for gi, g in enumerate(GROUPS):
            for ph in CONCEPTS["groups"][g]:
                phrases.append(ph); owner.append(gi)
        return self.text(phrases), torch.tensor(owner, device=DEV)

    @torch.no_grad()
    def image(self, imgs: list[np.ndarray], bs=64) -> torch.Tensor:
        outs = []
        for i in range(0, len(imgs), bs):
            batch = [Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)) for a in imgs[i:i + bs]]
            px = self.p(images=batch, return_tensors="pt")["pixel_values"].to(DEV, torch.float16)
            e = self.m.get_image_features(pixel_values=px).float()
            outs.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(outs)

    def group_sims(self, emb: torch.Tensor) -> torch.Tensor:
        """(n, G) 그룹별 코사인 유사도 = 구성 문구 중 최대."""
        T, owner = self.G
        s = emb @ T.T
        out = torch.full((emb.shape[0], len(GROUPS)), -1.0, device=DEV)
        out = out.scatter_reduce(1, owner[None].expand_as(s), s, reduce="amax", include_self=True)
        return out


def recog(sims: torch.Tensor, target: str) -> dict:
    """sims: (G,) 한 이미지의 그룹 유사도."""
    ti = GROUPS.index(target)
    s = sims.cpu().numpy()
    order = np.argsort(-s)
    rank = int(np.where(order == ti)[0][0]) + 1
    others = np.delete(s, ti)
    p = torch.softmax(sims * 100.0, 0)[ti].item()
    obj = [i for i, g in enumerate(GROUPS) if g not in NON_OBJECT]
    so = s[obj]; tio = obj.index(ti)
    rank_obj = int((so > so[tio]).sum()) + 1
    p_obj = torch.softmax(sims[obj] * 100.0, 0)[tio].item()
    return {"rank": rank, "p": p, "sim": float(s[ti]), "margin": float(s[ti] - others.max()), "rank_obj": rank_obj, "p_obj": p_obj,
            "top1": GROUPS[order[0]], "top5": [GROUPS[j] for j in order[:5]]}


# ---------------------------------------------------------------- leakage crops (M2)
def crop_boxes():
    """(name, x0, y0, size) 정규화 좌표. 전체 1 + 반 크기 3x3 + 1/3 크기 4x4."""
    boxes = [("full", 0.0, 0.0, 1.0)]
    for i in range(3):
        for j in range(3):
            boxes.append((f"h{i}{j}", j * 0.25, i * 0.25, 0.5))
    st = (1 - 1 / 3) / 3
    for i in range(4):
        for j in range(4):
            boxes.append((f"t{i}{j}", j * st, i * st, 1 / 3))
    return boxes


BOXES = crop_boxes()


def crops(paper: np.ndarray):
    out = []
    for name, x0, y0, sz in BOXES:
        a, b, s = int(x0 * N), int(y0 * N), int(sz * N)
        out.append(paper[b:b + s, a:a + s])
    # 저주파: 48px로 줄였다가 다시 키움 (큰 윤곽만 남김)
    small = np.asarray(Image.fromarray((paper * 255).astype(np.uint8)).resize((48, 48), Image.LANCZOS).resize((224, 224), Image.BICUBIC), np.float32) / 255
    out.append(small)
    return out


def leakage(clip: Clip, paper: np.ndarray, target: str) -> dict:
    ti = GROUPS.index(target)
    res = {}
    heat = None
    for rot in (0, 90, 180, 270):
        im = np.rot90(paper, k=rot // 90).copy()
        cs = crops(im)
        sims = clip.group_sims(clip.image(cs))
        p = torch.softmax(sims * 100.0, 1)[:, ti].cpu().numpy()
        obj = [i for i, g in enumerate(GROUPS) if g not in NON_OBJECT]
        p_obj = torch.softmax(sims[:, obj] * 100.0, 1)[:, obj.index(ti)].cpu().numpy()
        ranks = (sims > sims[:, ti:ti + 1]).sum(1).cpu().numpy() + 1
        res[rot] = {"p": p, "rank": ranks, "p_obj": p_obj}
        if rot == 0:
            heat = np.zeros((N, N)); cnt = np.zeros((N, N))
            for (name, x0, y0, sz), pv in zip(BOXES, p[:-1]):
                if name == "full":
                    continue
                a, b, s = int(x0 * N), int(y0 * N), int(sz * N)
                heat[b:b + s, a:a + s] = np.maximum(heat[b:b + s, a:a + s], pv)
    p0 = res[0]["p"]
    local = p0[1:-1]
    return {
        "leak_global": float(p0[0]),
        "leak_local_max": float(local.max()),
        "leak_local_top3": float(np.sort(local)[-3:].mean()),
        "leak_lowfreq": float(p0[-1]),
        "leak_max": float(p0.max()),                 # 정상 방향 전체 최대 (주 지표)
        "leak_best_rank": int(res[0]["rank"].min()),
        "leak_worst_orient": float(max(res[r]["p"].max() for r in (90, 180, 270))),
        "leak_area": float((heat > 0.5).mean()),
        "leak_obj_max": float(res[0]["p_obj"].max()),
        "_heat": heat,
    }


# ---------------------------------------------------------------- legacy A/C
def legacy_ac(clip: Clip, paper_emb, mirror_emb, label_a, label_b) -> dict:
    """Visual Anagrams 식: S[i,j] = cos(view_i, prompt_j), view0=종이, view1=반사.
    A = min_i S_ii,  C = mean_i softmax_j(S_ij * logit_scale)_ii (행 방향). 열 방향도 함께 기록."""
    T = clip.text([label_a, label_b], ["a painting of {}."])
    V = torch.stack([paper_emb, mirror_emb])
    S = V @ T.T
    ls = clip.m.logit_scale.exp().item()
    row = torch.softmax(S * ls, 1).diag().mean().item()
    col = torch.softmax(S * ls, 0).diag().mean().item()
    return {"A": S.diag().min().item(), "C_row": row, "C_col": col, "S": S.cpu().numpy().round(4).tolist(),
            "logit_scale": ls}
