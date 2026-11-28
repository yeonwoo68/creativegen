"""AN_v8 best pipeline so far (E5): residual sync cut2 beta0.5 from the start, mirror low-pass projection
(cut3, beta1) from 60 %, inside one run.  Choices made by experiments/decide.py are read from
configs/decisions.json (e.g. psync_blur from E10, per-view CFG from E14)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def decisions():
    p = ROOT / "configs/decisions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def rsc2p3(**over):
    d = decisions()
    base = dict(psync_start=0.0, psync_cut=2, psync_beta=0.5, psync2_start=0.6, psync2_cut=3, psync2_beta=1.0,
                psync_blur=int(d.get("psync_blur", {}).get("value", 0)))
    cv = d.get("cfg_views", {}).get("value")
    if cv:
        base["cfg_views"] = tuple(cv)
    base.update(over)
    return base
