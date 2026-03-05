from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

@dataclass
class EnvPack:
    env_id: str
    ckpt_dir: Path
    ap_list: List[str]
    meta: Dict
    norm: Dict
    ref_origin: Dict
    signature: List[str]

def _read_json(p: Path, default=None):
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))

def load_env_pack(ckpt_dir: str) -> EnvPack:
    d = Path(ckpt_dir)
    meta = _read_json(d/"meta.json", {})
    ap = _read_json(d/"ap_list.json", {})
    norm = _read_json(d/"norm.json", {"type":"minmax","rssi_clip":[-100,-30],"map_to":[0,1]})
    ref = _read_json(d/"ref_origin.json", {})
    sig = _read_json(d/"signature.json", {})
    env_id = meta.get("env_id") or ap.get("env_id") or d.name
    ap_list = ap.get("aps", [])
    signature = sig.get("top_bssids", [])
    return EnvPack(env_id=env_id, ckpt_dir=d, ap_list=ap_list, meta=meta, norm=norm, ref_origin=ref, signature=signature)

def discover_envs(root_dir: str) -> Dict[str, EnvPack]:
    root = Path(root_dir)
    envs={}
    if not root.exists():
        return envs
    for sub in root.iterdir():
        if sub.is_dir() and (sub/"meta.json").exists() and (sub/"best.pt").exists():
            p = load_env_pack(str(sub))
            envs[p.env_id]=p
    return envs

def match_env(envs: Dict[str, EnvPack], observed_bssids: List[str], threshold: float=0.5) -> Optional[str]:
    obs = set([b.upper() for b in observed_bssids])
    best=None
    best_score=0.0
    for env_id, pack in envs.items():
        sig=set([b.upper() for b in pack.signature])
        if not sig:
            continue
        inter = len(obs & sig)
        score = inter / max(1, len(sig))
        if score > best_score:
            best_score=score
            best=env_id
    if best is not None and best_score >= threshold:
        return best
    return None
