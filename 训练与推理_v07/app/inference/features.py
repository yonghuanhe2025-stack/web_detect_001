from __future__ import annotations
import math
import numpy as np
from typing import Dict, List, Tuple

def parse_rssi_window(s) -> List[int]:
    """Parse a RSSI window cell.

    Supports:
      - '-90;-91;...;-100' (semicolon-separated)
      - single numeric (int/float)
      - NaN/None/empty -> []
    """
    if s is None:
        return []
    # handle numpy / python float NaN
    try:
        if isinstance(s, float) and math.isnan(s):
            return []
    except Exception:
        pass

    # numeric
    if isinstance(s, (int, np.integer)):
        return [int(s)]
    if isinstance(s, (float, np.floating)):
        # already filtered NaN above
        return [int(float(s))]

    ss = str(s).strip()
    if ss == "" or ss.lower() in ("nan", "none", "null"):
        return []

    parts = ss.split(";")
    out: List[int] = []
    for p in parts:
        p = str(p).strip()
        if p == "" or p.lower() in ("nan", "none", "null"):
            continue
        try:
            out.append(int(float(p)))
        except Exception:
            continue
    return out

def per_ap_features(values: List[int], missing_rssi: int=-100) -> Tuple[np.ndarray, int]:
    # returns (6 stats + mask), mask 0/1
    if not values:
        return np.array([missing_rssi]*6 + [0], dtype=np.float32), 0
    arr = np.array(values, dtype=np.float32)
    valid = arr[arr != missing_rssi]
    if valid.size == 0:
        return np.array([missing_rssi]*6 + [0], dtype=np.float32), 0
    mean = float(valid.mean())
    median = float(np.median(valid))
    std = float(valid.std(ddof=0))
    vmin = float(valid.min())
    vmax = float(valid.max())
    last = float(valid[-1])
    return np.array([mean, median, std, vmin, vmax, last, 1.0], dtype=np.float32), 1

def build_feature_vector(
    ap_list: List[str],
    window_map: Dict[str, List[int]],
    missing_rssi: int=-100,
    clip: Tuple[int,int]=(-100,-30),
    norm: str="minmax_0_1"
) -> np.ndarray:
    feats=[]
    for ap in ap_list:
        f,_ = per_ap_features(window_map.get(ap, []), missing_rssi=missing_rssi)
        # clip only the 6 rssi stats, keep mask
        f0 = np.clip(f[:6], clip[0], clip[1])
        if norm == "minmax_0_1":
            f0 = (f0 - clip[0]) / float(clip[1]-clip[0])
        feats.append(np.concatenate([f0, f[6:7]], axis=0))
    return np.concatenate(feats, axis=0).astype(np.float32)
