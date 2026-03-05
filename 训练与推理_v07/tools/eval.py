from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from app.inference.env_manager import load_env_pack
from app.inference.features import parse_rssi_window, build_feature_vector
from app.inference.model import load_model
from app.inference.geodesy import LLA, ENU, enu_to_lla

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoints/ENV")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pack = load_env_pack(args.ckpt)
    meta = pack.meta
    m = meta["model"]
    model = load_model(str(Path(args.ckpt)/"best.pt"), input_dim=m["input_dim"], hidden=m["hidden"], device="cpu")

    df = pd.read_csv(args.csv)
    outp = Path(args.out) if args.out else Path(args.ckpt)/"eval_out.csv"

    feats = meta["features"]
    missing = int(feats["missing_rssi"])
    clip = feats["clip"]

    ref = pack.ref_origin
    ref_lla = LLA(lat=float(ref["lat0"]), lon=float(ref["lon0"]), alt=float(ref.get("alt0",0.0)))

    preds=[]
    with torch.no_grad():
        for _, r in df.iterrows():
            window_map={}
            for apn in pack.ap_list:
                window_map[apn]=parse_rssi_window(r[apn])
            x = build_feature_vector(pack.ap_list, window_map, missing_rssi=missing, clip=(clip[0],clip[1]), norm="minmax_0_1")
            y = model(torch.from_numpy(x).float().unsqueeze(0)).cpu().numpy().reshape(-1)
            lla = enu_to_lla(ENU(e=float(y[0]), n=float(y[1]), u=float(y[2])), ref_lla)
            preds.append([lla.lat, lla.lon, lla.alt])

    preds = np.array(preds)
    df_out = df.copy()
    df_out["pred_lat"]=preds[:,0]
    df_out["pred_lon"]=preds[:,1]
    df_out["pred_alt"]=preds[:,2]
    df_out.to_csv(outp, index=False)

    # quick error (rough meters using lat/lon scaling near ref)
    lat_err = (df_out["pred_lat"]-df_out["lat"])*111000.0
    lon_err = (df_out["pred_lon"]-df_out["lon"])*111000.0*np.cos(np.deg2rad(ref_lla.lat))
    err2d = np.sqrt(lat_err**2 + lon_err**2)

    plt.figure()
    plt.hist(err2d, bins=50)
    plt.xlabel("2D error (m)")
    plt.ylabel("count")
    plt.title(f"{pack.env_id} error2d mean={err2d.mean():.2f}m")
    figp = Path(args.ckpt)/"plots"/"err2d_hist.png"
    figp.parent.mkdir(exist_ok=True)
    plt.savefig(figp, dpi=160)
    print("saved:", outp, figp)

if __name__=="__main__":
    main()
