from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from app.inference.features import parse_rssi_window, build_feature_vector
from app.inference.geodesy import LLA, ENU, lla_to_enu, enu_to_lla
from app.inference.model import TCNSeq


def save_json(p: Path, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def col_to_bssid(col: str) -> str:
    # rssi_10_20_BA_57_49_C4 -> 10:20:BA:57:49:C4
    parts = str(col).split("_")
    if len(parts) >= 7 and parts[0] == "rssi":
        return ":".join(parts[1:7]).upper()
    if len(parts) >= 7 and parts[0].startswith("rssi"):
        # sometimes rssi_XX_XX...
        return ":".join(parts[1:7]).upper()
    return str(col)


def split_train_val(n: int, val_ratio: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(n * val_ratio)
    return idx[n_val:], idx[:n_val]


class SeqDataset(Dataset):
    """Sliding-window sequence dataset.

    Each sample is a sequence of length T over consecutive rows.
    """

    def __init__(self, df: pd.DataFrame, ap_list: List[str], ref_lla: LLA, meta: dict, seq_len: int):
        self.df = df.reset_index(drop=True)
        self.ap_list = list(ap_list)
        self.ref = ref_lla
        self.meta = meta
        self.seq_len = int(seq_len)

        feats = meta["features"]
        self.missing = int(feats["missing_rssi"])
        self.clip = tuple(feats["clip"])  # [-100,-30]

        n = len(self.df)
        self.starts = list(range(0, max(0, n - self.seq_len + 1)))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        s = self.starts[idx]
        chunk = self.df.iloc[s : s + self.seq_len]
        xs = []
        ys = []
        for _, r in chunk.iterrows():
            window_map = {ap: parse_rssi_window(r.get(ap)) for ap in self.ap_list}
            x = build_feature_vector(
                self.ap_list,
                window_map,
                missing_rssi=self.missing,
                clip=(self.clip[0], self.clip[1]),
                norm="minmax_0_1",
            )
            lla = LLA(lat=float(r["lat"]), lon=float(r["lon"]), alt=float(r["alt"]))
            enu = lla_to_enu(lla, self.ref)
            y = np.array([enu.e, enu.n, enu.u], dtype=np.float32)
            xs.append(x)
            ys.append(y)
        x = np.stack(xs, axis=0).astype(np.float32)  # (T,F)
        y = np.stack(ys, axis=0).astype(np.float32)  # (T,3)
        return torch.from_numpy(x), torch.from_numpy(y)


def smoothness_losses(pred: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (vel_loss, acc_loss) for pred (B,T,3)."""
    if pred.size(1) < 2:
        z = pred.sum() * 0.0
        return z, z
    vel = pred[:, 1:, :] - pred[:, :-1, :]
    vel_loss = torch.mean(torch.norm(vel, dim=-1))
    if pred.size(1) < 3:
        return vel_loss, vel_loss * 0.0
    acc = vel[:, 1:, :] - vel[:, :-1, :]
    acc_loss = torch.mean(torch.norm(acc, dim=-1))
    return vel_loss, acc_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seq_len", type=int, default=15)
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--w_vel", type=float, default=0.03)
    ap.add_argument("--w_acc", type=float, default=0.01)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)

    df = pd.read_csv(args.csv)
    # drop rows without GT
    df = df.dropna(subset=["lat", "lon", "alt"]).reset_index(drop=True)

    # detect RSSI columns
    rssi_cols = [c for c in df.columns if str(c).startswith("rssi_")]
    if not rssi_cols:
        raise RuntimeError("CSV 未发现 rssi_ 列")
    ap_list = rssi_cols

    # ref origin = mean LLA
    ref = LLA(lat=float(df["lat"].mean()), lon=float(df["lon"].mean()), alt=float(df["alt"].mean()))

    input_dim = len(ap_list) * 7
    seq_len = int(max(5, args.seq_len))

    meta = {
        "env_id": args.env,
        "features": {
            "window_n": 10,
            "missing_rssi": -100,
            "clip": [-100, -30],
            "per_ap": ["mean", "median", "std", "min", "max", "last", "mask"],
            "valid_rule": "value != -100",
            "seq_len": seq_len,
        },
        "target": {"type": "lla", "fields": ["lat", "lon", "alt"], "train_space": "enu_m"},
        "model": {
            "type": "tcn_seq",
            "input_dim": input_dim,
            "channels": [256, 256, 128, 128],
            "kernel_size": int(args.kernel),
            "dropout": 0.12,
            "out_dim": 3,
        },
        "post": {
            "gate": {"v_max": 3.0, "margin": 1.0},
            "kalman": {"q_pos": 0.8, "q_vel": 1.5, "r_pos": 4.0},
        },
        "version": "2.0",
    }

    save_json(out / "meta.json", meta)
    save_json(out / "ap_list.json", {"env_id": args.env, "aps": ap_list})
    save_json(out / "norm.json", {"type": "minmax", "rssi_clip": [-100, -30], "map_to": [0, 1]})
    save_json(out / "ref_origin.json", {"lat0": ref.lat, "lon0": ref.lon, "alt0": ref.alt})
    save_json(out / "signature.json", {"env_id": args.env, "top_bssids": [col_to_bssid(c) for c in ap_list[: min(6, len(ap_list))]]})

    # split by sequence starts
    tr_idx, va_idx = split_train_val(len(df), val_ratio=args.val_ratio, seed=args.seed)
    tr_df = df.iloc[tr_idx].sort_index().reset_index(drop=True)
    va_df = df.iloc[va_idx].sort_index().reset_index(drop=True)

    ds_tr = SeqDataset(tr_df, ap_list, ref, meta, seq_len=seq_len)
    ds_va = SeqDataset(va_df, ap_list, ref, meta, seq_len=seq_len)
    if len(ds_tr) == 0 or len(ds_va) == 0:
        raise RuntimeError("有效序列样本不足：请降低 --seq_len 或增加数据量")

    dl_tr = DataLoader(ds_tr, batch_size=int(args.batch), shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=int(args.batch), shuffle=False, num_workers=0, drop_last=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TCNSeq(
        input_dim=input_dim,
        channels=[256, 256, 128, 128],
        kernel_size=int(args.kernel),
        dropout=0.12,
        out_dim=3,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    loss_pos = nn.SmoothL1Loss()
    best = 1e18
    history = []

    w_vel = float(args.w_vel)
    w_acc = float(args.w_acc)

    for ep in range(1, int(args.epochs) + 1):
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for x, y in dl_tr:
            x = x.to(device)  # (B,T,F)
            y = y.to(device)  # (B,T,3)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            lp = loss_pos(pred, y)
            lv, la = smoothness_losses(pred)
            loss = lp + w_vel * lv + w_acc * la
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_sum += float(loss.item()) * x.size(0)
            tr_n += int(x.size(0))

        tr_loss = tr_sum / max(1, tr_n)

        model.eval()
        va_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for x, y in dl_va:
                x = x.to(device)
                y = y.to(device)
                pred = model(x)
                lp = loss_pos(pred, y)
                lv, la = smoothness_losses(pred)
                loss = lp + w_vel * lv + w_acc * la
                va_sum += float(loss.item()) * x.size(0)
                va_n += int(x.size(0))
        va_loss = va_sum / max(1, va_n)

        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss})
        if va_loss < best:
            best = va_loss
            torch.save({"state_dict": model.state_dict(), "meta": meta}, out / "best.pt")

        print(
            f"PROGRESS epoch={ep} epochs={args.epochs} train_loss={tr_loss:.6f} val_loss={va_loss:.6f} best={best:.6f}",
            flush=True,
        )
        if ep == 1 or ep % 5 == 0:
            print(f"[{ep}/{args.epochs}] train={tr_loss:.6f} val={va_loss:.6f} best={best:.6f}", flush=True)

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    # --- export eval_out.csv (per-row prediction, using a sliding window) ---
    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # prepare per-row feature vectors
    feats = []
    for _, r in df.iterrows():
        window_map = {apn: parse_rssi_window(r.get(apn)) for apn in ap_list}
        feats.append(
            build_feature_vector(ap_list, window_map, missing_rssi=-100, clip=(-100, -30), norm="minmax_0_1")
        )
    feats = np.asarray(feats, dtype=np.float32)  # (N,F)

    preds_enu = np.zeros((len(df), 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(len(df)):
            s = max(0, i - seq_len + 1)
            xseq = feats[s : i + 1]
            if xseq.shape[0] < seq_len:
                pad = np.repeat(xseq[:1], seq_len - xseq.shape[0], axis=0)
                xseq = np.concatenate([pad, xseq], axis=0)
            xt = torch.from_numpy(xseq).unsqueeze(0).to(device)  # (1,T,F)
            yseq = model(xt).cpu().numpy()[0]
            preds_enu[i] = yseq[-1]

    preds_lla = []
    for y in preds_enu:
        lla = enu_to_lla(ENU(e=float(y[0]), n=float(y[1]), u=float(y[2])), ref)
        preds_lla.append([lla.lat, lla.lon, lla.alt])
    preds_lla = np.asarray(preds_lla, dtype=np.float64)

    df_out = df.copy()
    df_out["pred_lat"] = preds_lla[:, 0]
    df_out["pred_lon"] = preds_lla[:, 1]
    df_out["pred_alt"] = preds_lla[:, 2]
    df_out.to_csv(out / "eval_out.csv", index=False)


if __name__ == "__main__":
    main()
