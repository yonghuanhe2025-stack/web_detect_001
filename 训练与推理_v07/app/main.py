from __future__ import annotations
import argparse, json, time, threading, socket, sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTimer, QProcess

from app.ui import MainUI
from app.inference.env_manager import discover_envs, load_env_pack, match_env
from app.inference.stream import StreamAssembler
from app.inference.features import parse_rssi_window, build_feature_vector
from collections import deque

from app.inference.model import load_model_by_meta
from app.inference.geodesy import LLA, ENU, lla_to_enu, enu_to_lla
from app.inference.filter import CVKalman3D, gate_jump
from tools.traj_viz import TrajXY, plot_three, make_merged_video

class InferenceRunner:
    def __init__(self, ui: MainUI):
        self.ui = ui
        self.running = False
        self.thread = None

        self.env_root = Path("checkpoints")
        self.env_id = "auto"
        self.source = "csv"
        self.csv_path = None
        self.udp_port = 8080
        self.out_dir = Path("outputs")
        # speed controls
        self.infer_hz = 10.0   # model forward rate
        self.map_hz = 10.0     # map update rate
        self.csv_hz = 10.0     # csv replay speed (rows/sec) when source=csv


        # buffers for offline evaluation (CSV source)
        self._gt_lla = []
        self._pred_lla = []

        # loaded
        self.envs = {}
        self.pack = None
        self.model = None
        self.device = "cpu"
        self.assembler = None

        # sequence + filtering (per target)
        self._feat_hist = {}   # target_id -> deque([xvec])
        self._kf = {}          # target_id -> CVKalman3D
        self._last_t = {}      # target_id -> last timestamp
        self.filter_enable = True
        self.v_max = 3.0
        self.gate_margin = 1.0

    def log(self, s):
        # Always marshal to GUI thread
        try:
            self.ui.sig_log.emit(str(s))
        except Exception:
            pass

    def status(self, s):
        try:
            self.ui.sig_status.emit(str(s))
        except Exception:
            pass

    def reload_envs(self):
        self.envs = discover_envs(str(self.env_root))
        self.ui.env_combo.clear()
        self.ui.env_combo.addItem("auto")
        for k in sorted(self.envs.keys()):
            self.ui.env_combo.addItem(k)
        self.log(f"发现环境：{list(self.envs.keys())}")

    def load_pack_and_model(self, env_id: str):
        if env_id not in self.envs:
            raise RuntimeError(f"env {env_id} not found under {self.env_root}")
        self.pack = self.envs[env_id]
        meta = self.pack.meta
        ckpt = str(self.pack.ckpt_dir/"best.pt")
        self.model = load_model_by_meta(ckpt, meta, device=self.device)

        # cache model type / seq_len
        m = meta.get("model", {})
        self.model_type = str(m.get("type", "resmlp")).lower()
        self.seq_len = int(meta.get("features", {}).get("seq_len", 1))
        # assembler for UDP mode
        feats = meta.get("features", {})
        window_n = int(feats.get("window_n", 10))
        missing = int(feats.get("missing_rssi", -100))
        self.assembler = StreamAssembler(self.pack.ap_list, window_n=window_n, missing_rssi=missing)
        self.log(f"已加载 env={env_id} ckpt={ckpt}")

    def start(self, env_root, env_id, source, csv_path, udp_port, out_dir, infer_hz=10, map_hz=10, csv_hz=10,
              filter_enable=True, v_max=3.0, gate_margin=1.0):
        self.env_root = Path(env_root)
        self.env_id = env_id
        self.source = source
        self.csv_path = csv_path
        self.udp_port = int(udp_port)
        self.out_dir = Path(out_dir) if out_dir else Path("outputs")
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # speed controls (UI adjustable)
        try:
            self.infer_hz = float(infer_hz)
            self.map_hz = float(map_hz)
            self.csv_hz = float(csv_hz)
        except Exception:
            self.infer_hz, self.map_hz, self.csv_hz = 10.0, 10.0, 10.0
        self.infer_hz = max(0.5, min(self.infer_hz, 60.0))
        self.map_hz = max(0.5, min(self.map_hz, 30.0))
        self.csv_hz = max(0.5, min(self.csv_hz, 200.0))


        # speed controls
        try:
            self.infer_hz = float(infer_hz)
            self.map_hz = float(map_hz)
            self.csv_hz = float(csv_hz)
        except Exception:
            self.infer_hz, self.map_hz, self.csv_hz = 10.0, 10.0, 10.0
        self.infer_hz = max(0.5, min(self.infer_hz, 60.0))
        self.map_hz = max(0.5, min(self.map_hz, 60.0))
        self.csv_hz = max(0.5, min(self.csv_hz, 500.0))

        self._gt_lla.clear()
        self._pred_lla.clear()

        # reset per-target state
        self._feat_hist.clear()
        self._kf.clear()
        self._last_t.clear()
        self.filter_enable = bool(filter_enable)
        self.v_max = float(v_max)
        self.gate_margin = float(gate_margin)

        self.reload_envs()
        if not self.envs:
            raise RuntimeError("未找到任何模型包（需要 checkpoints/<ENV>/best.pt + meta.json）")

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.status("running")
        # UI button state must be updated on GUI thread
        QTimer.singleShot(0, lambda: (self.ui.btn_start.setEnabled(False), self.ui.btn_stop.setEnabled(True)))

    def stop(self):
        self.running = False
        self.status("stopping...")
        QTimer.singleShot(0, lambda: (self.ui.btn_stop.setEnabled(False), self.ui.btn_start.setEnabled(True)))

    @torch.no_grad()
    def _infer_one(self, window_map: dict, env_id: str, target_id: str = "default"):
        meta = self.pack.meta
        feats = meta.get("features", {})
        missing = int(feats.get("missing_rssi", -100))
        clip = feats.get("clip", [-100, -30])
        norm = self.pack.norm
        norm_type = "minmax_0_1"
        ap_list = self.pack.ap_list

        x = build_feature_vector(ap_list, window_map, missing_rssi=missing, clip=(clip[0], clip[1]), norm=norm_type)

        # ---- sequence-aware inference ----
        if self.model_type in ("tcn_seq", "tcn", "tcnseq"):
            hist = self._feat_hist.get(target_id)
            if hist is None:
                hist = deque(maxlen=max(1, int(self.seq_len)))
                self._feat_hist[target_id] = hist
            hist.append(x)
            if len(hist) < max(1, int(self.seq_len)):
                # pad with first item
                while len(hist) < max(1, int(self.seq_len)):
                    hist.appendleft(hist[0])
            xseq = np.stack(list(hist), axis=0).astype(np.float32)  # (T,F)
            xt = torch.from_numpy(xseq).float().unsqueeze(0)  # (1,T,F)
            yseq = self.model(xt).cpu().numpy()[0]  # (T,3)
            y = yseq[-1].reshape(-1)
        else:
            xt = torch.from_numpy(x).float().unsqueeze(0)
            y = self.model(xt).cpu().numpy().reshape(-1)  # ENU

        # ---- jump gating + Kalman smoothing (ENU) ----
        now_t = time.time()
        dt = now_t - float(self._last_t.get(target_id, now_t))
        self._last_t[target_id] = now_t

        raw_p = np.array([float(y[0]), float(y[1]), float(y[2])], dtype=np.float64)
        prev = None
        if target_id in self._kf and self._kf[target_id].x is not None:
            prev = self._kf[target_id].x[:3].copy()

        accept = True
        if self.filter_enable and prev is not None:
            accept = gate_jump(prev, raw_p, dt=dt, v_max=self.v_max, margin=self.gate_margin)

        if self.filter_enable:
            kf = self._kf.get(target_id)
            if kf is None:
                # try to take from meta
                post = self.pack.meta.get("post", {})
                kcfg = post.get("kalman", {}) if isinstance(post, dict) else {}
                kf = CVKalman3D(
                    q_pos=float(kcfg.get("q_pos", 0.8)),
                    q_vel=float(kcfg.get("q_vel", 1.5)),
                    r_pos=float(kcfg.get("r_pos", 4.0)),
                )
                self._kf[target_id] = kf
            kf.predict(max(1e-3, dt))
            if accept:
                filt_p = kf.update(raw_p)
            else:
                # reject update, keep prediction
                filt_p = kf.x[:3].copy() if kf.x is not None else raw_p
        else:
            filt_p = raw_p

        ref = self.pack.ref_origin
        ref_lla = LLA(lat=float(ref["lat0"]), lon=float(ref["lon0"]), alt=float(ref.get("alt0",0.0)))
        lla = enu_to_lla(ENU(e=float(filt_p[0]), n=float(filt_p[1]), u=float(filt_p[2])), ref_lla)
        return {"env_id": env_id, "lat": lla.lat, "lon": lla.lon, "alt": lla.alt, "raw_e": float(raw_p[0]), "raw_n": float(raw_p[1]), "raw_u": float(raw_p[2]), "accepted": bool(accept)}

    def _ensure_env_loaded(self, env_id: str, observed_bssids=None):
        # decide env
        if env_id != "auto":
            if (self.pack is None) or (self.pack.env_id != env_id):
                self.load_pack_and_model(env_id)
            return env_id

        # auto
        if observed_bssids is None:
            # fallback: first env
            pick = sorted(self.envs.keys())[0]
            if (self.pack is None) or (self.pack.env_id != pick):
                self.load_pack_and_model(pick)
            return pick

        m = match_env(self.envs, observed_bssids, threshold=0.5)
        pick = m or sorted(self.envs.keys())[0]
        if (self.pack is None) or (self.pack.env_id != pick):
            self.load_pack_and_model(pick)
        return pick

    def _run(self):
        try:
            if self.source == "csv":
                self._run_csv()
            else:
                self._run_udp()
        except Exception as e:
            self.log(f"ERROR: {e}")
        finally:
            self.running = False
            QTimer.singleShot(0, lambda: (self.ui.btn_stop.setEnabled(False), self.ui.btn_start.setEnabled(True)))
            self.status("stopped")

    def _run_csv(self):
        if not self.csv_path:
            raise RuntimeError("CSV 路径为空")
        df = pd.read_csv(self.csv_path)
        # detect RSSI columns
        rssi_cols = [c for c in df.columns if str(c).startswith("rssi_")]
        if not rssi_cols:
            raise RuntimeError("CSV 中未找到 rssi_ 列")

        # infer env if auto: use data_id
        env_from_data = str(df.iloc[0].get("data_id", "")).strip()
        use_env = env_from_data if self.env_id == "auto" and env_from_data in self.envs else self.env_id
        use_env = self._ensure_env_loaded(use_env)

        # map page
        self.log(f"CSV推理 rows={len(df)} env={use_env}")

        last_emit = 0.0
        emit_interval = 1.0 / max(0.5, float(self.map_hz))  # seconds, map refresh

        for i, row in df.iterrows():
            if not self.running:
                break
            # build window_map from row windows
            window_map = {}
            for ap in self.pack.ap_list:
                if ap in df.columns:
                    window_map[ap] = parse_rssi_window(row[ap])
            payload = self._infer_one(window_map, use_env, target_id="csv")
            # record GT/PRED for compare plots
            try:
                self._gt_lla.append((float(row["lat"]), float(row["lon"]), float(row["alt"])))
                self._pred_lla.append((float(payload["lat"]), float(payload["lon"]), float(payload["alt"])))
            except Exception:
                pass
            # 实时刷新地图（节流，避免卡顿）
            now = time.time()
            if now - last_emit >= emit_interval:
                # marshal map update to GUI thread
                self.ui.sig_map.emit(payload)
                last_emit = now
            # 控制CSV推理速度（行/秒）
            try:
                time.sleep(1.0 / max(0.5, float(self.csv_hz)))
            except Exception:
                pass

            if i % 10 == 0:
                self.status(f"csv {i+1}/{len(df)} lat={payload['lat']:.7f} lon={payload['lon']:.7f} alt={payload['alt']:.2f}")

        # After playback: export compare plots/table/video
        try:
            if len(self._pred_lla) > 5 and len(self._gt_lla) == len(self._pred_lla):
                out_dir = self.out_dir / "inference" / use_env
                out_dir.mkdir(parents=True, exist_ok=True)

                # save CSV
                df_out = df.iloc[: len(self._pred_lla)].copy()
                df_out["pred_lat"] = [p[0] for p in self._pred_lla]
                df_out["pred_lon"] = [p[1] for p in self._pred_lla]
                df_out["pred_alt"] = [p[2] for p in self._pred_lla]
                df_out.to_csv(out_dir / "infer_out.csv", index=False)

                ref = self.pack.ref_origin
                ref_lla = LLA(lat=float(ref["lat0"]), lon=float(ref["lon0"]), alt=float(ref.get("alt0", 0.0)))
                gt_enu = [lla_to_enu(LLA(lat=a, lon=b, alt=c), ref_lla) for a, b, c in self._gt_lla]
                pr_enu = [lla_to_enu(LLA(lat=a, lon=b, alt=c), ref_lla) for a, b, c in self._pred_lla]
                gt_xy = TrajXY(x=np.asarray([e.e for e in gt_enu]), y=np.asarray([e.n for e in gt_enu]))
                pr_xy = TrajXY(x=np.asarray([e.e for e in pr_enu]), y=np.asarray([e.n for e in pr_enu]))

                plots_dir = out_dir / "plots"
                plot_three(gt_xy, pr_xy, plots_dir, prefix="infer")
                try:
                    make_merged_video(gt_xy, pr_xy, plots_dir / "infer_traj_video", fps=10, max_points=300)
                except Exception as e:
                    self.log(f"WARN: video export failed: {e}")

                self.log(f"[INFER] outputs saved to: {out_dir}")
        except Exception as e:
            self.log(f"[INFER] export ERROR: {e}")

    def _run_udp(self):
        # UDP receiver (threaded). We decouple:
        # - input (UDP packets) -> update latest RSSI snapshot cache
        # - inference tick @ infer_hz
        # - map refresh tick @ map_hz
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", self.udp_port))
        sock.settimeout(0.2)
        self.log(f"UDP listening on 0.0.0.0:{self.udp_port}")

        last_infer = 0.0
        last_emit = 0.0
        infer_period = 1.0 / max(0.5, float(self.infer_hz))
        emit_period = 1.0 / max(0.5, float(self.map_hz))

        latest_env = "auto"
        latest_rssi_map = None
        latest_by_target = {}  # target_id -> {ap_key: rssi}
        assemblers_by_target = {}  # target_id -> StreamAssembler
        last_emit_by_target = {}  # target_id -> last emit time
        last_raw_emit = 0.0

        def _normalize_key(k: str) -> str:
            """Normalize AP key from UDP to match training ap_list when possible.

            We accept BSSID forms like:
            - '10:20:BA:57:49:C4'
            - '10_20_BA_57_49_C4'
            - 'rssi_10_20_BA_57_49_C4'
            and try to map them to the training column style used in ap_list.
            """
            ks = str(k).strip()
            if not ks:
                return ks
            # unify separators
            ks2 = ks.replace(":", "_").replace("-", "_")
            # drop common prefixes
            for pref in ("bssid_", "mac_", "ap_", "rssi_"):
                if ks2.lower().startswith(pref):
                    ks2 = ks2[len(pref):]
            # training ap_list may store either 'rssi_<...>' or just '<...>'
            # We'll prefer exact matches later.
            return ks2

        
        def _extract_rssi_map(msg: dict) -> dict:
            """Best-effort extraction of RSSI map from arbitrary UDP JSON payload.

            Supported payloads:
              1) {"rssi": {<ap>: <rssi>, ...}}
              2) {"rssi_map": {...}}
              3) {"wifi": [{"bssid": "...", "rssi": -67}, ...]}  (also supports "aps"/"scan"/"scans")
              4) top-level AP fields like {"rssi_10_20_BA_..": -67, "10:20:BA:..": -67, ...}

            We DO NOT treat unrelated numeric fields (sequence_num, counters, etc.) as RSSI.
            """
            if not isinstance(msg, dict):
                return {}

            # common schemas
            if isinstance(msg.get("rssi"), dict):
                return msg.get("rssi") or {}
            if isinstance(msg.get("rssi_map"), dict):
                return msg.get("rssi_map") or {}

            # list-based schemas
            for key in ("wifi", "aps", "scan", "scans", "wifi_scan", "wifi_scans"):
                if isinstance(msg.get(key), list):
                    out = {}
                    for it in msg.get(key):
                        if isinstance(it, dict):
                            k = it.get("bssid") or it.get("mac") or it.get("id") or it.get("ap") or it.get("ssid")
                            v = it.get("rssi") or it.get("RSSI") or it.get("signal")
                            if k is None or v is None:
                                continue
                            out[str(k)] = v
                    return out

            # dict nested under wifi/scans
            for key in ("wifi", "scan", "scans", "wifi_scan"):
                if isinstance(msg.get(key), dict):
                    # allow {"wifi":{"rssi":{...}}} or {"wifi":{"aps":[...]}}
                    inner = msg.get(key)
                    if isinstance(inner.get("rssi"), dict):
                        return inner.get("rssi") or {}
                    if isinstance(inner.get("rssi_map"), dict):
                        return inner.get("rssi_map") or {}
                    if isinstance(inner.get("aps"), list):
                        out = {}
                        for it in inner.get("aps"):
                            if isinstance(it, dict):
                                k = it.get("bssid") or it.get("mac") or it.get("id")
                                v = it.get("rssi")
                                if k is None or v is None:
                                    continue
                                out[str(k)] = v
                        return out

            # fallback: only accept keys that LOOK like AP identifiers
            out = {}
            ap_like = re.compile(r"^(rssi[_:])?([0-9A-Fa-f]{2}([:_-][0-9A-Fa-f]{2}){5})$")
            ap_like2 = re.compile(r"^(rssi_)?([0-9A-Fa-f]{2}(_[0-9A-Fa-f]{2}){5})$")
            for k, v in msg.items():
                ks = str(k).strip()
                if not ks:
                    continue
                if ap_like.match(ks) or ap_like2.match(ks):
                    out[ks] = v
                elif ks.lower().startswith("rssi_") and len(ks) >= 8:
                    # allow training-style columns like rssi_10_20_BA_...
                    out[ks] = v
            return out


            # fallback: treat top-level numeric fields as rssi candidates (excluding known fields)
            out = {}
            skip = {"lat", "lon", "alt", "env", "env_id", "data_id", "ts", "timestamp", "start_timestamp", "end_timestamp"}
            for k, v in msg.items():
                if str(k) in skip:
                    continue
                if isinstance(v, (int, float)):
                    out[str(k)] = float(v)
                elif isinstance(v, str):
                    vs = v.strip()
                    # allow numeric strings like "-67" or "-67.5"
                    try:
                        out[str(k)] = float(vs)
                    except Exception:
                        pass
            return out

        def _to_float(v):
            """Parse RSSI value to float.

            Accepts numbers, numeric strings, or window strings like '-70;-71;-72'.
            For window strings we take the last numeric item.
            """
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, str):
                vs = v.strip()
                if ";" in vs:
                    parts = [p.strip() for p in vs.split(";") if p.strip()]
                    for p in reversed(parts):
                        try:
                            return float(p)
                        except Exception:
                            continue
                    raise ValueError("no numeric in window string")
                return float(vs)
            raise ValueError("unsupported type")

        while self.running:
            # 1) Receive packets (non-blocking-ish) and update latest cache
            try:
                data, addr = sock.recvfrom(65535)
                try:
                    msg = json.loads(data.decode("utf-8", errors="ignore"))
                    # env id may be carried as env_id / env / data_id
                    env_id = str(msg.get("env_id") or msg.get("env") or msg.get("data_id") or "auto")
                    env_id = env_id.strip() or "auto"

                    # ---- schema: fixed-station packet containing wifi_scan_results ----
                    if isinstance(msg.get("wifi_scan_results"), list) and (msg.get("ap_mac") or msg.get("scanner_mac") or msg.get("station_mac")):
                        ap_mac = str(msg.get("ap_mac") or msg.get("scanner_mac") or msg.get("station_mac") or "").strip()
                        ap_key_norm = _normalize_key(ap_mac) if ap_mac else ""
                        # Resolve to training column key if possible
                        ap_set = set(self.pack.ap_list) if (self.pack is not None and getattr(self.pack, "ap_list", None)) else None
                        ap_key = ap_key_norm
                        if ap_set is not None and ap_key_norm:
                            if ap_mac in ap_set: ap_key = ap_mac
                            elif ap_key_norm in ap_set: ap_key = ap_key_norm
                            elif f"rssi_{ap_key_norm}" in ap_set: ap_key = f"rssi_{ap_key_norm}"
                        # Update per-target latest map (support multiple LOC=Test=####)
                        for it in msg.get("wifi_scan_results"):
                            if not isinstance(it, dict):
                                continue
                            ssid = str(it.get("ssid") or "").strip()
                            rssi_v = it.get("rssi")
                            if not ssid or rssi_v is None or not ap_key:
                                continue
                            try:
                                rssi_f = _to_float(rssi_v)
                            except Exception:
                                continue
                            # target id: use full ssid, but for LOC=Test=xxxx we keep suffix
                            target_id = ssid
                            if ssid.startswith("LOC=Test="):
                                target_id = ssid.split("LOC=Test=", 1)[1] or ssid
                            latest_by_target.setdefault(target_id, {})[ap_key] = rssi_f
                            latest_env = env_id
                        # log raw (rate-limited)
                        try:
                            if getattr(self.ui, "chk_udp_raw", None) is None or self.ui.chk_udp_raw.isChecked():
                                now2 = time.time()
                                if now2 - last_raw_emit >= 0.2:
                                    last_raw_emit = now2
                                    # show summary per packet
                                    ssids = [str(x.get("ssid")) for x in msg.get("wifi_scan_results") if isinstance(x, dict) and x.get("ssid")]
                                    self.ui.sig_log.emit(f"[UDP] env={env_id} ap={ap_key} scans={len(ssids)} targets={ssids[:5]}{'...' if len(ssids)>5 else '' }")
                        except Exception:
                            pass
                        # ensure env loaded using observed ap key
                        observed = [ap_key] if ap_key else []
                        use_env = self._ensure_env_loaded(env_id if env_id else "auto", observed_bssids=observed)
                    else:
                        raw_map = _extract_rssi_map(msg) or {}
                        # If we can't extract any RSSI values, emit a debug line (rate-limited)
                        if not raw_map:
                            try:
                                now2 = time.time()
                                if now2 - last_raw_emit >= 0.5:
                                    last_raw_emit = now2
                                    keys = list(msg.keys())[:20]
                                    self.ui.sig_log.emit(f"[UDP][WARN] 未解析到任何 AP-RSSI。JSON keys={keys}")
                            except Exception:
                                pass
                        # Normalize keys and try to match current env ap_list.
                        rssi_map = {}
                        ap_set = set(self.pack.ap_list) if (self.pack is not None and getattr(self.pack, "ap_list", None)) else None
                        for k, v in raw_map.items():
                            nk = _normalize_key(k)
                            cand = [str(k), nk, f"rssi_{nk}"]
                            chosen = None
                            if ap_set is not None:
                                for c in cand:
                                    if c in ap_set:
                                        chosen = c; break
                            try:
                                rssi_map[chosen or cand[1]] = _to_float(v)
                            except Exception:
                                pass
                        latest_env = env_id
                        latest_rssi_map = rssi_map
                        # emit raw UDP data to log (rate-limited)
                        try:
                            if getattr(self.ui, "chk_udp_raw", None) is None or self.ui.chk_udp_raw.isChecked():
                                now2 = time.time()
                                if now2 - last_raw_emit >= 0.2:
                                    last_raw_emit = now2
                                    items = list(rssi_map.items())
                                    head = items[:8]
                                    tail_note = "" if len(items)<=8 else f" ...(+{len(items)-8})"
                                    s = "{" + ", ".join([f"{k}:{v}" for k,v in head]) + "}" + tail_note
                                    if not items:
                                        keys = list(msg.keys())
                                        self.ui.sig_log.emit(f"[UDP] env={env_id} rssi={{}} keys={keys[:12]}{'...'+str(len(keys)) if len(keys)>12 else '' }")
                                    else:
                                        self.ui.sig_log.emit(f"[UDP] env={env_id} rssi={s}")
                        except Exception:
                            pass
                        observed = list(rssi_map.keys())
                        use_env = self._ensure_env_loaded(env_id if env_id else "auto", observed_bssids=observed)
                        # keep default target assembler cache
                        latest_by_target.setdefault("default", {}).update(rssi_map)
                except Exception:
                    pass
            except socket.timeout:
                pass
            except Exception:
                pass

            # 2) Inference tick
            now = time.time()
            if (now - last_infer) < infer_period:
                continue
            last_infer = now

            if self.pack is None or self.model is None:
                continue
            # For multi-target inference, maintain one assembler per target_id.
            use_env = self.pack.env_id
            ap_set2 = set(self.pack.ap_list) if getattr(self.pack, 'ap_list', None) else set()
            # iterate over all known targets (e.g., LOC=Test=0001/0002/...)
            for target_id, rmap in list(latest_by_target.items()):
                if not isinstance(rmap, dict) or not rmap:
                    continue
                if target_id not in assemblers_by_target:
                    assemblers_by_target[target_id] = StreamAssembler(self.pack.ap_list, window_n=10, missing_rssi=-100)
                assembler = assemblers_by_target[target_id]
                # align keys to ap_list
                aligned = {}
                for k, v in rmap.items():
                    nk = _normalize_key(k)
                    try:
                        if k in ap_set2:
                            aligned[k] = _to_float(v)
                        elif nk in ap_set2:
                            aligned[nk] = _to_float(v)
                        elif f'rssi_{nk}' in ap_set2:
                            aligned[f'rssi_{nk}'] = _to_float(v)
                    except Exception:
                        pass
                assembler.push_snapshot(aligned if aligned else rmap)
                if not assembler.ready():
                    continue
                payload = self._infer_one(assembler.window_map(), use_env, target_id=target_id)
                payload['target_id'] = target_id
                # Map refresh tick per target (throttle)
                t_last = last_emit_by_target.get(target_id, 0.0)
                if (now - t_last) >= emit_period:
                    self.ui.sig_map.emit(payload)
                    last_emit_by_target[target_id] = now
                # update status with the most recent target (last iter)
                self.status(f"udp env={use_env} target={target_id} lat={payload['lat']:.7f} lon={payload['lon']:.7f} alt={payload['alt']:.2f}")


class TrainRunner:
    """用 QProcess 启动 tools/train.py，把输出回显到 UI 日志，并支持停止。"""

    def __init__(self, ui: MainUI, on_done=None):
        self.ui = ui
        self.proc: QProcess | None = None
        self.on_done = on_done

    def log(self, s):
        # QProcess callbacks run on GUI thread, but we still go through the signal
        # to keep a single code path (and avoid any accidental cross-thread UI calls).
        try:
            self.ui.sig_log.emit(str(s))
        except Exception:
            pass

    def start(self, env_id: str, csv_path: str, out_root: str, epochs: int, batch: int, lr: float):
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            raise RuntimeError("训练进程已在运行")
        if not csv_path:
            raise RuntimeError("训练CSV为空")
        env_id = env_id.strip() or "W000"
        out_dir = str(Path(out_root)/env_id)

        self.proc = QProcess()
        self.proc.setProcessChannelMode(QProcess.MergedChannels)

        py = sys.executable
        args = [
            "-m", "tools.train",
            "--csv", csv_path,
            "--env", env_id,
            "--out", out_dir,
            "--epochs", str(int(epochs)),
            "--batch", str(int(batch)),
            "--lr", str(float(lr)),
        ]

        self.log("\n========== TRAIN START ==========")
        self.log(f"cmd: {py} {' '.join(args)}")

        def _read():
            if self.proc is None:
                return
            data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="ignore")
            if data.strip():
                for line in data.splitlines():
                    self.log(line)

        def _finished(code, status):
            self.log(f"========== TRAIN END (code={code}) ==========")
            if self.on_done:
                try:
                    self.on_done(env_id)
                except Exception as e:
                    self.log(f"post-train ERROR: {e}")

        self.proc.readyReadStandardOutput.connect(_read)
        self.proc.finished.connect(_finished)

        self.proc.start(py, args)
        if not self.proc.waitForStarted(3000):
            raise RuntimeError("训练进程启动失败")

    def stop(self):
        if self.proc is None:
            return
        if self.proc.state() == QProcess.NotRunning:
            return
        self.log("停止训练：kill process")
        self.proc.kill()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="auto", help="env id or auto")
    ap.add_argument("--ckpt", default="checkpoints", help="checkpoints root or env dir")
    ap.add_argument("--source", default="csv", choices=["csv","udp"])
    ap.add_argument("--csv", default="")
    ap.add_argument("--udp_port", default=8080, type=int)
    args = ap.parse_args()

    app = QApplication([])
    ui = MainUI()
    # Use ASCII-safe temp dir to avoid QWebEngine local-file issues on Windows paths with non-ASCII characters.
    import tempfile, shutil, os
    src_web = Path(__file__).parent/"web"
    tmp_web = Path(tempfile.gettempdir())/"dingwei_web"
    try:
        if tmp_web.exists():
            shutil.rmtree(tmp_web, ignore_errors=True)
        shutil.copytree(src_web, tmp_web)
    except Exception as _e:
        tmp_web = src_web
    ui.load_map(str(tmp_web/"map.html"))

    # trail show/hide
    try:
        ui.chk_trail.stateChanged.connect(lambda _: ui.set_trail_visible(ui.chk_trail.isChecked()))
    except Exception:
        pass
    ui.show()

    runner = InferenceRunner(ui)

    # -------- training process (QProcess) --------
    train_proc = QProcess()
    train_proc.setProcessChannelMode(QProcess.MergedChannels)  # stdout+stderr

    def _train_out_dir() -> str:
        base = ui.train_out_edit.text().strip() or "checkpoints"
        env = ui.train_env_edit.text().strip() or "W002"
        return str(Path(base) / env)

    def on_train_output():
        try:
            b = bytes(train_proc.readAllStandardOutput())
            if b:
                txt = b.decode("utf-8", errors="ignore")
                for line in txt.splitlines():
                    line = line.rstrip()
                    if not line:
                        continue
                    ui.append_log(line)
                    # 解析标准进度行：PROGRESS epoch=... epochs=... train_loss=... val_loss=...
                    if line.startswith("PROGRESS "):
                        try:
                            kv = {}
                            for part in line.split()[1:]:
                                if "=" in part:
                                    k, v = part.split("=", 1)
                                    kv[k] = v
                            ep = int(float(kv.get("epoch", 0)))
                            eps = int(float(kv.get("epochs", 1)))
                            tl = float(kv.get("train_loss")) if "train_loss" in kv else None
                            vl = float(kv.get("val_loss")) if "val_loss" in kv else None
                            ui.set_train_progress(ep, eps, tl, vl)
                            ui.set_status(f"training... epoch {ep}/{eps} val={vl:.6f}" if vl is not None else f"training... epoch {ep}/{eps}")
                        except Exception:
                            pass
        except Exception:
            pass

    def on_train_started():
        ui.append_log("[TRAIN] started")
        ui.set_status("training...")
        ui.reset_train_progress(int(ui.train_epochs.value()))
        ui.btn_train_start.setEnabled(False)
        ui.btn_train_stop.setEnabled(True)

    def on_train_finished(code, status):
        ui.append_log(f"[TRAIN] finished code={code} status={int(status)}")
        ui.btn_train_start.setEnabled(True)
        ui.btn_train_stop.setEnabled(False)
        ui.set_status("train done")
        # refresh env list for inference
        try:
            runner.env_root = Path(ui.ckpt_edit.text().strip() or "checkpoints")
            runner.reload_envs()
        except Exception as e:
            ui.append_log(f"reload envs ERROR: {e}")

    train_proc.readyReadStandardOutput.connect(on_train_output)
    train_proc.started.connect(on_train_started)
    train_proc.finished.connect(on_train_finished)

    def start_train():
        csv_path = ui.train_csv_edit.text().strip()
        env = ui.train_env_edit.text().strip() or "W002"
        out_dir = _train_out_dir()
        epochs = int(ui.train_epochs.value())
        batch = int(ui.train_batch.value())
        lr = float(ui.train_lr.value())

        if not csv_path:
            ui.append_log("ERROR: 训练CSV为空")
            return

        # ensure output folder exists
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        args2 = [
            "-m", "tools.train",
            "--csv", csv_path,
            "--env", env,
            "--out", out_dir,
            "--epochs", str(epochs),
            "--batch", str(batch),
            "--lr", str(lr),
        ]
        ui.append_log("[TRAIN] " + " ".join([sys.executable] + args2))
        train_proc.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        train_proc.start(sys.executable, args2)

    def stop_train():
        if train_proc.state() != QProcess.NotRunning:
            ui.append_log("[TRAIN] kill")
            train_proc.kill()
        ui.btn_train_stop.setEnabled(False)
        ui.btn_train_start.setEnabled(True)
        ui.set_status("train stopped")

    # initialize from args
    ui.ckpt_edit.setText(args.ckpt)
    ui.udp_edit.setText(str(args.udp_port))

    def on_start():
        try:
            runner.start(
                env_root=ui.ckpt_edit.text().strip(),
                env_id=ui.env_combo.currentText().strip() or "auto",
                source=(ui.source_combo.currentText().strip() if hasattr(ui, "source_combo") else "udp"),
                csv_path=(ui.infer_csv_edit.text().strip() if hasattr(ui, "infer_csv_edit") else None),
                udp_port=int(ui.udp_edit.text().strip() or "8080"),
                out_dir=ui.infer_out_edit.text().strip() or "outputs",
                infer_hz=float(ui.infer_hz_combo.currentText()) if hasattr(ui, "infer_hz_combo") else 10.0,
                map_hz=float(ui.map_hz_combo.currentText()) if hasattr(ui, "map_hz_combo") else 10.0,
                csv_hz=float(ui.csv_hz_spin.value()) if hasattr(ui, "csv_hz_spin") else 10.0,
                filter_enable=ui.chk_filter.isChecked() if hasattr(ui, "chk_filter") else True,
                v_max=float(ui.vmax_spin.value()) if hasattr(ui, "vmax_spin") else 3.0,
                gate_margin=float(ui.gate_spin.value()) if hasattr(ui, "gate_spin") else 1.0,
            )
        except Exception as e:
            ui.append_log(f"ERROR: {e}")

    def on_stop():
        runner.stop()

    ui.btn_start.clicked.connect(on_start)
    ui.btn_stop.clicked.connect(on_stop)

    ui.btn_train_start.clicked.connect(start_train)
    ui.btn_train_stop.clicked.connect(stop_train)

    # load env list shortly after UI shown
    def late_init():
        try:
            runner.env_root = Path(ui.ckpt_edit.text().strip() or "checkpoints")
            runner.reload_envs()
        except Exception as e:
            ui.append_log(f"init ERROR: {e}")
    QTimer.singleShot(300, late_init)

    app.exec_()

if __name__ == "__main__":
    main()
