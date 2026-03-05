# DingWei RSSI → Lat/Lon/Alt (方案A：每环境一套模型包)

本工程提供一套**可直接运行**的端到端方案：

- 训练：从你给的 CSV（每个 rssi 列是 10 个值，用 `;` 分隔）训练回归模型，输出 **best.pt + meta/ap_list/norm/ref_origin/signature**。
- 推理：加载模型包，对 **离线 CSV 回放** 或 **UDP 实时 RSSI** 推理出 `lat/lon/alt`，并在 **PyQt5 + Cesium** 地图中实时显示轨迹（最新 300 点，尾迹渐隐）。

> 你选择的是「方案A」：**每个环境一套模型包**（例如 checkpoints/W002/）。

---

## 1. 环境安装

建议新建 conda 环境（Windows/Linux 都可）：

```bash
conda create -n web_detect python=3.10 -y
conda activate web_detect

pip install -r requirements.txt
```

### requirements.txt 主要依赖
- PyQt5 + PyQtWebEngine（地图 WebView）
- torch（训练/推理）
- pandas / numpy
- matplotlib（评估图与轨迹三图 + 视频帧）

---

## 2. 数据格式（与你提供的一致）

CSV 至少包含：
- `data_id,start_timestamp,end_timestamp`
- 多列 `rssi_...`（每列是 10 个值，用 `;` 分隔，缺失用 -100）
- `lat, lon, alt`

示例（每行一个窗口）：
```
W002,2026/2/13 7:25,2026/2/13 7:25,"-90;-91;...;-100",... ,37.1957892,104.0824682,1592.498
```

---

## 3. 训练（生成 checkpoints/<ENV_ID>/ 模型包）

```bash
python tools/train.py --csv data/W002.csv --env W002 --out checkpoints/W002 --epochs 80
```

训练会输出：
- `checkpoints/W002/best.pt`
- `checkpoints/W002/meta.json`
- `checkpoints/W002/ap_list.json`
- `checkpoints/W002/norm.json`
- `checkpoints/W002/ref_origin.json`
- `checkpoints/W002/signature.json`
- `checkpoints/W002/history.csv`
- `checkpoints/W002/plots/*.png`（误差统计、轨迹三图）

---

## 4. 推理 + 地图实时显示（PyQt5）

### 4.1 离线回放（直接读训练 CSV）

```bash
python app/main.py --env W002 --ckpt checkpoints/W002 --source csv --csv data/W002.csv
```

### 4.2 UDP 实时推理（从你的采集端发 JSON）

```bash
python app/main.py --env auto --ckpt checkpoints --source udp --udp_port 8080
```

UDP 消息 JSON 格式（示例）：
```json
{
  "env_id": "W002",
  "timestamp": 1700000000.123,
  "rssi": {
    "rssi_10_20_BA_57_49_C4": -83,
    "rssi_10_20_BA_57_50_94": -60,
    "rssi_10_20_BA_59_B3_34": -92,
    "rssi_10_20_BA_75_4C_B4": -77,
    "rssi_30_ED_A0_B3_FB_68": -79
  }
}
```

说明：
- 发送的是**单次扫描值**（每个 AP 一个 RSSI），推理端会用 StreamAssembler 自动组装 10 值窗口。
- `env_id` 可省略；若 `--env auto`，系统会尝试用 `signature.json` 识别环境。

---

## 5. 地图说明（Cesium）

地图页面在 `app/web/map.html`，默认使用 Cesium CDN。
- 如果你在内网/离线环境，可把 Cesium JS/CSS 改为本地路径（你之前的离线工程也能直接替换）。

---

## 6. 目录结构

```
dingwei_rssi_lla_project/
  app/
    main.py
    ui.py
    inference/
      model.py
      features.py
      geodesy.py
      stream.py
      env_manager.py
    web/
      map.html
      qwebchannel.js
  tools/
    train.py
    eval.py
  data/
    W002.csv   (示例：你自行放入)
  checkpoints/
    W002/      (训练产物)
  requirements.txt
```

---

## 7. 你最关心的点（已按需求实现）

- 输出 `lat/lon/alt`（推理与训练都支持）
- Qt 上位机：训练/推理日志、实时地图展示
- 地图轨迹：**最新 300 点** + **尾迹渐隐**
- 训练评估：轨迹三图（GT / Pred / Overlay）+ 误差统计
