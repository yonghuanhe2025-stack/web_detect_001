from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, QUrl, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox, QCheckBox, QPlainTextEdit,
    QLineEdit, QFileDialog, QGroupBox, QTabWidget, QSpinBox, QDoubleSpinBox, QProgressBar
)
from PyQt5.QtWebEngineWidgets import QWebEngineView
import json


class MainUI(QWidget):
    sig_log = pyqtSignal(str)
    sig_status = pyqtSignal(str)
    # cross-thread map update (dict payload)
    sig_map = pyqtSignal(object)
    sig_train_progress = pyqtSignal(int, int, float, float, float)  # epoch, epochs, train_loss, val_loss, best

    """上位机主界面：训练 + 推理 + 地图 + 日志。

    说明：
    - 训练由 main.py 使用 QProcess 启动 tools/train.py，并把 stdout/stderr 回显到日志框。
    - 推理由 main.py 的 InferenceRunner 控制。
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("DingWei RSSI → Lat/Lon/Alt（方案A）")
        self.resize(1400, 860)

        root = QHBoxLayout(self)

        # ================= Left: control + log =================
        left = QVBoxLayout()
        root.addLayout(left, 2)

        self.tabs = QTabWidget()
        left.addWidget(self.tabs, 3)

        # ---- Train tab
        self.tab_train = QWidget()
        self.tabs.addTab(self.tab_train, "训练")
        self._build_train_tab()

        # ---- Infer tab
        self.tab_infer = QWidget()
        self.tabs.addTab(self.tab_infer, "推理")
        self._build_infer_tab()

        # status
        self.status = QLabel("ready")
        self.status.setWordWrap(True)
        left.addWidget(self.status)

        # log
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        left.addWidget(self.log, 7)

        # ================= Right: map =================
        self.web = QWebEngineView()
        root.addWidget(self.web, 5)

        # thread-safe UI updates
        # Explicit queued connection ensures UI ops happen on the GUI thread.
        self.sig_log.connect(self.append_log, Qt.QueuedConnection)
        self.sig_status.connect(self.set_status, Qt.QueuedConnection)
        self.sig_map.connect(self.update_map, Qt.QueuedConnection)

    # ---------------- UI builders ----------------
    def _build_train_tab(self):
        layout = QVBoxLayout(self.tab_train)

        gb = QGroupBox("训练控制")
        gl = QVBoxLayout(gb)

        # env
        row0 = QHBoxLayout()
        row0.addWidget(QLabel("环境ID："))
        self.train_env_edit = QLineEdit("W002")
        row0.addWidget(self.train_env_edit, 1)
        gl.addLayout(row0)

        # csv
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("训练CSV："))
        self.train_csv_edit = QLineEdit("")
        self.btn_train_csv = QPushButton("选择…")
        row1.addWidget(self.train_csv_edit, 1)
        row1.addWidget(self.btn_train_csv)
        gl.addLayout(row1)

        # out dir
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("输出目录："))
        self.train_out_edit = QLineEdit("checkpoints")
        self.btn_train_out = QPushButton("选择…")
        row2.addWidget(self.train_out_edit, 1)
        row2.addWidget(self.btn_train_out)
        gl.addLayout(row2)

        # epochs/batch/lr
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("epochs："))
        self.train_epochs = QSpinBox()
        self.train_epochs.setRange(1, 2000)
        self.train_epochs.setValue(80)
        row3.addWidget(self.train_epochs)
        row3.addSpacing(8)
        row3.addWidget(QLabel("batch："))
        self.train_batch = QSpinBox()
        self.train_batch.setRange(1, 8192)
        self.train_batch.setValue(128)
        row3.addWidget(self.train_batch)
        row3.addSpacing(8)
        row3.addWidget(QLabel("lr："))
        self.train_lr = QDoubleSpinBox()
        self.train_lr.setDecimals(6)
        self.train_lr.setRange(1e-6, 1.0)
        self.train_lr.setSingleStep(1e-4)
        self.train_lr.setValue(1e-3)
        row3.addWidget(self.train_lr)
        gl.addLayout(row3)

        # start/stop
        row4 = QHBoxLayout()
        self.btn_train_start = QPushButton("开始训练")
        self.btn_train_stop = QPushButton("停止")
        self.btn_train_stop.setEnabled(False)
        row4.addWidget(self.btn_train_start)
        row4.addWidget(self.btn_train_stop)
        gl.addLayout(row4)

        # progress
        row5 = QHBoxLayout()
        row5.addWidget(QLabel("进度："))
        self.train_prog = QProgressBar()
        self.train_prog.setRange(0, 100)
        self.train_prog.setValue(0)
        row5.addWidget(self.train_prog, 1)
        gl.addLayout(row5)

        row6 = QHBoxLayout()
        self.train_prog_label = QLabel("epoch 0/0")
        self.train_loss_label = QLabel("train_loss=-")
        self.train_vloss_label = QLabel("val_loss=-")
        row6.addWidget(self.train_prog_label)
        row6.addSpacing(12)
        row6.addWidget(self.train_loss_label)
        row6.addSpacing(12)
        row6.addWidget(self.train_vloss_label)
        row6.addStretch(1)
        gl.addLayout(row6)

        layout.addWidget(gb)
        layout.addStretch(1)

        self.btn_train_csv.clicked.connect(self._pick_train_csv)
        self.btn_train_out.clicked.connect(self._pick_train_out)

    # ---------------- train progress helpers ----------------
    def set_train_progress(self, epoch: int, epochs: int, train_loss: float | None = None, val_loss: float | None = None):
        """UI 线程调用：刷新训练进度条/指标。"""
        epochs = max(1, int(epochs))
        epoch = max(0, int(epoch))
        pct = int(round(100.0 * min(epoch, epochs) / float(epochs)))
        self.train_prog.setValue(max(0, min(100, pct)))
        self.train_prog_label.setText(f"epoch {epoch}/{epochs}")
        if train_loss is not None:
            self.train_loss_label.setText(f"train_loss={train_loss:.6f}")
        if val_loss is not None:
            self.train_vloss_label.setText(f"val_loss={val_loss:.6f}")

    def reset_train_progress(self, epochs: int):
        """开始训练前调用"""
        epochs = max(1, int(epochs))
        self.train_prog.setValue(0)
        self.train_prog_label.setText(f"epoch 0/{epochs}")
        self.train_loss_label.setText("train_loss=-")
        self.train_vloss_label.setText("val_loss=-")

    def _build_infer_tab(self):
        layout = QVBoxLayout(self.tab_infer)

        gb = QGroupBox("推理控制")
        gl = QVBoxLayout(gb)

        # env
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("环境："))
        self.env_combo = QComboBox()
        self.env_combo.addItems(["auto"])  # will be filled by main.py
        row1.addWidget(self.env_combo, 1)
        gl.addLayout(row1)

        # ckpt dir
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("模型目录："))
        self.ckpt_edit = QLineEdit("checkpoints")
        self.btn_ckpt = QPushButton("选择…")
        row2.addWidget(self.ckpt_edit, 1)
        row2.addWidget(self.btn_ckpt)
        gl.addLayout(row2)

        # source
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("数据源："))
        self.source_combo = QComboBox()
        self.source_combo.addItems(["udp", "csv"])
        row3.addWidget(self.source_combo, 1)
        gl.addLayout(row3)


        # display options
        row_opt = QHBoxLayout()
        self.chk_trail = QCheckBox("显示轨迹(最近300点)")
        self.chk_trail.setChecked(True)
        self.chk_udp_raw = QCheckBox("显示UDP原始数据")
        self.chk_udp_raw.setChecked(True)
        row_opt.addWidget(self.chk_trail)
        row_opt.addWidget(self.chk_udp_raw)
        row_opt.addStretch(1)
        gl.addLayout(row_opt)

        # csv path (for csv inference)
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("CSV文件："))
        self.infer_csv_edit = QLineEdit("")
        self.btn_infer_csv = QPushButton("选择…")
        row4.addWidget(self.infer_csv_edit, 1)
        row4.addWidget(self.btn_infer_csv)
        gl.addLayout(row4)

        # udp port
        row5 = QHBoxLayout()
        row5.addWidget(QLabel("UDP端口："))
        self.udp_edit = QLineEdit("8080")
        row5.addWidget(self.udp_edit, 1)
        gl.addLayout(row5)

        # out dir
        row5b = QHBoxLayout()
        row5b.addWidget(QLabel("输出目录："))
        self.infer_out_edit = QLineEdit("outputs")
        self.btn_infer_out = QPushButton("选择…")
        row5b.addWidget(self.infer_out_edit, 1)
        row5b.addWidget(self.btn_infer_out)
        gl.addLayout(row5b)

        # speed controls
        row_speed = QHBoxLayout()
        row_speed.addWidget(QLabel("推理频率(Hz)："))
        self.infer_hz_combo = QComboBox()
        self.infer_hz_combo.addItems(["1","2","5","10","15","20","30"])
        self.infer_hz_combo.setCurrentText("10")
        row_speed.addWidget(self.infer_hz_combo)
        row_speed.addSpacing(10)
        row_speed.addWidget(QLabel("地图刷新(Hz)："))
        self.map_hz_combo = QComboBox()
        self.map_hz_combo.addItems(["1","2","5","10"])
        self.map_hz_combo.setCurrentText("10")
        row_speed.addWidget(self.map_hz_combo)
        row_speed.addSpacing(10)
        row_speed.addWidget(QLabel("CSV速度(行/秒)："))
        self.csv_hz_spin = QSpinBox()
        self.csv_hz_spin.setRange(1, 200)
        self.csv_hz_spin.setValue(10)
        row_speed.addWidget(self.csv_hz_spin)
        gl.addLayout(row_speed)

        # filter controls (jump gating + Kalman)
        row_filter = QHBoxLayout()
        self.chk_filter = QCheckBox("启用滤波/跳点过滤")
        self.chk_filter.setChecked(True)
        row_filter.addWidget(self.chk_filter)
        row_filter.addSpacing(10)
        row_filter.addWidget(QLabel("最大速度(米/秒)："))
        self.vmax_spin = QDoubleSpinBox()
        self.vmax_spin.setDecimals(2)
        self.vmax_spin.setRange(0.1, 30.0)
        self.vmax_spin.setValue(3.0)
        row_filter.addWidget(self.vmax_spin)
        row_filter.addSpacing(10)
        row_filter.addWidget(QLabel("门限裕量(米)："))
        self.gate_spin = QDoubleSpinBox()
        self.gate_spin.setDecimals(2)
        self.gate_spin.setRange(0.0, 20.0)
        self.gate_spin.setValue(1.0)
        row_filter.addWidget(self.gate_spin)
        row_filter.addStretch(1)
        gl.addLayout(row_filter)

        # start/stop
        row6 = QHBoxLayout()
        self.btn_start = QPushButton("开始推理")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        row6.addWidget(self.btn_start)
        row6.addWidget(self.btn_stop)
        gl.addLayout(row6)

        layout.addWidget(gb)
        layout.addStretch(1)

        self.btn_ckpt.clicked.connect(self._pick_ckpt)
        self.btn_infer_out.clicked.connect(self._pick_infer_out)
        self.btn_infer_csv.clicked.connect(self._pick_infer_csv)
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        self._on_source_changed(self.source_combo.currentText())

    # ---------------- pickers ----------------
    def _pick_ckpt(self):
        d = QFileDialog.getExistingDirectory(self, "选择 checkpoints 目录", self.ckpt_edit.text() or ".")
        if d:
            self.ckpt_edit.setText(d)


    def _pick_infer_csv(self):
        f, _ = QFileDialog.getOpenFileName(self, "选择推理 CSV", self.infer_csv_edit.text() or ".", "CSV (*.csv)")
        if f:
            self.infer_csv_edit.setText(f)

    def _on_source_changed(self, src: str):
        is_csv = (src == "csv")
        self.infer_csv_edit.setVisible(is_csv)
        self.btn_infer_csv.setVisible(is_csv)
        self.csv_hz_spin.setVisible(is_csv)
        self.udp_edit.setEnabled(not is_csv)

    def _pick_train_csv(self):
        f, _ = QFileDialog.getOpenFileName(self, "选择训练 CSV", self.train_csv_edit.text() or ".", "CSV (*.csv)")
        if f:
            self.train_csv_edit.setText(f)

    def _pick_train_out(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录（会创建 checkpoints/<ENV>）", self.train_out_edit.text() or ".")
        if d:
            self.train_out_edit.setText(d)

    def _pick_infer_out(self):
        d = QFileDialog.getExistingDirectory(self, "选择推理输出目录", self.infer_out_edit.text() or ".")
        if d:
            self.infer_out_edit.setText(d)

    # ---------------- helpers ----------------
    @pyqtSlot(str)
    def append_log(self, s: str):
        self.log.appendPlainText(s)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())

    @pyqtSlot(str)
    def set_status(self, s: str):
        self.status.setText(s)

    def load_map(self, html_path: str):
        p = Path(html_path).resolve()
        self.web.load(QUrl.fromLocalFile(str(p)))

    @pyqtSlot(bool)
    def set_trail_visible(self, visible: bool):
        """Show/hide trail (points + polyline) in Cesium."""
        v = "true" if visible else "false"
        try:
            self.web.page().runJavaScript(f"setTrailVisible({v});")
        except Exception:
            pass

    def update_map(self, payload):
        """UI线程调用：把推理结果推给 Cesium。payload 必须是 dict。"""
        if not isinstance(payload, dict):
            return
        # call JS: updateTrajectory(payload)
        js = "window.updateTrajectory(%s);" % json.dumps(payload, ensure_ascii=False)
        self.web.page().runJavaScript(js)
