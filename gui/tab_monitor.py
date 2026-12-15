"""
Tab 3 Mixin: Real-Time Training & Evaluation Monitor (KPI cards, GPU/VRAM, live loss/val curves, logs).
"""

from __future__ import annotations

import pandas as pd

from gui.experiment_registry import query_live_gpu_stats
from gui.qt_compat import Figure, FigureCanvasQTAgg, Qt, QtGui, QtWidgets, style_dark_axes


class MonitorTabMixin:
    """Provides Tab 3 ('3. Gerçek Zamanlı İzleme') UI and live polling plots."""

    def _build_tab_monitor(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setSpacing(8)

        # 5 KPI Cards
        kpi_lay = QtWidgets.QHBoxLayout()
        self.kpi_labels: dict[str, QtWidgets.QLabel] = {}
        for key, title, init in [
            ("active", "Aktif Görev", "Beklemede"),
            ("step", "Epoch / Adım", "—"),
            ("loss", "Anlık Kayıp", "—"),
            ("val", "Doğrulama (ROUGE-L / CF1)", "—"),
            ("gpu", "Donanım & VRAM", query_live_gpu_stats()),
        ]:
            card = QtWidgets.QFrame()
            card.setObjectName("kpiCard")
            cl = QtWidgets.QVBoxLayout(card)
            t = QtWidgets.QLabel(title)
            t.setStyleSheet("color: #94A3B8; font-size: 9pt; font-weight: bold;")
            v = QtWidgets.QLabel(init)
            v.setStyleSheet("color: #F8FAFC; font-size: 11pt; font-weight: bold;")
            v.setWordWrap(True)
            cl.addWidget(t); cl.addWidget(v)
            kpi_lay.addWidget(card)
            self.kpi_labels[key] = v
        lay.addLayout(kpi_lay)

        # Progress bars + immediate Stop button
        pb_lay = QtWidgets.QGridLayout()
        self.pb_step = QtWidgets.QProgressBar(); self.pb_step.setFormat("Aktif Adım: %p%")
        self.pb_queue = QtWidgets.QProgressBar(); self.pb_queue.setFormat("Kuyruk İlerlemesi: %v / %m")
        self.pb_queue.setMaximum(1); self.pb_queue.setValue(0)
        self.btn_mon_stop = QtWidgets.QPushButton("⏹ İşlemi Durdur")
        self.btn_mon_stop.setObjectName("btnDanger")
        self.btn_mon_stop.setEnabled(False)
        self.btn_mon_stop.clicked.connect(self._stop_queue)

        pb_lay.addWidget(QtWidgets.QLabel("Mevcut Aşama:"), 0, 0)
        pb_lay.addWidget(self.pb_step, 0, 1)
        pb_lay.addWidget(QtWidgets.QLabel("Toplam Kuyruk:"), 0, 2)
        pb_lay.addWidget(self.pb_queue, 0, 3)
        pb_lay.addWidget(self.btn_mon_stop, 0, 4)
        pb_lay.setColumnStretch(1, 2); pb_lay.setColumnStretch(3, 1)
        lay.addLayout(pb_lay)

        # Live charts + log console in vertical splitter
        split = QtWidgets.QSplitter(Qt.Orientation.Vertical)

        self.mon_fig = Figure(figsize=(12, 4.0), facecolor="#0F172A")
        self.mon_canvas = FigureCanvasQTAgg(self.mon_fig)
        self.ax_steps = self.mon_fig.add_subplot(1, 2, 1)
        self.ax_hist = self.mon_fig.add_subplot(1, 2, 2)
        style_dark_axes(self.ax_steps, "Canlı Adım Kaybı (steps.csv)")
        style_dark_axes(self.ax_hist, "Doğrulama Metrikleri (history.csv)")
        split.addWidget(self.mon_canvas)

        log_w = QtWidgets.QWidget()
        log_l = QtWidgets.QVBoxLayout(log_w)
        log_l.setContentsMargins(0, 4, 0, 0)
        log_hdr = QtWidgets.QHBoxLayout()
        log_hdr.addWidget(QtWidgets.QLabel("Canlı Terminal Akışı"))
        self.chk_autoscroll = QtWidgets.QCheckBox("Otomatik Kaydır"); self.chk_autoscroll.setChecked(True)
        btn_clr_log = QtWidgets.QPushButton("Temizle")
        btn_clr_log.clicked.connect(lambda: self.txt_logs.clear())
        log_hdr.addStretch(); log_hdr.addWidget(self.chk_autoscroll); log_hdr.addWidget(btn_clr_log)
        log_l.addLayout(log_hdr)

        self.txt_logs = QtWidgets.QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        self.txt_logs.setMaximumBlockCount(4000)
        log_l.addWidget(self.txt_logs)
        split.addWidget(log_w)
        split.setSizes([380, 300])
        lay.addWidget(split, 1)

        self.tabs.addTab(tab, "3. Gerçek Zamanlı İzleme")

    def _style_dark_axes(self, ax, title: str):
        style_dark_axes(ax, title)

    def _append_log(self, text: str):
        cur = self.txt_logs.textCursor()
        cur.movePosition(QtGui.QTextCursor.MoveOperation.End)
        cur.insertText(text)
        if self.chk_autoscroll.isChecked():
            self.txt_logs.setTextCursor(cur)
            self.txt_logs.ensureCursorVisible()

    def _on_monitor_tick(self):
        self.kpi_labels["gpu"].setText(query_live_gpu_stats())
        ckpt_root, _ = self._io_roots()

        exp_name = self.active_ckpt_exp
        if not exp_name or not (ckpt_root / exp_name).exists():
            if ckpt_root.exists():
                dirs = [d for d in ckpt_root.iterdir() if d.is_dir() and (d / "steps.csv").exists()]
                if dirs:
                    exp_name = max(dirs, key=lambda d: (d / "steps.csv").stat().st_mtime).name
        if not exp_name:
            return

        exp_dir = ckpt_root / exp_name
        steps_csv = exp_dir / "steps.csv"
        hist_csv = exp_dir / "history.csv"

        self.ax_steps.clear()
        style_dark_axes(self.ax_steps, f"Canlı Adım Kaybı — {exp_name}")
        if steps_csv.exists() and steps_csv.stat().st_size > 40:
            try:
                ds = pd.read_csv(steps_csv)
                if len(ds) > 0:
                    self.ax_steps.plot(ds["global_step"], ds["total_loss"], color="#3B82F6", lw=1.8, label="Total")
                    self.ax_steps.plot(ds["global_step"], ds["sup_loss"], color="#38BDF8", lw=1.4, label="Ls")
                    self.ax_steps.plot(ds["global_step"], ds["mlc_loss"], color="#A855F7", lw=1.4, label="MLC")
                    self.ax_steps.set_xlabel("Adım", color="#CBD5E1", fontsize=8.5)
                    self.ax_steps.legend(fontsize=8, facecolor="#1E293B", labelcolor="#E2E8F0")
            except Exception:
                pass

        self.ax_hist.clear()
        style_dark_axes(self.ax_hist, f"Doğrulama Metrikleri — {exp_name}")
        if hist_csv.exists() and hist_csv.stat().st_size > 40:
            try:
                dh = pd.read_csv(hist_csv)
                if len(dh) > 0:
                    self.ax_hist.plot(dh["epoch"], dh["val_rouge_l"], "o-", color="#10B981", lw=2, label="ROUGE-L (%)")
                    self.ax_hist.plot(dh["epoch"], dh["val_bleu_4"], "s-", color="#60A5FA", lw=2, label="BLEU-4 (%)")
                    self.ax_hist.plot(dh["epoch"], dh["val_clinical_f1"], "^-", color="#F43F5E", lw=2, label="Klinik-F1 (%)")
                    self.ax_hist.set_xlabel("Epoch", color="#CBD5E1", fontsize=8.5)
                    self.ax_hist.legend(fontsize=8, facecolor="#1E293B", labelcolor="#E2E8F0")
            except Exception:
                pass

        self.mon_fig.tight_layout()
        self.mon_canvas.draw_idle()
