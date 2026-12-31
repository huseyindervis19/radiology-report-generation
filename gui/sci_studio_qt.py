"""
Real-Time PyQt6 / PySide6 Desktop Control Center for MIMIC-CXR & IU X-Ray
(BLIP-RAMT + ViT-GHFE).

Modular architecture under `gui/`:
  - `gui/qt_compat.py`           : PyQt6/PySide6 compat, Matplotlib QtAgg setup, DARK_QSS, HiDPI helpers
  - `gui/experiment_registry.py` : 16 SCI/SCIE experiments, dataset presets, hardware & status inspection
  - `gui/workers.py`             : Non-blocking `InferenceWorker` QThread
  - `gui/tab_data.py`            : Tab 1 (MIMIC-CXR & IU X-Ray download, splits, empirical graph)
  - `gui/tab_queue.py`           : Tab 2 (Dataset switching, hyperparameters, experiment queue)
  - `gui/tab_monitor.py`         : Tab 3 (KPIs, GPU/VRAM, live loss/validation curves & logs)
  - `gui/tab_results.py`         : Tab 4 (Aggregated tables, 8 paper figures & per-image card gallery)
  - `gui/tab_inference.py`       : Tab 5 (Live X-Ray inference, 3-panel KG card, 14-class bars & metrics)
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Optional

from gui.experiment_registry import detect_hardware, inspect_dataset_status
from gui.qt_compat import (  # noqa: F401
    BASE_DIR,
    DARK_QSS,
    QT_BINDING,
    QtCore,
    QtWidgets,
)
from gui.tab_data import DataTabMixin
from gui.tab_inference import InferenceTabMixin
from gui.tab_monitor import MonitorTabMixin
from gui.tab_queue import QueueTabMixin
from gui.tab_results import ResultsTabMixin
from gui.workers import InferenceWorker  # noqa: F401 (re-exported for backward compatibility)


class SCIStudioWindow(
    DataTabMixin,
    QueueTabMixin,
    MonitorTabMixin,
    ResultsTabMixin,
    InferenceTabMixin,
    QtWidgets.QMainWindow,
):
    """Main PyQt6/PySide6 Control Center managing datasets, training, monitoring, results, and live inference."""

    _STEP_RX = re.compile(r"Epoch\s+\[(\d+)/(\d+)\]\s+Step\s+\[(\d+)/(\d+)\]\s+Loss:\s+([\d.]+)\s+\(Ls:\s+([\d.]+)")
    _EPOCH_RX = re.compile(
        r"Epoch\s+(\d+)\s+Complete.*Val Loss:\s+([\d.]+).*Val ROUGE-L:\s+([\d.]+)%.*Val BLEU-4:\s+([\d.]+)%.*Val Clinical-F1:\s+([\d.]+)%"
    )
    _PROGRESS_RX = re.compile(r"\[PROGRESS\]\s*(\d+)/(\d+)(?:\s*\(([\d.]+)%\))?")
    _EVAL_RX = re.compile(r"\[(\d+)/(\d+)\]\s+evaluated")

    def __init__(self):
        super().__init__()
        self.hw = detect_hardware()
        self.active_dataset = "mimic"
        self.setWindowTitle(
            f"MIMIC-CXR & IU X-Ray | BLIP-RAMT + ViT-GHFE Kontrol Merkezi ({QT_BINDING} | {self.hw['backend'].upper()})"
        )
        self.resize(1460, 920)
        self.setStyleSheet(DARK_QSS)

        self.process: Optional[QtCore.QProcess] = None
        self.queue: list[dict[str, Any]] = []
        self.total_tasks = 0
        self.completed_tasks = 0
        self.active_task: Optional[dict[str, Any]] = None
        self.active_log_fp = None
        self.active_ckpt_exp: Optional[str] = None
        self.inf_worker: Optional[InferenceWorker] = None
        self._stopping_manually = False

        self.best_val_cf1 = 0.0
        self.best_val_rl = 0.0

        self._build_ui()
        self._refresh_dataset_status()
        self._refresh_table_statuses()
        self._refresh_results_tab()
        self._refresh_checkpoints_combo()

        ds_st = inspect_dataset_status(BASE_DIR)
        if not ds_st["mimic"]["splits_ready"] and not ds_st["iu_xray"]["splits_ready"]:
            self.tabs.setCurrentIndex(0)
        else:
            self.tabs.setCurrentIndex(1)

        self.monitor_timer = QtCore.QTimer(self)
        self.monitor_timer.timeout.connect(self._on_monitor_tick)
        self.monitor_timer.start(2000)
        self._on_monitor_tick()

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_lay = QtWidgets.QVBoxLayout(central)
        root_lay.setContentsMargins(10, 10, 10, 8)
        root_lay.setSpacing(8)

        hdr = QtWidgets.QHBoxLayout()
        title_lbl = QtWidgets.QLabel("BLIP-RAMT + ViT-GHFE | Gerçek Zamanlı SCI Deney & Çıkarım Stüdyosu")
        title_lbl.setStyleSheet("font-size: 14pt; font-weight: bold; color: #F8FAFC;")
        hw_badge = QtWidgets.QLabel(f"Donanım: {self.hw['device_name']} ({self.hw['vram_gb']} GB)")
        hw_badge.setStyleSheet("background: #1E3A8A; color: #BFDBFE; padding: 5px 12px; border-radius: 6px; font-weight: bold;")
        hdr.addWidget(title_lbl)
        hdr.addStretch()
        hdr.addWidget(hw_badge)
        root_lay.addLayout(hdr)

        self.tabs = QtWidgets.QTabWidget()
        root_lay.addWidget(self.tabs, 1)

        self._build_tab_data()
        self._build_tab_queue()
        self._build_tab_monitor()
        self._build_tab_results()
        self._build_tab_inference()

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Hazır — Veri İndirme/Hazırlama veya Deney Kuyruğu sekmesinden başlayabilirsiniz.")

    # ------------------------------------------------------------------
    # Shared QProcess Runner
    # ------------------------------------------------------------------
    def _is_busy(self) -> bool:
        return bool(self.process and self.process.state() != QtCore.QProcess.ProcessState.NotRunning)

    def _launch_queue(self):
        self._stopping_manually = False
        self.total_tasks = len(self.queue)
        self.completed_tasks = 0
        self.pb_queue.setMaximum(max(1, self.total_tasks))
        self.pb_queue.setValue(0)
        self.pb_data.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_eval_only.setEnabled(False)
        self.btn_eval_ckpt.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_data_stop.setEnabled(True)
        self.btn_mon_stop.setEnabled(True)
        self.btn_eval_stop.setVisible(True)
        self._run_next_task()

    def _run_next_task(self):
        if not self.queue:
            self._on_queue_finished()
            return
        task = self.queue.pop(0)
        self.active_task = task
        kind, exp_name = task["kind"], task["exp_name"]
        if kind in ("train", "eval"):
            self.active_ckpt_exp = exp_name

        self.best_val_cf1 = 0.0
        self.best_val_rl = 0.0
        self.pb_step.setValue(0)
        if kind in ("download", "splits"):
            self.pb_data.setValue(0)
        self.kpi_labels["active"].setText(f"[{kind.upper()}] {exp_name}")
        self.kpi_labels["step"].setText("Başlatılıyor...")
        self.status_bar.showMessage(f"Çalışıyor: {kind} → {exp_name}")

        log_path: Path = task["log_path"]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.active_log_fp:
            self.active_log_fp.close()
        self.active_log_fp = open(log_path, "w", encoding="utf-8")

        header_line = f"\n==================== [{kind.upper()}] {exp_name} ====================\n"
        self._append_log(header_line)
        if kind in ("download", "splits"):
            self._append_data_log(header_line)

        self.process = QtCore.QProcess(self)
        self.process.setWorkingDirectory(str(BASE_DIR))
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))
        for k, v in (task.get("extra_env") or {}).items():
            env.insert(str(k), str(v))
        self.process.setProcessEnvironment(env)
        self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._on_proc_output)
        self.process.finished.connect(self._on_proc_finished)
        self.process.start(sys.executable, task["args"])

    def _on_proc_output(self):
        if not self.process:
            return
        raw = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not raw:
            return
        if self.active_log_fp:
            self.active_log_fp.write(raw)
            self.active_log_fp.flush()
        self._append_log(raw)
        kind = (self.active_task or {}).get("kind", "")
        if kind in ("download", "splits"):
            self._append_data_log(raw)

        for line in raw.splitlines():
            m_prog = self._PROGRESS_RX.search(line)
            if m_prog:
                try:
                    done_v, tot_v = int(m_prog.group(1)), max(1, int(m_prog.group(2)))
                    pct = int(min(100, round(100.0 * done_v / tot_v)))
                    self.pb_data.setValue(pct)
                    self.pb_step.setValue(pct)
                    self.kpi_labels["step"].setText(f"{done_v} / {tot_v} (%{pct})")
                except ValueError:
                    pass
            m = self._STEP_RX.search(line)
            if m:
                ep, tot_ep, st, tot_st, loss, ls = m.groups()
                self.kpi_labels["step"].setText(f"Epoch {ep}/{tot_ep} · Adım {st}/{tot_st}")
                self.kpi_labels["loss"].setText(f"Total: {loss} (Ls: {ls})")
                try:
                    pct = int(100 * int(st) / max(1, int(tot_st)))
                    self.pb_step.setValue(pct)
                except ValueError:
                    pass
            m_eval = self._EVAL_RX.search(line)
            if m_eval:
                try:
                    done_v, tot_v = int(m_eval.group(1)), max(1, int(m_eval.group(2)))
                    pct = int(min(100, round(100.0 * done_v / tot_v)))
                    self.pb_step.setValue(pct)
                    self.kpi_labels["step"].setText(f"Değerlendirme: {done_v}/{tot_v} (%{pct})")
                except ValueError:
                    pass
            m_ep = self._EPOCH_RX.search(line)
            if m_ep:
                _, vl, rl, b4, cf1 = m_ep.groups()
                self.best_val_rl = max(self.best_val_rl, float(rl))
                self.best_val_cf1 = max(self.best_val_cf1, float(cf1))
                self.kpi_labels["val"].setText(
                    f"ROUGE-L: {rl}% · B-4: {b4}%\nKlinik-F1: {cf1}% (En İyi: {self.best_val_cf1:.1f}%)"
                )

    def _on_proc_finished(self, exit_code: int, _exit_status):
        if self.active_log_fp:
            self.active_log_fp.close()
            self.active_log_fp = None
        task = self.active_task or {}
        end_line = f"\n[BİTTİ] {task.get('kind', '')} {task.get('exp_name', '')} -> çıkış kodu={exit_code}\n"
        self._append_log(end_line)
        if task.get("kind") in ("download", "splits"):
            self._append_data_log(end_line)
            if exit_code == 0:
                self.pb_data.setValue(100)
        self.completed_tasks += 1
        self.pb_queue.setValue(self.completed_tasks)
        self.pb_step.setValue(100 if exit_code == 0 else self.pb_step.value())
        self._refresh_dataset_status()
        self._refresh_table_statuses()
        self._refresh_results_tab()
        self._refresh_checkpoints_combo()

        if exit_code != 0 and task.get("kind") in ("train", "eval", "download", "splits"):
            self._append_log(f"[UYARI] {task.get('exp_name')} hata ile bitti; kuyruk durduruldu.\n")
            if task.get("kind") in ("download", "splits"):
                self._append_data_log(f"[UYARI] {task.get('exp_name')} hata ile bitti; kuyruk durduruldu.\n")
            self.queue.clear()
        self._run_next_task()

    def _on_queue_finished(self):
        self.active_task = None
        self.btn_start.setEnabled(True)
        self.btn_eval_only.setEnabled(True)
        self.btn_eval_ckpt.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_data_stop.setEnabled(False)
        self.btn_mon_stop.setEnabled(False)
        self.btn_eval_stop.setVisible(False)
        if self._stopping_manually:
            self._stopping_manually = False
            self.kpi_labels["active"].setText("Durduruldu")
            self.status_bar.showMessage("İşlem kullanıcı tarafından durduruldu.")
        else:
            self.kpi_labels["active"].setText("Tamamlandı ✓")
            self.status_bar.showMessage("Tüm kuyruk görevleri tamamlandı! Tablolar ve grafikler Tab 4'te hazır.")
        self._refresh_dataset_status()
        self._refresh_table_statuses()
        self._refresh_results_tab()
        self._refresh_checkpoints_combo()

    def _stop_queue(self):
        self._stopping_manually = True
        self.queue.clear()
        if self.process and self.process.state() != QtCore.QProcess.ProcessState.NotRunning:
            self._append_log("\n[!] Kullanıcı tarafından durduruluyor...\n")
            self._append_data_log("\n[!] Kullanıcı tarafından durduruluyor...\n")
            self.process.terminate()
            if not self.process.waitForFinished(2000):
                self.process.kill()
                self.process.waitForFinished(1000)
        if self.active_log_fp:
            self.active_log_fp.close()
            self.active_log_fp = None
        self.btn_start.setEnabled(True)
        self.btn_eval_only.setEnabled(True)
        self.btn_eval_ckpt.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_data_stop.setEnabled(False)
        self.btn_mon_stop.setEnabled(False)
        self.btn_eval_stop.setVisible(False)
        self.kpi_labels["active"].setText("Durduruldu")
        self.status_bar.showMessage("İşlem kullanıcı tarafından durduruldu.")


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = SCIStudioWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
