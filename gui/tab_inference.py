"""
Tab 5 Mixin: Live Single-Image X-Ray Inference, Embedded 3-Panel Knowledge Graph Activation,
14-Disease Probability Chart, 3-Mode BLEU/ROUGE/METEOR/Clinical-F1 Table, and 300 DPI PNG Export.
"""

from __future__ import annotations

from pathlib import Path
import random
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from gui.experiment_registry import describe_checkpoint, discover_checkpoints
from gui.qt_compat import (
    BASE_DIR,
    Figure,
    FigureCanvasQTAgg,
    Qt,
    QtCore,
    QtGui,
    QtWidgets,
    set_crisp_pixmap,
    style_dark_axes,
)
from gui.workers import InferenceWorker
from vlm_pipeline.vit_ghfe import DEFAULT_DISEASE_NODES, extract_clinical_disease_names


class InferenceTabMixin:
    """Provides Tab 5 ('5. Canlı Röntgen Çıkarım') UI and inference handlers."""

    def _build_tab_inference(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Model:"))
        self.cmb_ckpt = QtWidgets.QComboBox()
        self.cmb_ckpt.setMinimumWidth(260)
        self.cmb_ckpt.setMaximumWidth(400)
        self.cmb_ckpt.currentIndexChanged.connect(self._on_checkpoint_changed)
        b_ref_ckpt = QtWidgets.QPushButton("🔄")
        b_ref_ckpt.setToolTip("Checkpoint listesini yenile")
        b_ref_ckpt.clicked.connect(self._refresh_checkpoints_combo)
        b_browse_ckpt = QtWidgets.QPushButton("📁")
        b_browse_ckpt.setToolTip("Harici bir checkpoint klasörü seç")
        b_browse_ckpt.clicked.connect(self._browse_external_checkpoint)

        b_load = QtWidgets.QPushButton("🖼 Röntgen Yükle")
        b_load.clicked.connect(self._browse_xray)

        b_rand = QtWidgets.QPushButton("🎲 Test Setinden Rastgele Vaka")
        b_rand.clicked.connect(self._load_random_test_case)

        self.btn_eval_ckpt = QtWidgets.QPushButton("📊 Tüm Test Setinde Evaluate Et")
        self.btn_eval_ckpt.clicked.connect(self._open_eval_checkpoint_dialog)

        self.btn_eval_stop = QtWidgets.QPushButton("⏹ Durdur")
        self.btn_eval_stop.setObjectName("btnDanger")
        self.btn_eval_stop.setVisible(False)
        self.btn_eval_stop.clicked.connect(self._stop_queue)

        self.btn_save_case_card = QtWidgets.QPushButton("💾 Kartı PNG Kaydet (300 DPI)")
        self.btn_save_case_card.setObjectName("btnSuccess")
        self.btn_save_case_card.setEnabled(False)
        self.btn_save_case_card.clicked.connect(self._save_live_case_card)

        self.btn_infer = QtWidgets.QPushButton("▶ Rapor Üret (Canlı)")
        self.btn_infer.setObjectName("btnPrimary")
        self.btn_infer.clicked.connect(self._run_live_inference)

        bar.addWidget(self.cmb_ckpt, 1)
        bar.addWidget(b_ref_ckpt)
        bar.addWidget(b_browse_ckpt)
        bar.addWidget(b_load)
        bar.addWidget(b_rand)
        bar.addStretch()
        bar.addWidget(self.btn_eval_ckpt)
        bar.addWidget(self.btn_eval_stop)
        bar.addWidget(self.btn_save_case_card)
        bar.addWidget(self.btn_infer)
        lay.addLayout(bar)

        self.current_img_path: Optional[str] = None
        self.current_gt_text: str = ""
        self.current_study_id: str = ""
        self.last_inference_out: Optional[dict[str, Any]] = None

        v_split = QtWidgets.QSplitter(Qt.Orientation.Vertical)

        # Top Pane: Live 3-Panel Knowledge Graph Activation Canvas
        card_frame = QtWidgets.QFrame()
        card_frame.setStyleSheet("background: #FFFFFF; border: 1px solid #334155; border-radius: 8px;")
        c_lay = QtWidgets.QVBoxLayout(card_frame)
        c_lay.setContentsMargins(4, 4, 4, 4)
        self.card_fig = Figure(figsize=(15.5, 4.9), facecolor="#FFFFFF")
        self.card_canvas = FigureCanvasQTAgg(self.card_fig)
        self.card_canvas.setMinimumHeight(350)
        ax_init = self.card_fig.add_subplot(111)
        ax_init.axis("off")
        ax_init.text(
            0.5, 0.5,
            "1) 'Test Setinden Rastgele Vaka' veya 'Röntgen Yükle' ile görüntü seçin\n"
            "2) '▶ Rapor Üret (Canlı)' butonuna basın — Röntgen, Uzamsal Graf Dikkati ve Aktif Bilgi Grafı burada canlı görünecektir",
            ha="center", va="center", fontsize=11.0, color="#475569",
        )
        c_lay.addWidget(self.card_canvas)
        v_split.addWidget(card_frame)

        # Bottom Pane: Left = 14-disease bar chart | Right = Live Metrics Table + 2x2 Report Grid
        b_split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)

        left_w = QtWidgets.QWidget(); ll = QtWidgets.QVBoxLayout(left_w)
        ll.setContentsMargins(0, 0, 0, 0)
        self.inf_fig = Figure(figsize=(4.4, 3.6), facecolor="#0F172A")
        self.inf_canvas = FigureCanvasQTAgg(self.inf_fig)
        self.ax_probs = self.inf_fig.add_subplot(111)
        style_dark_axes(self.ax_probs, "ViT-GHFE 14-Hastalık Olasılıkları")
        self.lbl_case_info = QtWidgets.QLabel("Vaka: —")
        self.lbl_case_info.setWordWrap(True)
        self.lbl_case_info.setStyleSheet("color: #93C5FD; font-weight: bold; font-size: 9pt;")
        ll.addWidget(self.inf_canvas, 1); ll.addWidget(self.lbl_case_info)
        b_split.addWidget(left_w)

        right_w = QtWidgets.QWidget()
        r_vbox = QtWidgets.QVBoxLayout(right_w)
        r_vbox.setContentsMargins(4, 0, 0, 0)
        r_vbox.setSpacing(6)

        self.lbl_inf_model_hdr = QtWidgets.QLabel("Aktif Model: Seçilmedi (Yukarıdan bir checkpoint seçin)")
        self.lbl_inf_model_hdr.setWordWrap(True)
        self.lbl_inf_model_hdr.setStyleSheet(
            "background-color: #1E293B; border: 1px solid #3B82F6; border-radius: 6px; "
            "padding: 5px 10px; color: #E0F2FE; font-weight: bold; font-size: 9.5pt;"
        )
        r_vbox.addWidget(self.lbl_inf_model_hdr)

        self.tbl_inf_metrics = QtWidgets.QTableWidget(3, 10)
        self.tbl_inf_metrics.setHorizontalHeaderLabels([
            "Çıktı Modu", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4",
            "ROUGE-1", "ROUGE-L", "METEOR", "Klinik-F1", "Kelime",
        ])
        self.tbl_inf_metrics.verticalHeader().setVisible(False)
        self.tbl_inf_metrics.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_inf_metrics.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.tbl_inf_metrics.setAlternatingRowColors(True)
        m_hdr = self.tbl_inf_metrics.horizontalHeader()
        m_hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for col in range(1, 10):
            m_hdr.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        m_hdr.setFixedHeight(26)
        self.tbl_inf_metrics.setFixedHeight(106)
        for r_idx, mode_lbl in enumerate(["Doğrudan Nöral", "Anatomik Düzenlenmiş", "Şablon Baseline"]):
            self.tbl_inf_metrics.setRowHeight(r_idx, 25)
            lbl_it = QtWidgets.QTableWidgetItem(mode_lbl)
            lbl_it.setForeground(QtGui.QColor("#93C5FD"))
            self.tbl_inf_metrics.setItem(r_idx, 0, lbl_it)
            for c_idx in range(1, 10):
                it = QtWidgets.QTableWidgetItem("—")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_inf_metrics.setItem(r_idx, c_idx, it)
        r_vbox.addWidget(self.tbl_inf_metrics)

        r_grid = QtWidgets.QGridLayout()
        r_grid.setContentsMargins(0, 0, 0, 0)
        r_grid.setSpacing(6)
        self.txt_inf_neural = self._make_report_box_grid(r_grid, 0, 0, "1) Doğrudan Nöral Çıktı (neural — Ham BLIP)")
        self.txt_inf_post = self._make_report_box_grid(r_grid, 0, 1, "2) Anatomik Düzenlenmiş Çıktı (neural_postproc)")
        self.txt_inf_tmpl = self._make_report_box_grid(r_grid, 1, 0, "3) Sadece GHFE Olasılık + Şablon (template_only)")
        self.txt_inf_gt = self._make_report_box_grid(r_grid, 1, 1, "4) Gerçek Radyolog Raporu (Ground Truth — Düzenlenebilir)")
        self.txt_inf_gt.setReadOnly(False)
        self.txt_inf_gt.setPlaceholderText("Harici röntgen için gerçek raporu buraya yapıştırırsanız BLEU/ROUGE/METEOR hesaplanır...")
        r_vbox.addLayout(r_grid, 1)

        b_split.addWidget(right_w)
        b_split.setSizes([450, 910])

        v_split.addWidget(b_split)
        v_split.setSizes([420, 360])
        lay.addWidget(v_split, 1)
        self.tabs.addTab(tab, "5. Canlı Röntgen Çıkarım")

    def _make_report_box_grid(self, grid: QtWidgets.QGridLayout, row: int, col: int, title: str) -> QtWidgets.QPlainTextEdit:
        cell = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(cell)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(3)
        lbl = QtWidgets.QLabel(title)
        lbl.setStyleSheet("color: #93C5FD; font-weight: bold;")
        box = QtWidgets.QPlainTextEdit()
        box.setReadOnly(True)
        box.setMinimumHeight(85)
        cl.addWidget(lbl); cl.addWidget(box, 1)
        grid.addWidget(cell, row, col)
        return box

    def _refresh_checkpoints_combo(self):
        prev_data = self.cmb_ckpt.currentData() if self.cmb_ckpt.count() else None
        self.cmb_ckpt.blockSignals(True)
        self.cmb_ckpt.clear()
        for label, path in discover_checkpoints(BASE_DIR):
            info = describe_checkpoint(path)
            self.cmb_ckpt.addItem(f"{label} — {info['architecture']}", str(path))
        if prev_data:
            idx = self.cmb_ckpt.findData(prev_data)
            if idx >= 0:
                self.cmb_ckpt.setCurrentIndex(idx)
        self.cmb_ckpt.blockSignals(False)
        self._on_checkpoint_changed()

    def _on_checkpoint_changed(self):
        ckpt_path = self.cmb_ckpt.currentData()
        if not ckpt_path:
            self.lbl_inf_model_hdr.setText(
                "Aktif Model: Bulunamadı — Önce Sekme 2'den model eğitin veya checkpoint seçin."
            )
            return
        info = describe_checkpoint(ckpt_path)
        self.lbl_inf_model_hdr.setText(
            f"{info['banner_text']}   ·   (Alttaki 3 mod bu tek modelin aşamalarıdır)"
        )

    def _browse_external_checkpoint(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Checkpoint Klasörü Seç", str(BASE_DIR))
        if not d:
            return
        p = Path(d)
        if not ((p / "model.safetensors").exists() or (p / "config.json").exists()):
            cand = p / "best_teacher"
            if (cand / "model.safetensors").exists() or (cand / "config.json").exists():
                p = cand
            else:
                QtWidgets.QMessageBox.warning(
                    self, "Geçersiz Checkpoint",
                    f"Seçilen klasörde model.safetensors veya config.json bulunamadı:\n{p}",
                )
                return
        info = describe_checkpoint(p)
        existing_idx = self.cmb_ckpt.findData(str(p))
        if existing_idx >= 0:
            self.cmb_ckpt.setCurrentIndex(existing_idx)
        else:
            self.cmb_ckpt.addItem(f"{info['short_name']} — {info['architecture']}", str(p))
            self.cmb_ckpt.setCurrentIndex(self.cmb_ckpt.count() - 1)

    def _open_eval_checkpoint_dialog(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir eğitim veya değerlendirme görevi var.")
            return
        ckpt_path = self.cmb_ckpt.currentData()
        if not ckpt_path:
            QtWidgets.QMessageBox.warning(self, "Model Yok", "Lütfen önce bir checkpoint seçin.")
            return

        p_ckpt = Path(ckpt_path)
        parent_folder = p_ckpt.parent.parent.name
        exp_name_default = p_ckpt.parent.name or "custom_eval"
        if parent_folder == "checkpoints_sci":
            default_out = "outputs/sci_experiments"
        elif parent_folder == "checkpoints_sci_iu":
            default_out = "outputs/sci_experiments_iu"
        else:
            default_out = "outputs/custom_evals"
        default_splits = self.ed_splits.text().strip() or "data/splits_mimic_sci"
        info = describe_checkpoint(ckpt_path)

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Seçili Modeli Test Setinde Değerlendir (Evaluate)")
        dlg.resize(680, 340)
        dlay = QtWidgets.QVBoxLayout(dlg)

        hdr = QtWidgets.QLabel(info["banner_text"])
        hdr.setWordWrap(True)
        hdr.setStyleSheet(
            "background-color: #1E293B; border: 1px solid #3B82F6; border-radius: 6px; "
            "padding: 6px 10px; color: #E0F2FE; font-weight: bold;"
        )
        dlay.addWidget(hdr)

        form = QtWidgets.QGridLayout()
        ed_splits = QtWidgets.QLineEdit(default_splits)
        btn_sp = QtWidgets.QPushButton("Gözat...")
        btn_sp.clicked.connect(lambda: (
            (d := QtWidgets.QFileDialog.getExistingDirectory(dlg, "Splits Klasörü Seç", str(BASE_DIR / "data")))
            and ed_splits.setText(d)
        ))
        ed_out = QtWidgets.QLineEdit(default_out)
        btn_out = QtWidgets.QPushButton("Gözat...")
        btn_out.clicked.connect(lambda: (
            (d := QtWidgets.QFileDialog.getExistingDirectory(dlg, "Çıktı Klasörü Seç", str(BASE_DIR / "outputs")))
            and ed_out.setText(d)
        ))
        ed_exp = QtWidgets.QLineEdit(exp_name_default)
        sp_max = QtWidgets.QSpinBox()
        sp_max.setRange(0, 50000)
        sp_max.setValue(0)
        sp_max.setSpecialValueText("0 (Tüm Test Seti)")

        chk_cards = QtWidgets.QCheckBox("Her test görüntüsü için Graf Kartı kaydet (case_cards/)")
        chk_cards.setChecked(True)
        cmb_dpi = QtWidgets.QComboBox()
        cmb_dpi.addItem("150 DPI (Hızlı)", "150")
        cmb_dpi.addItem("300 DPI (Baskı)", "300")

        form.addWidget(QtWidgets.QLabel("Splits Klasörü (test.csv):"), 0, 0); form.addWidget(ed_splits, 0, 1); form.addWidget(btn_sp, 0, 2)
        form.addWidget(QtWidgets.QLabel("Çıktı Klasörü:"), 1, 0); form.addWidget(ed_out, 1, 1); form.addWidget(btn_out, 1, 2)
        form.addWidget(QtWidgets.QLabel("Değerlendirme Adı:"), 2, 0); form.addWidget(ed_exp, 2, 1, 1, 2)
        form.addWidget(QtWidgets.QLabel("Maksimum Örnek:"), 3, 0); form.addWidget(sp_max, 3, 1, 1, 2)
        form.addWidget(chk_cards, 4, 0, 1, 2); form.addWidget(cmb_dpi, 4, 2)
        dlay.addLayout(form)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch()
        b_cancel = QtWidgets.QPushButton("İptal"); b_cancel.clicked.connect(dlg.reject)
        b_go = QtWidgets.QPushButton("▶ Değerlendirmeyi Başlat"); b_go.setObjectName("btnPrimary"); b_go.clicked.connect(dlg.accept)
        btns.addWidget(b_cancel); btns.addWidget(b_go)
        dlay.addLayout(btns)

        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        splits_dir = ed_splits.text().strip() or default_splits
        out_dir_str = ed_out.text().strip() or default_out
        exp_name = re.sub(r"[^A-Za-z0-9._-]+", "_", ed_exp.text().strip()).strip("_") or exp_name_default

        e_args = [
            "-u", "scripts/evaluate_experiment_suite.py",
            "--checkpoint", str(ckpt_path),
            "--splits_dir", splits_dir,
            "--output_dir", out_dir_str,
            "--exp_name", exp_name,
        ]
        if chk_cards.isChecked():
            e_args.extend(["--case_cards_dpi", str(cmb_dpi.currentData() or "150")])
        else:
            e_args.append("--no_case_cards")
        if sp_max.value() > 0:
            e_args.extend(["--max_samples", str(sp_max.value())])

        (BASE_DIR / "logs_sci").mkdir(parents=True, exist_ok=True)
        queue: list[dict[str, Any]] = [{
            "kind": "eval",
            "exp_name": exp_name,
            "args": e_args,
            "log_path": BASE_DIR / "logs_sci" / f"{exp_name}_eval.log",
        }]
        _, active_out = self._io_roots()
        out_p = Path(out_dir_str) if Path(out_dir_str).is_absolute() else (BASE_DIR / out_dir_str)
        if out_p.resolve() == active_out.resolve():
            queue.append({
                "kind": "aggregate",
                "exp_name": "Tablo Derleme",
                "args": ["-u", "scripts/aggregate_sci_results.py", "--input_dir", str(out_p)],
                "log_path": BASE_DIR / "logs_sci" / "aggregate.log",
            })

        self.queue = queue
        self.tabs.setCurrentIndex(2)  # Jump directly to Real-Time Monitor
        self._launch_queue()

    def _browse_xray(self):
        fp, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Göğüs Röntgeni Seç", str(BASE_DIR / "data" / "mimic" / "resized_images" / "256"),
            "Images (*.jpg *.jpeg *.png)"
        )
        if fp:
            self._set_inference_image(fp, gt_text="", study_id=Path(fp).stem)

    def _load_random_test_case(self):
        splits_dir = Path(self.ed_splits.text().strip() or "data/splits_mimic_sci")
        if not splits_dir.is_absolute():
            splits_dir = BASE_DIR / splits_dir
        test_csv = splits_dir / "test.csv"
        if not test_csv.exists():
            test_csv = BASE_DIR / "data" / "splits_mimic_frontal" / "test.csv"
        if not test_csv.exists():
            QtWidgets.QMessageBox.warning(self, "Bulunamadı", "test.csv dosyası bulunamadı.")
            return
        df = pd.read_csv(test_csv)
        row = df.sample(1, random_state=random.randint(0, 999999)).iloc[0]
        from vlm_pipeline.report_generator import resolve_image_path
        img_p = resolve_image_path(row["image_path"], BASE_DIR)
        self._set_inference_image(str(img_p), gt_text=str(row.get("target_report", "")), study_id=str(row.get("study_id", "")))

    def _reset_inf_metrics_table(self, note: str = "—"):
        for r in range(3):
            for c in range(1, 10):
                it = self.tbl_inf_metrics.item(r, c)
                if it:
                    it.setText(note if (r == 0 and c == 1 and note != "—") else "—")
                    it.setForeground(QtGui.QColor("#E2E8F0"))
                    f = it.font(); f.setBold(False); it.setFont(f)

    def _populate_inf_metrics_table(self, gt_text: str, out: dict[str, Any]) -> dict[str, Optional[dict[str, Any]]]:
        from vlm_pipeline.case_activation_viz import compute_single_case_metrics
        gt_clean = str(gt_text or "").strip()
        if not gt_clean:
            self._reset_inf_metrics_table(note="GT yok")
            return {"neural": None, "neural_postproc": None, "template_only": None}

        modes = [
            ("neural", str(out.get("raw_neural") or "")),
            ("neural_postproc", str(out.get("postproc") or "")),
            ("template_only", str(out.get("template_only") or "")),
        ]
        results: dict[str, Optional[dict[str, Any]]] = {}
        keys = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_1", "rouge_l", "meteor", "clinical_f1", "pred_words"]

        for r_idx, (m_key, pred_txt) in enumerate(modes):
            m = compute_single_case_metrics(gt_clean, pred_txt) if pred_txt else None
            results[m_key] = m
            for c_off, k in enumerate(keys):
                it = self.tbl_inf_metrics.item(r_idx, 1 + c_off)
                if not it:
                    continue
                if m is None:
                    it.setText("—")
                elif k == "pred_words":
                    it.setText(f"{m['pred_words']}/{m['gt_words']}")
                else:
                    it.setText(f"{m[k]:.2f}")
                it.setForeground(QtGui.QColor("#E2E8F0"))
                f = it.font(); f.setBold(False); it.setFont(f)

        for c_off, k in enumerate(keys[:-1]):
            vals = [
                (r_idx, results[m_key][k])
                for r_idx, (m_key, _) in enumerate(modes)
                if results[m_key] is not None
            ]
            if not vals:
                continue
            best_v = max(v for _, v in vals)
            if best_v <= 0:
                continue
            for r_idx, v in vals:
                if abs(v - best_v) < 1e-6:
                    it = self.tbl_inf_metrics.item(r_idx, 1 + c_off)
                    if it:
                        it.setForeground(QtGui.QColor("#34D399"))
                        f = it.font(); f.setBold(True); it.setFont(f)
        return results

    def _set_inference_image(self, img_path: str, gt_text: str, study_id: str):
        self.current_img_path = img_path
        self.current_gt_text = gt_text
        self.current_study_id = study_id
        self.btn_save_case_card.setEnabled(False)
        self._reset_inf_metrics_table()
        try:
            from vlm_pipeline.case_activation_viz import draw_case_preview_placeholder, format_display_study_id
            draw_case_preview_placeholder(self.card_fig, img_path, study_id, gt_report=gt_text)
            self.card_canvas.draw_idle()
            short_sid = format_display_study_id(study_id)
        except Exception:
            short_sid = study_id
        gt_lbl = sorted(extract_clinical_disease_names(gt_text)) if gt_text else []
        self.lbl_case_info.setText(f"Vaka: {short_sid} | GT Etiketler: {gt_lbl}")
        self.txt_inf_gt.setPlainText(gt_text or "")

    def _run_live_inference(self):
        if not self.current_img_path:
            self._load_random_test_case()
            if not self.current_img_path:
                return
        if self.cmb_ckpt.count() == 0:
            QtWidgets.QMessageBox.warning(self, "Model Yok", "Yüklü bir checkpoint bulunamadı.")
            return
        ckpt_dir = self.cmb_ckpt.currentData()
        live_gt = self.txt_inf_gt.toPlainText().strip()
        if live_gt:
            self.current_gt_text = live_gt
        self.btn_infer.setEnabled(False)
        self.btn_infer.setText("⏳ Çıkarım yapılıyor...")
        self.status_bar.showMessage(f"Canlı çıkarım çalışıyor: {ckpt_dir}")

        self.inf_worker = InferenceWorker(ckpt_dir, self.current_img_path, self.current_gt_text, self.current_study_id)
        self.inf_worker.finished_sig.connect(self._on_inference_done)
        self.inf_worker.error_sig.connect(self._on_inference_error)
        self.inf_worker.start()

    def _on_inference_done(self, out: dict[str, Any]):
        self.btn_infer.setEnabled(True)
        self.btn_infer.setText("▶ Rapor Üret (Canlı)")
        self.status_bar.showMessage(f"Çıkarım tamamlandı ({out.get('elapsed_s', 0)}s)")
        self.last_inference_out = out
        self.btn_save_case_card.setEnabled(bool(out.get("disease_probs")))

        self.txt_inf_neural.setPlainText(out.get("raw_neural", ""))
        self.txt_inf_post.setPlainText(out.get("postproc", ""))
        self.txt_inf_tmpl.setPlainText(out.get("template_only") or "(Bu modelde ViT-GHFE yok — şablon üretilmedi)")
        gt_str = str(out.get("gt_text") or self.txt_inf_gt.toPlainText() or "").strip()
        out["gt_text"] = gt_str
        out["metrics_by_mode"] = self._populate_inf_metrics_table(gt_str, out)

        try:
            from vlm_pipeline.case_activation_viz import draw_case_activation_figure, format_display_study_id
            sid = str(out.get("study_id") or Path(out.get("img_path", "xray")).stem)
            img_in = out.get("image_pil") or out.get("img_path")
            ghfe_adj = None
            if InferenceWorker._cached_gen is not None and getattr(InferenceWorker._cached_gen, "ghfe", None) is not None:
                ghfe = InferenceWorker._cached_gen.ghfe
                if hasattr(ghfe, "raw_adjacency"):
                    ghfe_adj = ghfe.raw_adjacency.detach().cpu().numpy()
            draw_case_activation_figure(
                fig=self.card_fig,
                image=img_in,
                probs=out.get("disease_probs"),
                attn_grid=out.get("attention_map"),
                study_id=sid,
                gt_report=gt_str,
                adjacency=ghfe_adj,
                show_suptitle=False,
                compact=True,
            )
            self.card_canvas.draw_idle()
            gt_lbl = sorted(extract_clinical_disease_names(gt_str)) if gt_str else []
            self.lbl_case_info.setText(f"Vaka: {format_display_study_id(sid)} | GT: {gt_lbl}")
        except Exception as exc:
            self.status_bar.showMessage(f"Grafik çizim uyarısı: {exc}")

        probs = out.get("disease_probs")
        self.ax_probs.clear()
        style_dark_axes(self.ax_probs, "ViT-GHFE 14-Hastalık Olasılıkları")
        if probs is not None and len(probs) == 14:
            idx = np.argsort(probs)
            names = [DEFAULT_DISEASE_NODES[i] for i in idx]
            vals = [probs[i] for i in idx]
            cols = ["#EF4444" if v >= 0.50 else ("#F59E0B" if v >= 0.30 else "#475569") for v in vals]
            self.ax_probs.barh(range(14), vals, color=cols)
            self.ax_probs.set_yticks(range(14))
            self.ax_probs.set_yticklabels(names, color="#E2E8F0", fontsize=7.8)
            self.ax_probs.set_xlim(0, 1.06)
            self.ax_probs.axvline(0.5, color="#94A3B8", ls="--", lw=1)
            for i, v in enumerate(vals):
                self.ax_probs.text(v + 0.02, i, f"{v:.2f}", va="center", color="#F8FAFC", fontsize=7.4)
        else:
            self.ax_probs.text(
                0.5, 0.5, "Bu checkpoint'te ViT-GHFE\nsınıflandırıcı başlığı yok.",
                ha="center", va="center", color="#94A3B8", transform=self.ax_probs.transAxes,
            )
        self.inf_fig.tight_layout()
        self.inf_canvas.draw_idle()

    def _on_inference_error(self, msg: str):
        self.btn_infer.setEnabled(True)
        self.btn_infer.setText("▶ Rapor Üret (Canlı)")
        QtWidgets.QMessageBox.critical(self, "Çıkarım Hatası", msg)

    def _save_live_case_card(self):
        out = self.last_inference_out
        if not out or not out.get("disease_probs"):
            QtWidgets.QMessageBox.information(self, "Bilgi Grafı Yok", "Önce ViT-GHFE içeren bir modelle rapor üretin.")
            return

        _, out_root = self._io_roots()
        live_dir = out_root / "live_case_cards"
        live_dir.mkdir(parents=True, exist_ok=True)
        sid = str(out.get("study_id") or Path(out.get("img_path", "xray")).stem)
        safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", sid).strip("_") or "case"
        card_path = live_dir / f"{safe_sid}_kg_card.png"

        try:
            from vlm_pipeline.case_activation_viz import render_single_case_card

            img_in = out.get("image_pil") or out.get("img_path")
            ghfe_adj = None
            if InferenceWorker._cached_gen is not None and getattr(InferenceWorker._cached_gen, "ghfe", None) is not None:
                ghfe = InferenceWorker._cached_gen.ghfe
                if hasattr(ghfe, "raw_adjacency"):
                    ghfe_adj = ghfe.raw_adjacency.detach().cpu().numpy()

            render_single_case_card(
                image=img_in,
                probs=out["disease_probs"],
                attn_grid=out.get("attention_map"),
                out_path=card_path,
                study_id=sid,
                gt_report=str(out.get("gt_text") or ""),
                adjacency=ghfe_adj,
                dpi=300,
                pred_report=str(out.get("raw_neural") or ""),
                metrics_label="Doğrudan Nöral",
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Kart Oluşturma Hatası", f"{type(exc).__name__}: {exc}")
            return

        self._refresh_results_tab()
        self.status_bar.showMessage(f"Vaka Graf Kartı kaydedildi: {card_path}")

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Vaka Bilgi Grafı Kartı — {sid}")
        dlg.resize(1240, 520)
        dlay = QtWidgets.QVBoxLayout(dlg)
        lbl_path = QtWidgets.QLabel(f"Kaydedildi (300 DPI): {card_path}")
        lbl_path.setStyleSheet("color: #6EE7B7; font-weight: bold;")
        lbl_img = QtWidgets.QLabel()
        lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pix = QtGui.QPixmap(str(card_path))
        set_crisp_pixmap(lbl_img, pix, QtCore.QSize(1200, 420))
        btn_ok = QtWidgets.QPushButton("Kapat"); btn_ok.clicked.connect(dlg.accept)
        dlay.addWidget(lbl_path); dlay.addWidget(lbl_img, 1); dlay.addWidget(btn_ok, alignment=Qt.AlignmentFlag.AlignRight)
        dlg.exec()
