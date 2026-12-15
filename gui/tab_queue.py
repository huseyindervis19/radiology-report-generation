"""
Tab 2 Mixin: Experiment Queue, Dataset Preset Switching, Hyperparameters,
and Training/Evaluation Task Queuing (16 unique SCI/SCIE experiments).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gui.experiment_registry import (
    DATASET_PRESETS,
    EXP_BY_NAME,
    PRESET_GROUPS,
    SCI_EXPERIMENTS,
    get_experiment_status,
)
from gui.qt_compat import BASE_DIR, Qt, QtGui, QtWidgets


class QueueTabMixin:
    """Provides Tab 2 ('2. Deney Kuyruğu & Eğitim') UI and queue builder."""

    def _build_tab_queue(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setSpacing(8)

        # Config group
        cfg_box = QtWidgets.QGroupBox("Ortak Veri Bölütü ve Eğitim Parametreleri")
        cfg_grid = QtWidgets.QGridLayout(cfg_box)

        self.cmb_dataset = QtWidgets.QComboBox()
        self.cmb_dataset.addItem(DATASET_PRESETS["mimic"]["title"], "mimic")
        self.cmb_dataset.addItem(DATASET_PRESETS["iu_xray"]["title"], "iu_xray")
        self.cmb_dataset.addItem("Özel Splits Klasörü", "custom")
        self.cmb_dataset.currentIndexChanged.connect(self._on_dataset_combo_changed)

        self.ed_splits = QtWidgets.QLineEdit("data/splits_mimic_sci")
        btn_browse_splits = QtWidgets.QPushButton("Gözat...")
        btn_browse_splits.clicked.connect(self._browse_splits)
        btn_prep_splits = QtWidgets.QPushButton("Split Hazırla (Offline)")
        btn_prep_splits.clicked.connect(self._run_prepare_splits)

        self.sp_epochs = QtWidgets.QSpinBox(); self.sp_epochs.setRange(1, 50); self.sp_epochs.setValue(6)
        self.sp_bs = QtWidgets.QSpinBox(); self.sp_bs.setRange(1, 64); self.sp_bs.setValue(self.hw["default_batch_size"])
        self.sp_ga = QtWidgets.QSpinBox(); self.sp_ga.setRange(1, 32); self.sp_ga.setValue(self.hw["default_grad_accum"])
        self.ed_lr = QtWidgets.QLineEdit("3e-5")
        self.chk_amp = QtWidgets.QCheckBox("CUDA AMP (BF16/FP16)")
        self.chk_amp.setChecked(bool(self.hw["default_amp"]))
        self.chk_force = QtWidgets.QCheckBox("Mevcutları Yeniden Eğit (--force)")
        self.chk_smoke = QtWidgets.QCheckBox("Smoke Test (2 Batch Hızlı Kontrol)")
        self.chk_smoke.stateChanged.connect(lambda: (self._refresh_table_statuses(), self._refresh_results_tab()))

        cfg_grid.addWidget(QtWidgets.QLabel("Veri Seti:"), 0, 0)
        cfg_grid.addWidget(self.cmb_dataset, 0, 1, 1, 2)
        cfg_grid.addWidget(QtWidgets.QLabel("Splits Klasörü:"), 0, 3)
        cfg_grid.addWidget(self.ed_splits, 0, 4)
        sp_btns = QtWidgets.QHBoxLayout()
        sp_btns.addWidget(btn_browse_splits); sp_btns.addWidget(btn_prep_splits)
        cfg_grid.addLayout(sp_btns, 0, 5)

        cfg_grid.addWidget(QtWidgets.QLabel("Epoch:"), 1, 0)
        cfg_grid.addWidget(self.sp_epochs, 1, 1)
        cfg_grid.addWidget(QtWidgets.QLabel("Batch Size:"), 1, 2)
        cfg_grid.addWidget(self.sp_bs, 1, 3)
        cfg_grid.addWidget(QtWidgets.QLabel("Grad Accum:"), 1, 4)
        cfg_grid.addWidget(self.sp_ga, 1, 5)

        cfg_grid.addWidget(QtWidgets.QLabel("Learning Rate:"), 2, 0)
        cfg_grid.addWidget(self.ed_lr, 2, 1)
        cfg_grid.addWidget(self.chk_amp, 2, 2, 1, 2)
        cfg_grid.addWidget(self.chk_force, 2, 4)
        cfg_grid.addWidget(self.chk_smoke, 2, 5)

        self.chk_case_cards = QtWidgets.QCheckBox("Her Görüntü İçin Graf Kartı Kaydet (case_cards/)")
        self.chk_case_cards.setChecked(True)
        self.cmb_card_dpi = QtWidgets.QComboBox()
        self.cmb_card_dpi.addItem("150 DPI (Hızlı)", "150")
        self.cmb_card_dpi.addItem("300 DPI (Baskı)", "300")
        cfg_grid.addWidget(self.chk_case_cards, 3, 0, 1, 3)
        cfg_grid.addWidget(QtWidgets.QLabel("Kart Kalitesi:"), 3, 3)
        cfg_grid.addWidget(self.cmb_card_dpi, 3, 4, 1, 2)

        self.sp_label_pct = QtWidgets.QSpinBox()
        self.sp_label_pct.setRange(5, 100)
        self.sp_label_pct.setSingleStep(5)
        self.sp_label_pct.setSuffix("%")
        self.sp_label_pct.setValue(25)
        self.sp_label_pct.valueChanged.connect(self._on_global_label_pct_changed)

        self.cmb_label_scope = QtWidgets.QComboBox()
        self.cmb_label_scope.addItem("Ablasyon & Bilgi Grafı", "abl_kg")
        self.cmb_label_scope.addItem("Tüm 16 Deneye Uygula", "all")
        self.cmb_label_scope.addItem("Satır Bazlı (Tablodan)", "custom")
        self.cmb_label_scope.currentIndexChanged.connect(self._on_global_label_pct_changed)

        btn_reset_pct = QtWidgets.QPushButton("↺ Varsayılan")
        btn_reset_pct.clicked.connect(self._reset_label_fractions)

        cfg_grid.addWidget(QtWidgets.QLabel("Etiket Oranı (%):"), 4, 0)
        cfg_grid.addWidget(self.sp_label_pct, 4, 1)
        cfg_grid.addWidget(QtWidgets.QLabel("Kapsam:"), 4, 2)
        cfg_grid.addWidget(self.cmb_label_scope, 4, 3, 1, 2)
        cfg_grid.addWidget(btn_reset_pct, 4, 5)
        lay.addWidget(cfg_box)

        # Preset selection bar
        pre_lay = QtWidgets.QHBoxLayout()
        pre_lay.addWidget(QtWidgets.QLabel("Hızlı Seçim:"))
        for lbl, key in [
            ("Tüm 16 Deney", "all"),
            ("Sadece Pilot (Ana Model)", "pilot"),
            ("Madde 2 (Ablasyon)", "ablation"),
            ("Madde 3 (Etiket Oranları)", "fractions"),
            ("Madde 8 (Bilgi Grafı)", "kg"),
        ]:
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(lambda _=False, k=key: self._apply_preset(k))
            pre_lay.addWidget(b)
        b_none = QtWidgets.QPushButton("Seçimi Temizle")
        b_none.clicked.connect(lambda: self._set_all_checked(False))
        pre_lay.addWidget(b_none)
        pre_lay.addStretch()
        lay.addLayout(pre_lay)

        # Experiment Table
        self.tbl_exps = QtWidgets.QTableWidget(len(SCI_EXPERIMENTS), 9)
        self.tbl_exps.setHorizontalHeaderLabels([
            "Seç", "Deney ID", "Grup", "Açıklama", "Bilgi Grafı", "Öğrenme", "Etiket", "Boost", "Durum"
        ])
        self.tbl_exps.setAlternatingRowColors(True)
        self.tbl_exps.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_exps.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        hdr = self.tbl_exps.horizontalHeader()
        hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for col in [0, 4, 5, 7, 8]:
            hdr.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QtWidgets.QHeaderView.ResizeMode.Fixed)
        self.tbl_exps.setColumnWidth(1, 170)
        self.tbl_exps.setColumnWidth(2, 115)
        self.tbl_exps.setColumnWidth(6, 86)
        self.tbl_exps.verticalHeader().setDefaultSectionSize(32)

        self.row_label_spins: dict[str, QtWidgets.QSpinBox] = {}
        for r, spec in enumerate(SCI_EXPERIMENTS):
            chk_item = QtWidgets.QTableWidgetItem()
            chk_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk_item.setCheckState(Qt.CheckState.Checked if spec.exp_name == "abl5_full_pathloss" else Qt.CheckState.Unchecked)
            self.tbl_exps.setItem(r, 0, chk_item)
            self.tbl_exps.setItem(r, 1, QtWidgets.QTableWidgetItem(spec.exp_name))
            self.tbl_exps.setItem(r, 2, QtWidgets.QTableWidgetItem(spec.group))
            self.tbl_exps.setItem(r, 3, QtWidgets.QTableWidgetItem(spec.label))
            self.tbl_exps.setItem(r, 4, QtWidgets.QTableWidgetItem(spec.graph_desc))
            self.tbl_exps.setItem(r, 5, QtWidgets.QTableWidgetItem(spec.learning_desc))

            default_pct = int(spec.labeled_pct.replace("%", "").strip())
            sp = QtWidgets.QSpinBox()
            sp.setRange(5, 100)
            sp.setSingleStep(5)
            sp.setSuffix("%")
            sp.setValue(default_pct)
            sp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sp.setFixedWidth(78)
            sp.setStyleSheet(
                "QSpinBox { background-color: #162235; border: 1px solid #334155; padding: 2px 4px; }"
            )
            sp.valueChanged.connect(self._on_row_label_pct_edited)
            self.tbl_exps.setCellWidget(r, 6, sp)
            self.row_label_spins[spec.exp_name] = sp

            self.tbl_exps.setItem(r, 7, QtWidgets.QTableWidgetItem(spec.path_boost))
            st_item = QtWidgets.QTableWidgetItem("Bekliyor")
            st_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.tbl_exps.setItem(r, 8, st_item)

        lay.addWidget(self.tbl_exps, 1)

        # Action bar
        act_lay = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("▶ Seçilenleri Başlat (Eğit + Test + Tablo && Grafik)")
        self.btn_start.setObjectName("btnPrimary")
        self.btn_start.clicked.connect(lambda: self._start_selected(eval_only=False))

        self.btn_eval_only = QtWidgets.QPushButton("📊 Sadece Seçilenleri Test Et")
        self.btn_eval_only.setObjectName("btnSuccess")
        self.btn_eval_only.clicked.connect(lambda: self._start_selected(eval_only=True))

        self.btn_stop = QtWidgets.QPushButton("⏹ Durdur")
        self.btn_stop.setObjectName("btnDanger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_queue)

        btn_refresh = QtWidgets.QPushButton("🔄 Durumu Yenile")
        btn_refresh.clicked.connect(self._refresh_table_statuses)

        act_lay.addWidget(self.btn_start)
        act_lay.addWidget(self.btn_eval_only)
        act_lay.addWidget(self.btn_stop)
        act_lay.addStretch()
        act_lay.addWidget(btn_refresh)
        lay.addLayout(act_lay)

        self.tabs.addTab(tab, "2. Deney Kuyruğu && Eğitim")

    def _on_global_label_pct_changed(self):
        scope = self.cmb_label_scope.currentData()
        if scope == "custom":
            return
        pct = self.sp_label_pct.value()
        for spec in SCI_EXPERIMENTS:
            if scope == "all" or (scope == "abl_kg" and spec.group in ("Ablasyon", "Bilgi Grafı")):
                sp = self.row_label_spins.get(spec.exp_name)
                if sp is not None:
                    sp.blockSignals(True)
                    sp.setValue(pct)
                    sp.blockSignals(False)

    def _on_row_label_pct_edited(self):
        idx = self.cmb_label_scope.findData("custom")
        if idx >= 0 and self.cmb_label_scope.currentData() != "custom":
            self.cmb_label_scope.blockSignals(True)
            self.cmb_label_scope.setCurrentIndex(idx)
            self.cmb_label_scope.blockSignals(False)

    def _reset_label_fractions(self):
        self.sp_label_pct.blockSignals(True)
        self.sp_label_pct.setValue(25)
        self.sp_label_pct.blockSignals(False)
        idx = self.cmb_label_scope.findData("abl_kg")
        if idx >= 0:
            self.cmb_label_scope.blockSignals(True)
            self.cmb_label_scope.setCurrentIndex(idx)
            self.cmb_label_scope.blockSignals(False)
        for spec in SCI_EXPERIMENTS:
            sp = self.row_label_spins.get(spec.exp_name)
            if sp is not None:
                default_pct = int(spec.labeled_pct.replace("%", "").strip())
                sp.blockSignals(True)
                sp.setValue(default_pct)
                sp.blockSignals(False)

    def _get_row_labeled_fraction(self, exp_name: str) -> float:
        sp = self.row_label_spins.get(exp_name)
        if sp is not None:
            return round(sp.value() / 100.0, 2)
        return 0.25

    @staticmethod
    def _override_cli_arg(args: list[str], flag: str, value: str) -> list[str]:
        out = list(args)
        if flag in out:
            i = out.index(flag)
            if i + 1 < len(out):
                out[i + 1] = value
                return out
        out.extend([flag, value])
        return out

    def _on_dataset_combo_changed(self):
        key = self.cmb_dataset.currentData()
        if key in DATASET_PRESETS:
            self.active_dataset = key
            self.ed_splits.blockSignals(True)
            self.ed_splits.setText(DATASET_PRESETS[key]["splits_dir"])
            self.ed_splits.blockSignals(False)
        else:
            self.active_dataset = "custom"
        self._refresh_table_statuses()
        self._refresh_results_tab()
        self._refresh_checkpoints_combo()

    def _io_roots(self) -> tuple[Path, Path]:
        if self.active_dataset in DATASET_PRESETS:
            preset = DATASET_PRESETS[self.active_dataset]
            ckpt_name = preset["ckpt_dir"]
            out_rel = preset["out_dir"]
        else:
            ckpt_name = "checkpoints_sci_custom"
            out_rel = "outputs/sci_custom"
        if self.chk_smoke.isChecked():
            return BASE_DIR / f"{ckpt_name}_smoke", BASE_DIR / f"{out_rel}_smoke"
        return BASE_DIR / ckpt_name, BASE_DIR / out_rel

    def _browse_splits(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Splits Klasörü Seç", str(BASE_DIR / "data"))
        if d:
            self.ed_splits.setText(d)
            idx = self.cmb_dataset.findData("custom")
            if idx >= 0:
                self.cmb_dataset.setCurrentIndex(idx)
            self._refresh_table_statuses()

    def _set_all_checked(self, checked: bool):
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.tbl_exps.rowCount()):
            self.tbl_exps.item(r, 0).setCheckState(state)

    def _apply_preset(self, preset_key: str):
        names = set(PRESET_GROUPS.get(preset_key, []))
        for r in range(self.tbl_exps.rowCount()):
            name = self.tbl_exps.item(r, 1).text()
            self.tbl_exps.item(r, 0).setCheckState(Qt.CheckState.Checked if name in names else Qt.CheckState.Unchecked)

    def _refresh_table_statuses(self):
        ckpt_root, out_root = self._io_roots()
        for r in range(self.tbl_exps.rowCount()):
            name = self.tbl_exps.item(r, 1).text()
            st_txt, hex_c = get_experiment_status(name, ckpt_root, out_root)
            item = self.tbl_exps.item(r, 8)
            item.setText(st_txt)
            item.setForeground(QtGui.QColor(hex_c))

    def _selected_experiments(self) -> list[str]:
        sel = []
        for r in range(self.tbl_exps.rowCount()):
            if self.tbl_exps.item(r, 0).checkState() == Qt.CheckState.Checked:
                sel.append(self.tbl_exps.item(r, 1).text())
        return sel

    def _run_prepare_splits(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        splits_dir = self.ed_splits.text().strip() or "data/splits_mimic_sci"
        is_iu = self.active_dataset == "iu_xray" or ("iu" in splits_dir.lower() and "mimic" not in splits_dir.lower())
        if is_iu:
            self.queue = [{
                "kind": "splits", "exp_name": "prepare_iu_sci_splits",
                "args": ["-u", "scripts/prepare_iu_sci_splits.py", "--output_dir", splits_dir],
                "log_path": BASE_DIR / "logs_sci" / "prepare_iu_splits.log",
            }]
        else:
            self.queue = [{
                "kind": "splits", "exp_name": "prepare_sci_splits",
                "args": ["-u", "scripts/prepare_sci_splits.py", "--output_dir", splits_dir],
                "log_path": BASE_DIR / "logs_sci" / "prepare_splits.log",
            }]
        self._launch_queue()

    def _start_selected(self, eval_only: bool = False):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Zaten çalışan bir görev var.")
            return
        selected = self._selected_experiments()
        if not selected:
            QtWidgets.QMessageBox.information(self, "Seçim Yok", "Lütfen en az bir deney seçin.")
            return

        ckpt_root, out_root = self._io_roots()
        ckpt_root.mkdir(parents=True, exist_ok=True)
        out_root.mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "logs_sci").mkdir(parents=True, exist_ok=True)

        splits_dir = self.ed_splits.text().strip() or "data/splits_mimic_sci"
        smoke = self.chk_smoke.isChecked()
        force = self.chk_force.isChecked()
        epochs = "1" if smoke else str(self.sp_epochs.value())
        bs = "2" if smoke else str(self.sp_bs.value())
        ga = "1" if smoke else str(self.sp_ga.value())
        lr = self.ed_lr.text().strip() or "3e-5"

        queue: list[dict[str, Any]] = []
        splits_p = Path(splits_dir) if Path(splits_dir).is_absolute() else (BASE_DIR / splits_dir)
        if not (splits_p / "train.csv").exists():
            is_iu = self.active_dataset == "iu_xray" or ("iu" in splits_dir.lower() and "mimic" not in splits_dir.lower())
            split_script = "scripts/prepare_iu_sci_splits.py" if is_iu else "scripts/prepare_sci_splits.py"
            queue.append({
                "kind": "splits", "exp_name": "Split Oluşturma",
                "args": ["-u", split_script, "--output_dir", splits_dir],
                "log_path": BASE_DIR / "logs_sci" / "prepare_splits.log",
            })

        for exp_name in selected:
            spec = EXP_BY_NAME[exp_name]
            exp_ckpt = ckpt_root / exp_name
            teacher_ckpt = exp_ckpt / "best_teacher"
            eval_json = out_root / f"{exp_name}_eval.json"

            if not eval_only:
                if force or not (teacher_ckpt / "model.safetensors").exists():
                    t_args = [
                        "-u", "vlm_pipeline/train_blip_ramt.py",
                        "--splits_dir", splits_dir,
                        "--output_dir", str(exp_ckpt),
                        "--epochs", epochs,
                        "--batch_size", bs,
                        "--grad_accum", ga,
                        "--lr", lr,
                    ]
                    if self.chk_amp.isChecked():
                        t_args.append("--amp")
                    if smoke:
                        t_args.extend(["--max_train_batches", "2", "--max_val_batches", "2", "--val_eval_samples", "2"])
                    exp_extra = self._override_cli_arg(
                        list(spec.extra_args),
                        "--labeled_fraction",
                        f"{self._get_row_labeled_fraction(exp_name):.2f}",
                    )
                    t_args.extend(exp_extra)
                    queue.append({
                        "kind": "train", "exp_name": exp_name, "args": t_args,
                        "log_path": BASE_DIR / "logs_sci" / f"{exp_name}_train.log",
                    })

            if (not eval_only and (force or not eval_json.exists())) or (eval_only and (teacher_ckpt / "model.safetensors").exists()):
                e_args = [
                    "-u", "scripts/evaluate_experiment_suite.py",
                    "--checkpoint", str(teacher_ckpt),
                    "--splits_dir", splits_dir,
                    "--output_dir", str(out_root),
                    "--exp_name", exp_name,
                ]
                if self.chk_case_cards.isChecked():
                    dpi_val = self.cmb_card_dpi.currentData() or "150"
                    e_args.extend(["--case_cards_dpi", str(dpi_val)])
                else:
                    e_args.append("--no_case_cards")
                if smoke:
                    e_args.extend(["--max_samples", "6"])
                queue.append({
                    "kind": "eval", "exp_name": exp_name, "args": e_args,
                    "log_path": BASE_DIR / "logs_sci" / f"{exp_name}_eval.log",
                })

        if not queue:
            QtWidgets.QMessageBox.information(self, "Tamamlanmış", "Seçili deneyler zaten eğitilmiş ve değerlendirilmiş. Tablo & grafikler yenileniyor.")
        queue.append({
            "kind": "aggregate", "exp_name": "Tablo Derleme",
            "args": ["-u", "scripts/aggregate_sci_results.py", "--input_dir", str(out_root)],
            "log_path": BASE_DIR / "logs_sci" / "aggregate.log",
        })
        queue.append({
            "kind": "plots", "exp_name": "8 Grafik Üretimi",
            "args": [
                "-u", "scripts/generate_all_sci_plots.py",
                "--exp_dir", str(out_root), "--ckpt_dir", str(ckpt_root),
                "--splits_dir", splits_dir, "--out_dir", str(out_root / "plots"),
            ],
            "log_path": BASE_DIR / "logs_sci" / "plots.log",
        })

        self.queue = queue
        self.tabs.setCurrentIndex(2)  # Jump directly to Real-Time Monitor
        self._launch_queue()
