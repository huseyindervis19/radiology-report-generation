"""
Tab 1 Mixin: Dataset Download & Offline Split / Knowledge Graph Preparation
for MIMIC-CXR-JPG (PhysioNet) and IU X-Ray (NIH Open-i / Local Kaggle / ZIP).
"""

from __future__ import annotations

import os
from typing import Any

from gui.experiment_registry import DATASET_PRESETS, inspect_dataset_status
from gui.qt_compat import BASE_DIR, QtGui, QtWidgets


class DataTabMixin:
    """Provides Tab 1 ('1. Veri İndirme & Hazırlama') UI and action handlers."""

    def _build_tab_data(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setSpacing(8)

        # Top Status Cards
        top_lay = QtWidgets.QHBoxLayout()
        self.lbl_mimic_status = QtWidgets.QLabel("MIMIC-CXR durumu yükleniyor...")
        self.lbl_iu_status = QtWidgets.QLabel("IU X-Ray durumu yükleniyor...")
        for title_txt, lbl_w in [
            ("MIMIC-CXR (PhysioNet v2.1.0)", self.lbl_mimic_status),
            ("IU X-Ray (Indiana Univ. Chest X-Ray)", self.lbl_iu_status),
        ]:
            card = QtWidgets.QFrame()
            card.setObjectName("kpiCard")
            cl = QtWidgets.QVBoxLayout(card)
            t = QtWidgets.QLabel(title_txt)
            t.setStyleSheet("color: #93C5FD; font-size: 9.5pt; font-weight: bold;")
            lbl_w.setStyleSheet("color: #E2E8F0; font-size: 9.5pt;")
            lbl_w.setWordWrap(True)
            cl.addWidget(t)
            cl.addWidget(lbl_w)
            top_lay.addWidget(card, 1)

        btn_ref_ds = QtWidgets.QPushButton("🔄 Durumu Yenile")
        btn_ref_ds.clicked.connect(self._refresh_dataset_status)
        top_lay.addWidget(btn_ref_ds)
        lay.addLayout(top_lay)

        # Middle 2-Column Panels
        cols = QtWidgets.QHBoxLayout()
        cols.setSpacing(10)

        # Left Panel: MIMIC-CXR
        mimic_box = QtWidgets.QGroupBox("1) MIMIC-CXR İndirme && Hazırlama (PhysioNet)")
        ml = QtWidgets.QVBoxLayout(mimic_box)
        mg = QtWidgets.QGridLayout()

        self.ed_mimic_user = QtWidgets.QLineEdit(os.environ.get("PHYSIONET_USER", ""))
        self.ed_mimic_user.setPlaceholderText("PhysioNet kullanıcı adınız")
        self.ed_mimic_pass = QtWidgets.QLineEdit()
        self.ed_mimic_pass.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        self.ed_mimic_pass.setPlaceholderText("PhysioNet şifresi (güvenli ENV ile iletilir)")
        self.sp_mimic_total = QtWidgets.QSpinBox()
        self.sp_mimic_total.setRange(100, 100000)
        self.sp_mimic_total.setSingleStep(500)
        self.sp_mimic_total.setValue(10000)
        self.sp_mimic_workers = QtWidgets.QSpinBox()
        self.sp_mimic_workers.setRange(1, 32)
        self.sp_mimic_workers.setValue(10)

        mg.addWidget(QtWidgets.QLabel("PhysioNet Kullanıcı:"), 0, 0); mg.addWidget(self.ed_mimic_user, 0, 1)
        mg.addWidget(QtWidgets.QLabel("PhysioNet Şifre:"), 0, 2); mg.addWidget(self.ed_mimic_pass, 0, 3)
        mg.addWidget(QtWidgets.QLabel("Hedef Görsel:"), 1, 0); mg.addWidget(self.sp_mimic_total, 1, 1)
        mg.addWidget(QtWidgets.QLabel("Paralel Thread:"), 1, 2); mg.addWidget(self.sp_mimic_workers, 1, 3)

        self.cmb_mimic_split_mode = QtWidgets.QComboBox()
        self.cmb_mimic_split_mode.addItem("Hasta Bazlı (patient — sızıntısız)", "patient")
        self.cmb_mimic_split_mode.addItem("Resmi MIMIC (official split)", "official")
        self.sp_mimic_seed = QtWidgets.QSpinBox(); self.sp_mimic_seed.setRange(0, 99999); self.sp_mimic_seed.setValue(42)
        self.dsp_mimic_tr = QtWidgets.QDoubleSpinBox(); self.dsp_mimic_tr.setRange(0.1, 0.9); self.dsp_mimic_tr.setSingleStep(0.05); self.dsp_mimic_tr.setValue(0.70)
        self.dsp_mimic_va = QtWidgets.QDoubleSpinBox(); self.dsp_mimic_va.setRange(0.05, 0.5); self.dsp_mimic_va.setSingleStep(0.05); self.dsp_mimic_va.setValue(0.20)
        self.ed_mimic_splits = QtWidgets.QLineEdit("data/splits_mimic_sci")

        mg.addWidget(QtWidgets.QLabel("Split Modu:"), 2, 0); mg.addWidget(self.cmb_mimic_split_mode, 2, 1)
        mg.addWidget(QtWidgets.QLabel("Seed:"), 2, 2); mg.addWidget(self.sp_mimic_seed, 2, 3)
        mg.addWidget(QtWidgets.QLabel("Train / Val Oranı:"), 3, 0)
        ratio_m = QtWidgets.QHBoxLayout()
        ratio_m.addWidget(self.dsp_mimic_tr); ratio_m.addWidget(self.dsp_mimic_va)
        mg.addLayout(ratio_m, 3, 1)
        mg.addWidget(QtWidgets.QLabel("Çıktı Klasörü:"), 3, 2); mg.addWidget(self.ed_mimic_splits, 3, 3)
        ml.addLayout(mg)

        mb1 = QtWidgets.QHBoxLayout()
        btn_m_meta = QtWidgets.QPushButton("1. Metadata && Raporları İndir")
        btn_m_meta.clicked.connect(self._run_mimic_metadata_download)
        btn_m_img = QtWidgets.QPushButton("2. Frontal Görüntüleri İndir")
        btn_m_img.clicked.connect(self._run_mimic_images_download)
        btn_m_off = QtWidgets.QPushButton("Resmi Val/Test İndir")
        btn_m_off.clicked.connect(self._run_mimic_official_val_test)
        mb1.addWidget(btn_m_meta); mb1.addWidget(btn_m_img); mb1.addWidget(btn_m_off)
        ml.addLayout(mb1)

        mb2 = QtWidgets.QHBoxLayout()
        btn_m_split = QtWidgets.QPushButton("3. MIMIC Split && Graf Oluştur (Offline)")
        btn_m_split.setObjectName("btnPrimary")
        btn_m_split.clicked.connect(self._run_mimic_prepare_splits)
        btn_m_use = QtWidgets.QPushButton("✓ Aktif Veri Seti Yap (MIMIC)")
        btn_m_use.setObjectName("btnSuccess")
        btn_m_use.clicked.connect(lambda: self._activate_dataset("mimic"))
        mb2.addWidget(btn_m_split); mb2.addWidget(btn_m_use)
        ml.addLayout(mb2)
        ml.addStretch()
        cols.addWidget(mimic_box, 1)

        # Right Panel: IU X-Ray
        iu_box = QtWidgets.QGroupBox("2) IU X-Ray İndirme && Hazırlama (Indiana Chest X-Ray)")
        il = QtWidgets.QVBoxLayout(iu_box)
        ig = QtWidgets.QGridLayout()

        self.cmb_iu_src = QtWidgets.QComboBox()
        self.cmb_iu_src.addItem("NIH Open-i (Şifresiz Resmi İndirme)", "openi")
        self.cmb_iu_src.addItem("Yerel Kaggle Klasörü (data/kaggle_iu_xray)", "kaggle_local")
        self.cmb_iu_src.addItem("Yerel ZIP İçe Aktar", "local_zip")
        self.cmb_iu_src.addItem("Kaggle CLI (raddar/chest-xrays-indiana-university)", "kaggle")
        self.cmb_iu_src.currentIndexChanged.connect(self._on_iu_source_changed)

        self.cmb_iu_res = QtWidgets.QComboBox(); self.cmb_iu_res.addItems(["256", "512", "299", "320"])
        self.cmb_iu_view = QtWidgets.QComboBox()
        self.cmb_iu_view.addItem("Yalnız Frontal (önerilen)", "frontal")
        self.cmb_iu_view.addItem("Tümü (Frontal + Lateral)", "all")

        self.ed_iu_zip = QtWidgets.QLineEdit(); self.ed_iu_zip.setPlaceholderText("Yerel .zip yolu (Yerel ZIP modu için)")
        self.btn_iu_zip = QtWidgets.QPushButton("Gözat...")
        self.btn_iu_zip.clicked.connect(self._browse_iu_zip)
        self.ed_iu_zip.setEnabled(False); self.btn_iu_zip.setEnabled(False)

        self.dsp_iu_tr = QtWidgets.QDoubleSpinBox(); self.dsp_iu_tr.setRange(0.1, 0.9); self.dsp_iu_tr.setSingleStep(0.05); self.dsp_iu_tr.setValue(0.70)
        self.dsp_iu_va = QtWidgets.QDoubleSpinBox(); self.dsp_iu_va.setRange(0.05, 0.5); self.dsp_iu_va.setSingleStep(0.05); self.dsp_iu_va.setValue(0.15)
        self.sp_iu_seed = QtWidgets.QSpinBox(); self.sp_iu_seed.setRange(0, 99999); self.sp_iu_seed.setValue(42)
        self.ed_iu_splits = QtWidgets.QLineEdit("data/splits_iu_sci")

        ig.addWidget(QtWidgets.QLabel("Kaynak:"), 0, 0); ig.addWidget(self.cmb_iu_src, 0, 1, 1, 3)
        ig.addWidget(QtWidgets.QLabel("Çözünürlük:"), 1, 0); ig.addWidget(self.cmb_iu_res, 1, 1)
        ig.addWidget(QtWidgets.QLabel("Görünüm Modu:"), 1, 2); ig.addWidget(self.cmb_iu_view, 1, 3)
        ig.addWidget(QtWidgets.QLabel("ZIP Dosyası:"), 2, 0); ig.addWidget(self.ed_iu_zip, 2, 1, 1, 2); ig.addWidget(self.btn_iu_zip, 2, 3)
        ig.addWidget(QtWidgets.QLabel("Train / Val Oranı:"), 3, 0)
        ratio_i = QtWidgets.QHBoxLayout()
        ratio_i.addWidget(self.dsp_iu_tr); ratio_i.addWidget(self.dsp_iu_va)
        ig.addLayout(ratio_i, 3, 1)
        ig.addWidget(QtWidgets.QLabel("Seed / Çıktı:"), 3, 2)
        seed_out_i = QtWidgets.QHBoxLayout()
        seed_out_i.addWidget(self.sp_iu_seed); seed_out_i.addWidget(self.ed_iu_splits)
        ig.addLayout(seed_out_i, 3, 3)
        il.addLayout(ig)

        ib1 = QtWidgets.QHBoxLayout()
        btn_iu_dl = QtWidgets.QPushButton("1. IU X-Ray İndir / Çıkar")
        btn_iu_dl.clicked.connect(self._run_iu_download)
        btn_iu_split = QtWidgets.QPushButton("2. IU X-Ray Split && Graf Oluştur")
        btn_iu_split.setObjectName("btnPrimary")
        btn_iu_split.clicked.connect(self._run_iu_prepare_splits)
        btn_iu_use = QtWidgets.QPushButton("✓ Aktif Veri Seti Yap (IU X-Ray)")
        btn_iu_use.setObjectName("btnSuccess")
        btn_iu_use.clicked.connect(lambda: self._activate_dataset("iu_xray"))
        ib1.addWidget(btn_iu_dl); ib1.addWidget(btn_iu_split); ib1.addWidget(btn_iu_use)
        il.addLayout(ib1)
        il.addStretch()
        cols.addWidget(iu_box, 1)

        lay.addLayout(cols)

        # Bottom Data Progress & Log
        dp_lay = QtWidgets.QHBoxLayout()
        dp_lay.addWidget(QtWidgets.QLabel("Veri İşlem İlerlemesi:"))
        self.pb_data = QtWidgets.QProgressBar(); self.pb_data.setFormat("İndirme / Hazırlama: %p%")
        self.btn_data_stop = QtWidgets.QPushButton("⏹ İşlemi Durdur")
        self.btn_data_stop.setObjectName("btnDanger")
        self.btn_data_stop.setEnabled(False)
        self.btn_data_stop.clicked.connect(self._stop_queue)
        dp_lay.addWidget(self.pb_data, 1); dp_lay.addWidget(self.btn_data_stop)
        lay.addLayout(dp_lay)

        self.txt_data_log = QtWidgets.QPlainTextEdit()
        self.txt_data_log.setReadOnly(True)
        self.txt_data_log.setMaximumBlockCount(2000)
        self.txt_data_log.setMinimumHeight(140)
        self.txt_data_log.setPlaceholderText("Veri indirme ve split oluşturma günlükleri burada akacaktır...")
        lay.addWidget(self.txt_data_log, 1)

        self.tabs.addTab(tab, "1. Veri İndirme && Hazırlama")

    def _refresh_dataset_status(self):
        st = inspect_dataset_status(BASE_DIR)
        m = st["mimic"]
        m_sum = m.get("summary", {}).get("splits", {})
        if m["splits_ready"]:
            tr_n = m_sum.get("train", {}).get("studies", "?")
            va_n = m_sum.get("val", {}).get("studies", "?")
            te_n = m_sum.get("test", {}).get("studies", "?")
            m_txt = (
                f"Metadata: {m['meta_ok']}/{m['meta_total']} | 256px Görsel: {m['images']}\n"
                f"Split HAZIR ✓ (Train {tr_n} / Val {va_n} / Test {te_n}) | Empirik Graf: {'✓' if m['graph_ready'] else 'Yok'}"
            )
            self.lbl_mimic_status.setStyleSheet("color: #6EE7B7; font-size: 9.5pt;")
        else:
            m_txt = (
                f"Metadata: {m['meta_ok']}/{m['meta_total']} | 256px Görsel: {m['images']}\n"
                "Split henüz oluşturulmadı — Adım 1/2/3 ile hazırlayın."
            )
            self.lbl_mimic_status.setStyleSheet("color: #FCD34D; font-size: 9.5pt;")
        self.lbl_mimic_status.setText(m_txt)

        iu = st["iu_xray"]
        iu_sum = iu.get("summary", {}).get("splits", {})
        src_str = f"Kaggle ({iu['kaggle_images']} görsel)" if iu["kaggle_ready"] else (
            f"Open-i ({iu['openi_images']} görsel)" if iu["openi_ready"] else "Ham veri indirilmemiş"
        )
        if iu["splits_ready"]:
            tr_n = iu_sum.get("train", {}).get("studies", "?")
            va_n = iu_sum.get("val", {}).get("studies", "?")
            te_n = iu_sum.get("test", {}).get("studies", "?")
            iu_txt = (
                f"Kaynak: {src_str}\n"
                f"Split HAZIR ✓ (Train {tr_n} / Val {va_n} / Test {te_n}) | Empirik Graf: {'✓' if iu['graph_ready'] else 'Yok'}"
            )
            self.lbl_iu_status.setStyleSheet("color: #6EE7B7; font-size: 9.5pt;")
        else:
            iu_txt = (
                f"Kaynak: {src_str}\n"
                "Split henüz oluşturulmadı — Sağ panelden indirin veya hazırlayın."
            )
            self.lbl_iu_status.setStyleSheet("color: #FCD34D; font-size: 9.5pt;")
        self.lbl_iu_status.setText(iu_txt)

    def _on_iu_source_changed(self):
        is_zip = self.cmb_iu_src.currentData() == "local_zip"
        self.ed_iu_zip.setEnabled(is_zip)
        self.btn_iu_zip.setEnabled(is_zip)

    def _browse_iu_zip(self):
        fp, _ = QtWidgets.QFileDialog.getOpenFileName(self, "IU X-Ray ZIP Arşivi Seç", str(BASE_DIR), "ZIP (*.zip)")
        if fp:
            self.ed_iu_zip.setText(fp)

    def _mimic_credentials(self) -> tuple[str, str] | None:
        user = self.ed_mimic_user.text().strip()
        pw = self.ed_mimic_pass.text() or os.environ.get("PHYSIONET_PASSWORD", "")
        if not user:
            QtWidgets.QMessageBox.warning(self, "Eksik Bilgi", "Lütfen PhysioNet kullanıcı adını girin.")
            return None
        if not pw:
            QtWidgets.QMessageBox.warning(self, "Eksik Şifre", "Lütfen PhysioNet şifrenizi girin (şifre loglara yazılmaz).")
            return None
        return user, pw

    def _run_mimic_metadata_download(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        creds = self._mimic_credentials()
        if not creds:
            return
        user, pw = creds
        self.queue = [{
            "kind": "download",
            "exp_name": "MIMIC Metadata & Raporlar",
            "args": ["-u", "scripts/download_mimic_metadata.py", "--user", user],
            "extra_env": {"PHYSIONET_PASSWORD": pw},
            "log_path": BASE_DIR / "logs_sci" / "download_mimic_metadata.log",
        }]
        self._launch_queue()

    def _run_mimic_images_download(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        creds = self._mimic_credentials()
        if not creds:
            return
        user, pw = creds
        st = inspect_dataset_status(BASE_DIR)["mimic"]
        queue: list[dict[str, Any]] = []
        if st["meta_ok"] < st["meta_total"]:
            queue.append({
                "kind": "download",
                "exp_name": "MIMIC Metadata & Raporlar",
                "args": ["-u", "scripts/download_mimic_metadata.py", "--user", user],
                "extra_env": {"PHYSIONET_PASSWORD": pw},
                "log_path": BASE_DIR / "logs_sci" / "download_mimic_metadata.log",
            })
        queue.append({
            "kind": "download",
            "exp_name": f"MIMIC {self.sp_mimic_total.value()} Frontal Görüntü",
            "args": [
                "-u", "scripts/download_mimic_10k_images.py",
                "--user", user,
                "--total_images", str(self.sp_mimic_total.value()),
                "--workers", str(self.sp_mimic_workers.value()),
            ],
            "extra_env": {"PHYSIONET_PASSWORD": pw},
            "log_path": BASE_DIR / "logs_sci" / "download_mimic_images.log",
        })
        self.queue = queue
        self._launch_queue()

    def _run_mimic_official_val_test(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        creds = self._mimic_credentials()
        if not creds:
            return
        user, pw = creds
        self.queue = [{
            "kind": "download",
            "exp_name": "MIMIC Resmi Val/Test",
            "args": [
                "-u", "scripts/download_official_mimic_val_test.py",
                "--user", user,
                "--workers", str(self.sp_mimic_workers.value()),
            ],
            "extra_env": {"PHYSIONET_PASSWORD": pw},
            "log_path": BASE_DIR / "logs_sci" / "download_mimic_official_val_test.log",
        }]
        self._launch_queue()

    def _run_mimic_prepare_splits(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        tr = self.dsp_mimic_tr.value()
        va = self.dsp_mimic_va.value()
        te = max(0.05, round(1.0 - tr - va, 4))
        out_dir = self.ed_mimic_splits.text().strip() or "data/splits_mimic_sci"
        mode = self.cmb_mimic_split_mode.currentData() or "patient"
        self.queue = [{
            "kind": "splits",
            "exp_name": "MIMIC Split & Empirik Graf",
            "args": [
                "-u", "scripts/prepare_sci_splits.py",
                "--split_mode", mode,
                "--train_ratio", f"{tr:.2f}",
                "--val_ratio", f"{va:.2f}",
                "--test_ratio", f"{te:.2f}",
                "--seed", str(self.sp_mimic_seed.value()),
                "--output_dir", out_dir,
            ],
            "log_path": BASE_DIR / "logs_sci" / "prepare_mimic_splits.log",
        }]
        self._launch_queue()

    def _run_iu_download(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        src = self.cmb_iu_src.currentData()
        res = self.cmb_iu_res.currentText()
        if src == "kaggle_local":
            st = inspect_dataset_status(BASE_DIR)["iu_xray"]
            if st["kaggle_ready"]:
                QtWidgets.QMessageBox.information(
                    self, "Hazır",
                    f"data/kaggle_iu_xray mevcut ({st['kaggle_images']} görsel). Doğrudan '2. IU X-Ray Split & Graf Oluştur' butonuna basabilirsiniz."
                )
            else:
                QtWidgets.QMessageBox.warning(
                    self, "Bulunamadı",
                    "data/kaggle_iu_xray içinde cleaned_dataset.csv veya görseller bulunamadı.\n'NIH Open-i' veya 'Yerel ZIP' seçeneğini kullanabilirsiniz."
                )
            return

        args = ["-u", "scripts/download_iu_xray.py", "--source", src, "--resolution", res]
        if src == "local_zip":
            zp = self.ed_iu_zip.text().strip()
            if not zp:
                QtWidgets.QMessageBox.warning(self, "ZIP Eksik", "Lütfen yerel bir .zip dosyası seçin.")
                return
            args.extend(["--local_zip", zp, "--out_dir", "data/kaggle_iu_xray"])

        self.queue = [{
            "kind": "download",
            "exp_name": f"IU X-Ray ({src})",
            "args": args,
            "log_path": BASE_DIR / "logs_sci" / f"download_iu_{src}.log",
        }]
        self._launch_queue()

    def _run_iu_prepare_splits(self):
        if self._is_busy():
            QtWidgets.QMessageBox.warning(self, "Meşgul", "Şu anda çalışan bir işlem var.")
            return
        src_sel = self.cmb_iu_src.currentData()
        src_arg = "openi" if src_sel == "openi" else ("kaggle" if src_sel in ("kaggle_local", "local_zip", "kaggle") else "auto")
        st = inspect_dataset_status(BASE_DIR)["iu_xray"]
        if src_arg == "openi" and not st["openi_ready"] and st["kaggle_ready"]:
            src_arg = "auto"

        tr = self.dsp_iu_tr.value()
        va = self.dsp_iu_va.value()
        te = max(0.05, round(1.0 - tr - va, 4))
        out_dir = self.ed_iu_splits.text().strip() or "data/splits_iu_sci"
        self.queue = [{
            "kind": "splits",
            "exp_name": "IU X-Ray Split & Empirik Graf",
            "args": [
                "-u", "scripts/prepare_iu_sci_splits.py",
                "--source", src_arg,
                "--resolution", self.cmb_iu_res.currentText(),
                "--view_mode", self.cmb_iu_view.currentData() or "frontal",
                "--train_ratio", f"{tr:.2f}",
                "--val_ratio", f"{va:.2f}",
                "--test_ratio", f"{te:.2f}",
                "--seed", str(self.sp_iu_seed.value()),
                "--output_dir", out_dir,
            ],
            "log_path": BASE_DIR / "logs_sci" / "prepare_iu_splits.log",
        }]
        self._launch_queue()

    def _activate_dataset(self, ds_key: str):
        idx = self.cmb_dataset.findData(ds_key)
        if idx >= 0:
            self.cmb_dataset.setCurrentIndex(idx)
        preset = DATASET_PRESETS[ds_key]
        if ds_key == "mimic" and self.ed_mimic_splits.text().strip():
            self.ed_splits.setText(self.ed_mimic_splits.text().strip())
        elif ds_key == "iu_xray" and self.ed_iu_splits.text().strip():
            self.ed_splits.setText(self.ed_iu_splits.text().strip())
        else:
            self.ed_splits.setText(preset["splits_dir"])
        self.tabs.setCurrentIndex(1)
        self.status_bar.showMessage(f"Aktif veri seti değiştirildi: {preset['title']}")

    def _append_data_log(self, text: str):
        cur = self.txt_data_log.textCursor()
        cur.movePosition(QtGui.QTextCursor.MoveOperation.End)
        cur.insertText(text)
        self.txt_data_log.setTextCursor(cur)
        self.txt_data_log.ensureCursorVisible()
