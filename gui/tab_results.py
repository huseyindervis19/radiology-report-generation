"""
Tab 4 Mixin: Aggregated SCI Tables (Markdown/LaTeX) and 8-Figure + Per-Image Case Card Gallery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from gui.qt_compat import BASE_DIR, Qt, QtCore, QtGui, QtWidgets, set_crisp_pixmap


class ResultsTabMixin:
    """Provides Tab 4 ('4. Tablolar & 8 Grafik') UI and gallery handlers."""

    def _build_tab_results(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)

        bar = QtWidgets.QHBoxLayout()
        b_agg = QtWidgets.QPushButton("📊 Tabloları Derle (SCI_ALL_TABLES.md)")
        b_agg.setObjectName("btnPrimary")
        b_agg.clicked.connect(self._run_aggregate_only)

        b_plt = QtWidgets.QPushButton("🎨 8 Grafiği Üret (300 DPI)")
        b_plt.setObjectName("btnSuccess")
        b_plt.clicked.connect(self._run_plots_only)

        b_ref = QtWidgets.QPushButton("🔄 Yenile")
        b_ref.clicked.connect(self._refresh_results_tab)

        b_open = QtWidgets.QPushButton("📁 Çıktı Klasörünü Aç")
        b_open.clicked.connect(self._open_outputs_dir)

        bar.addWidget(b_agg); bar.addWidget(b_plt); bar.addWidget(b_ref); bar.addStretch(); bar.addWidget(b_open)
        lay.addLayout(bar)

        split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)

        left_w = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left_w)
        ll.setContentsMargins(0, 0, 0, 0)
        rep_hdr = QtWidgets.QHBoxLayout()
        rep_hdr.addWidget(QtWidgets.QLabel("Rapor / Özet:"))
        self.cmb_report_src = QtWidgets.QComboBox()
        self.cmb_report_src.currentIndexChanged.connect(self._on_report_src_changed)
        rep_hdr.addWidget(self.cmb_report_src, 1)
        ll.addLayout(rep_hdr)

        self.txt_tables = QtWidgets.QTextBrowser()
        self.txt_tables.setOpenExternalLinks(True)
        ll.addWidget(self.txt_tables, 1)
        split.addWidget(left_w)

        right_w = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right_w)
        gal_hdr = QtWidgets.QHBoxLayout()
        self.lbl_plots_hdr = QtWidgets.QLabel("Görsel Galerisi (plots/):")
        self.cmb_gallery_src = QtWidgets.QComboBox()
        self.cmb_gallery_src.currentIndexChanged.connect(self._on_gallery_src_changed)
        gal_hdr.addWidget(self.lbl_plots_hdr)
        gal_hdr.addWidget(self.cmb_gallery_src, 1)
        rl.addLayout(gal_hdr)
        self.list_plots = QtWidgets.QListWidget()
        self.list_plots.setMaximumHeight(165)
        self.list_plots.currentItemChanged.connect(self._on_plot_selected)
        rl.addWidget(self.list_plots)

        self.lbl_plot_preview = QtWidgets.QLabel("Henüz grafik seçilmedi.")
        self.lbl_plot_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_plot_preview.setStyleSheet("background: #0B1220; border: 1px solid #334155; border-radius: 6px;")
        self.lbl_plot_preview.setMinimumSize(460, 360)
        rl.addWidget(self.lbl_plot_preview, 1)

        split.addWidget(right_w)
        split.setSizes([640, 740])
        lay.addWidget(split, 1)

        self.tabs.addTab(tab, "4. Tablolar && 8 Grafik")

    def _run_aggregate_only(self):
        if self._is_busy():
            return
        _, out_root = self._io_roots()
        self.queue = [{
            "kind": "aggregate", "exp_name": "Tablo Derleme",
            "args": ["-u", "scripts/aggregate_sci_results.py", "--input_dir", str(out_root)],
            "log_path": BASE_DIR / "logs_sci" / "aggregate.log",
        }]
        self._launch_queue()

    def _run_plots_only(self):
        if self._is_busy():
            return
        ckpt_root, out_root = self._io_roots()
        splits_dir = self.ed_splits.text().strip() or "data/splits_mimic_sci"
        self.queue = [{
            "kind": "plots", "exp_name": "8 Grafik Üretimi",
            "args": [
                "-u", "scripts/generate_all_sci_plots.py",
                "--exp_dir", str(out_root), "--ckpt_dir", str(ckpt_root),
                "--splits_dir", splits_dir, "--out_dir", str(out_root / "plots"),
            ],
            "log_path": BASE_DIR / "logs_sci" / "plots.log",
        }]
        self._launch_queue()

    def _refresh_results_tab(self):
        _, out_root = self._io_roots()
        plots_dir = out_root / "plots"
        self.lbl_plots_hdr.setText("Görsel Galerisi:")
        md_path = out_root / "SCI_ALL_TABLES.md"

        # Populate left-pane Markdown report selector (combined SCI tables + per-experiment summaries)
        prev_rep = self.cmb_report_src.currentData() if self.cmb_report_src.count() else None
        prev_rep_path = prev_rep.get("path") if isinstance(prev_rep, dict) else prev_rep
        self.cmb_report_src.blockSignals(True)
        self.cmb_report_src.clear()
        self.cmb_report_src.addItem("Birleşik Makale Tabloları (SCI_ALL_TABLES.md)", {"path": str(md_path), "exp_name": None})

        seen_exps: set[str] = set()
        per_exp_root = out_root / "per_experiment"
        if per_exp_root.exists():
            for exp_d in sorted([d for d in per_exp_root.iterdir() if d.is_dir()]):
                smd = exp_d / "summary.md"
                if smd.exists():
                    self.cmb_report_src.addItem(f"Deney Özeti: {exp_d.name}", {"path": str(smd), "exp_name": exp_d.name})
                    seen_exps.add(exp_d.name)

        for dash_root, prefix in [
            (out_root / "eval_dashboards", "Eval Özeti"),
            (BASE_DIR / "outputs" / "custom_evals" / "eval_dashboards", "Özel Eval Özeti"),
        ]:
            if dash_root.exists():
                for smd in sorted(dash_root.glob("*_eval_summary.md")):
                    if dash_root == BASE_DIR / "outputs" / "custom_evals" / "eval_dashboards" and dash_root.resolve() == (out_root / "eval_dashboards").resolve():
                        continue
                    lbl = smd.stem.replace("_eval_summary", "")
                    if prefix == "Eval Özeti" and lbl in seen_exps:
                        continue
                    self.cmb_report_src.addItem(f"{prefix}: {lbl}", {"path": str(smd), "exp_name": lbl})
        if prev_rep_path:
            for i in range(self.cmb_report_src.count()):
                d = self.cmb_report_src.itemData(i)
                if isinstance(d, dict) and d.get("path") == prev_rep_path:
                    self.cmb_report_src.setCurrentIndex(i)
                    break
        self.cmb_report_src.blockSignals(False)
        self._on_report_src_changed()

        prev_gal = self.cmb_gallery_src.currentData() if self.cmb_gallery_src.count() else None
        prev_gal_path = prev_gal.get("path") if isinstance(prev_gal, dict) else prev_gal
        self.cmb_gallery_src.blockSignals(True)
        self.cmb_gallery_src.clear()
        self.cmb_gallery_src.addItem(f"Özet 8 Makale Grafiği ({plots_dir.name}/)", {"path": str(plots_dir), "exp_name": None})

        if per_exp_root.exists():
            for exp_d in sorted([d for d in per_exp_root.iterdir() if d.is_dir()]):
                cnt_p = sum(1 for _ in exp_d.glob("*.png"))
                self.cmb_gallery_src.addItem(f"📁 Deney: {exp_d.name} ({cnt_p} PNG)", {"path": str(exp_d), "exp_name": exp_d.name})

        dash_dir = out_root / "eval_dashboards"
        if dash_dir.exists():
            cnt_d = sum(1 for _ in dash_dir.glob("*.png"))
            self.cmb_gallery_src.addItem(f"Eval Panelleri (eval_dashboards/ · {cnt_d} PNG)", {"path": str(dash_dir), "exp_name": None})

        custom_dash = BASE_DIR / "outputs" / "custom_evals" / "eval_dashboards"
        if custom_dash.exists() and custom_dash.resolve() != dash_dir.resolve():
            cnt_cd = sum(1 for _ in custom_dash.glob("*.png"))
            self.cmb_gallery_src.addItem(f"Özel Eval Panelleri (custom_evals · {cnt_cd} PNG)", {"path": str(custom_dash), "exp_name": None})

        cc_root = out_root / "case_cards"
        if cc_root.exists():
            for exp_d in sorted([d for d in cc_root.iterdir() if d.is_dir()]):
                cnt = sum(1 for _ in exp_d.glob("*.png"))
                self.cmb_gallery_src.addItem(f"Vaka Kartları: {exp_d.name} ({cnt} PNG)", {"path": str(exp_d), "exp_name": exp_d.name})

        live_cc = out_root / "live_case_cards"
        if live_cc.exists():
            cnt_l = sum(1 for _ in live_cc.glob("*.png"))
            self.cmb_gallery_src.addItem(f"Canlı Kaydedilen Kartlar ({cnt_l} PNG)", {"path": str(live_cc), "exp_name": None})

        custom_cc_root = BASE_DIR / "outputs" / "custom_evals" / "case_cards"
        if custom_cc_root.exists() and custom_cc_root.resolve() != cc_root.resolve():
            for exp_d in sorted([d for d in custom_cc_root.iterdir() if d.is_dir()]):
                cnt_c = sum(1 for _ in exp_d.glob("*.png"))
                self.cmb_gallery_src.addItem(f"Özel Eval Kartları: {exp_d.name} ({cnt_c} PNG)", {"path": str(exp_d), "exp_name": exp_d.name})

        if prev_gal_path:
            for i in range(self.cmb_gallery_src.count()):
                d = self.cmb_gallery_src.itemData(i)
                if isinstance(d, dict) and d.get("path") == prev_gal_path:
                    self.cmb_gallery_src.setCurrentIndex(i)
                    break
        self.cmb_gallery_src.blockSignals(False)
        self._on_gallery_src_changed()

    def _on_report_src_changed(self):
        rep_data = self.cmb_report_src.currentData()
        if not rep_data:
            return
        rep_str = rep_data.get("path") if isinstance(rep_data, dict) else rep_data
        exp_name = rep_data.get("exp_name") if isinstance(rep_data, dict) else None
        rep_p = Path(rep_str)
        if rep_p.exists():
            self.txt_tables.setMarkdown(rep_p.read_text(encoding="utf-8"))
        else:
            self.txt_tables.setMarkdown(
                f"### Henüz derlenmiş rapor yok\n\nBeklenen dosya: `{rep_p}`\n\n"
                "Deneyler tamamlandığında veya **Tabloları Derle** butonuna bastığınızda tüm tablolar burada görünür."
            )
        if exp_name and not getattr(self, "_syncing_results_view", False):
            self._syncing_results_view = True
            try:
                for i in range(self.cmb_gallery_src.count()):
                    gd = self.cmb_gallery_src.itemData(i)
                    if isinstance(gd, dict) and gd.get("exp_name") == exp_name and "per_experiment" in str(gd.get("path", "")):
                        if self.cmb_gallery_src.currentIndex() != i:
                            self.cmb_gallery_src.setCurrentIndex(i)
                        break
            finally:
                self._syncing_results_view = False

    def _on_gallery_src_changed(self):
        self.list_plots.clear()
        src_data = self.cmb_gallery_src.currentData()
        if not src_data:
            return
        src_str = src_data.get("path") if isinstance(src_data, dict) else src_data
        exp_name = src_data.get("exp_name") if isinstance(src_data, dict) else None
        src_dir = Path(src_str)
        if src_dir.exists():
            pngs = sorted(src_dir.glob("*.png"))
            for p in pngs:
                item = QtWidgets.QListWidgetItem(p.name)
                item.setData(Qt.ItemDataRole.UserRole, str(p))
                self.list_plots.addItem(item)
            if self.list_plots.count() > 0:
                self.list_plots.setCurrentRow(0)
            else:
                self.lbl_plot_preview.setPixmap(QtGui.QPixmap())
                self.lbl_plot_preview.setText(f"Bu klasörde henüz PNG yok:\n{src_dir}")
        else:
            self.lbl_plot_preview.setPixmap(QtGui.QPixmap())
            self.lbl_plot_preview.setText(f"Grafik klasörü henüz oluşturulmadı:\n{src_dir}")

        if exp_name and not getattr(self, "_syncing_results_view", False):
            self._syncing_results_view = True
            try:
                for i in range(self.cmb_report_src.count()):
                    rd = self.cmb_report_src.itemData(i)
                    if isinstance(rd, dict) and rd.get("exp_name") == exp_name:
                        if self.cmb_report_src.currentIndex() != i:
                            self.cmb_report_src.setCurrentIndex(i)
                        break
            finally:
                self._syncing_results_view = False

    def _set_crisp_pixmap(self, label, pix, target_size=None):
        set_crisp_pixmap(label, pix, target_size=target_size)

    def _on_plot_selected(self, curr: Optional[QtWidgets.QListWidgetItem], _prev):
        if not curr:
            return
        p = curr.data(Qt.ItemDataRole.UserRole)
        set_crisp_pixmap(self.lbl_plot_preview, QtGui.QPixmap(p))
        p_obj = Path(p)
        if p_obj.name.endswith("_eval_dashboard.png"):
            exp_lbl = p_obj.name.replace("_eval_dashboard.png", "")
            for i in range(self.cmb_report_src.count()):
                rd = self.cmb_report_src.itemData(i)
                if isinstance(rd, dict) and rd.get("exp_name") == exp_lbl:
                    if not getattr(self, "_syncing_results_view", False):
                        self._syncing_results_view = True
                        try:
                            self.cmb_report_src.setCurrentIndex(i)
                        finally:
                            self._syncing_results_view = False
                    break

    def _open_outputs_dir(self):
        _, out_root = self._io_roots()
        out_root.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(out_root)))
