"""
Automatic Single-Model Evaluation Dashboard & Markdown Summary Generator.
Produces at the end of every evaluation run under `<output_dir>/eval_dashboards/`:
  - `<exp_name>_eval_dashboard.png` : 6-panel publication-quality figure
      (a) 3 Output Modes Comparison (neural / neural_postproc / template_only)
      (b) Normal vs Pathological Subgroup Performance
      (c) Clinical Error Analysis (% — lower is better)
      (d) 14-Class Multi-Label Classification (AUROC & F1) or N-gram Profile
      (e) Micro / Macro / Top-3 ROC Curves (or Per-Case ROUGE-L / Clinical-F1 Histogram)
      (f) Report Word-Count Distribution (GT vs Neural vs Postproc + Brevity Penalty)
  - `<exp_name>_eval_summary.md` : Full metric tables + Top-3 Best & Top-3 Hardest Cases.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Union

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from vlm_pipeline.case_activation_viz import compute_single_case_metrics


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return default if val is None else float(val)
    except (TypeError, ValueError):
        return default


def _load_samples(samples_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not samples_path.exists():
        return rows
    with open(samples_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception:
                pass
    return rows


def _render_dashboard_png(
    payload: dict[str, Any],
    samples: list[dict[str, Any]],
    out_png: Path,
    exp_name: str,
    mlc_npz_path: Optional[Path] = None,
    dpi: int = 200,
) -> None:
    modes = payload.get("modes", {})
    n_test = int(payload.get("n_test", len(samples)))
    neural = modes.get("neural", {})
    postproc = modes.get("neural_postproc", {})
    tmpl = modes.get("template_only")
    mlc = payload.get("multilabel_classification")

    fig = Figure(figsize=(18.2, 11.4), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.845, bottom=0.065, hspace=0.35, wspace=0.25)

    fig.suptitle(
        f"Model Değerlendirme Panosu (Eval Dashboard) — {exp_name}",
        fontsize=15.5,
        fontweight="bold",
        y=0.972,
        color="#0F172A",
    )

    n_cb = neural.get("corpus_bleu", {})
    n_rg = neural.get("macro_rouge", {})
    n_ce = neural.get("clinical_efficacy", {})
    kpi_parts = [
        f"Test: {n_test} vaka",
        f"BLEU-1: {_safe_float(n_cb.get('bleu_1')):.2f}",
        f"BLEU-4: {_safe_float(n_cb.get('bleu_4')):.2f}",
        f"ROUGE-L: {_safe_float(n_rg.get('rouge_l')):.2f}",
        f"METEOR: {_safe_float(neural.get('meteor')):.2f}",
        f"Klinik-F1 (Nöral): {_safe_float(n_ce.get('micro_f1')):.2f}",
    ]
    if mlc and mlc.get("summary"):
        ms = mlc["summary"]
        if ms.get("micro_auroc") is not None:
            kpi_parts.append(f"Micro AUROC: {float(ms['micro_auroc']):.4f}")
        if ms.get("macro_auroc") is not None:
            kpi_parts.append(f"Macro AUROC: {float(ms['macro_auroc']):.4f}")

    fig.text(
        0.5, 0.918, "   ·   ".join(kpi_parts),
        ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 1.1},
    )

    # ------------------------------------------------------------------
    # (a) 3 Output Modes Comparison
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    metric_labels = ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "Klinik-F1"]

    def _mode_vec(md: dict[str, Any]) -> list[float]:
        return [
            _safe_float(md.get("corpus_bleu", {}).get("bleu_1")),
            _safe_float(md.get("corpus_bleu", {}).get("bleu_4")),
            _safe_float(md.get("macro_rouge", {}).get("rouge_l")),
            _safe_float(md.get("meteor")),
            _safe_float(md.get("clinical_efficacy", {}).get("micro_f1")),
        ]

    active_modes: list[tuple[str, list[float], str]] = [
        ("Doğrudan Nöral", _mode_vec(neural), "#2563EB"),
        ("Anatomik Düzenlenmiş", _mode_vec(postproc), "#10B981"),
    ]
    if tmpl is not None:
        active_modes.append(("Şablon Baseline", _mode_vec(tmpl), "#F59E0B"))

    x = np.arange(len(metric_labels))
    w = 0.82 / max(1, len(active_modes))
    for k, (m_lbl, vals, col) in enumerate(active_modes):
        offset = (k - (len(active_modes) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.90, label=m_lbl, color=col, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Skor (%)", fontsize=8.8)
    ymax_a = max([max(v) for _, v, _ in active_modes] + [20.0]) * 1.32
    ax.set_ylim(0, max(28.0, ymax_a))
    ax.set_title("(a) Çıktı Modları Karşılaştırması", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # (b) Normal vs Pathological Subgroup (Neural)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    sg = neural.get("subgroup_breakdown", {})
    norm_d = sg.get("normal", {})
    path_d = sg.get("pathological", {})
    sg_metrics = ["Macro B-1", "Macro B-4", "ROUGE-L", "Klinik-F1"]
    norm_v = [
        _safe_float(norm_d.get("macro_bleu_1")),
        _safe_float(norm_d.get("macro_bleu_4")),
        _safe_float(norm_d.get("macro_rouge_l")),
        _safe_float(norm_d.get("clinical_f1")),
    ]
    path_v = [
        _safe_float(path_d.get("macro_bleu_1")),
        _safe_float(path_d.get("macro_bleu_4")),
        _safe_float(path_d.get("macro_rouge_l")),
        _safe_float(path_d.get("clinical_f1")),
    ]
    x_sg = np.arange(len(sg_metrics))
    b1 = ax.bar(x_sg - 0.19, norm_v, width=0.36, color="#38BDF8", label=f"Sağlıklı (n={norm_d.get('count', 0)})")
    b2 = ax.bar(x_sg + 0.19, path_v, width=0.36, color="#EF4444", label=f"Patolojik (n={path_d.get('count', 0)})")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_sg)
    ax.set_xticklabels(sg_metrics, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Skor (%)", fontsize=8.8)
    ax.set_ylim(0, max(max(norm_v + path_v + [20.0]) * 1.22, 25.0))
    ax.set_title("(b) Sağlıklı vs. Patolojik Alt Grup (Nöral)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # (c) Clinical Error Analysis (% — lower is better)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    ea_n = neural.get("error_analysis", {})
    ea_p = postproc.get("error_analysis", {})
    err_keys = [
        ("laterality_mismatch_pct", "Yön Hatası\n(Sağ/Sol)"),
        ("lobe_mismatch_pct", "Lob Hatası\n(Üst/Alt)"),
        ("removed_device_fp_pct", "Çıkarılmış\nCihaz FP"),
        ("lateral_view_hallucination_pct", "Lateral Görünüm\nHalüsinasyonu"),
        ("prior_comparison_hallucination_pct", "Önceki Film\nHalüsinasyonu"),
    ]
    y_err = np.arange(len(err_keys))
    vals_n = [_safe_float(ea_n.get(k)) for k, _ in err_keys]
    vals_p = [_safe_float(ea_p.get(k)) for k, _ in err_keys]
    ax.barh(y_err + 0.18, vals_n, height=0.34, color="#F97316", label="Nöral")
    ax.barh(y_err - 0.18, vals_p, height=0.34, color="#14B8A6", label="Düzenlenmiş")
    for idx_y, (vn, vp) in enumerate(zip(vals_n, vals_p)):
        ax.text(vn + 0.8, idx_y + 0.18, f"{vn:.1f}%", va="center", fontsize=7.4, fontweight="bold", color="#9A3412")
        ax.text(vp + 0.8, idx_y - 0.18, f"{vp:.1f}%", va="center", fontsize=7.4, fontweight="bold", color="#115E59")
    ax.set_yticks(y_err)
    ax.set_yticklabels([lbl for _, lbl in err_keys], fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Hata Oranı (% — Düşük Daha İyi)", fontsize=8.6)
    ax.set_xlim(0, max(max(vals_n + vals_p + [15.0]) * 1.24, 20.0))
    ax.set_title("(c) Klinik Hata Analizi (Madde 5)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # ------------------------------------------------------------------
    # (d) 14-Class MLC (AUROC & F1) OR N-Gram Profile
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    if mlc and mlc.get("per_class"):
        per_cls = sorted(
            mlc["per_class"],
            key=lambda c: _safe_float(c.get("auroc"), -1.0),
            reverse=False,
        )
        cls_names = [c["class"].replace("Enlarged Cardiomediastinum", "Enl. Cardiomed.") for c in per_cls]
        aurocs = [_safe_float(c.get("auroc"), 0.0) for c in per_cls]
        f1s = [_safe_float(c.get("f1"), 0.0) for c in per_cls]
        yy = np.arange(len(per_cls))
        ax.barh(yy + 0.18, aurocs, height=0.35, color="#3B82F6", label="AUROC")
        ax.barh(yy - 0.18, f1s, height=0.35, color="#10B981", label="F1 (Val-Eşik)")
        for idx_y, c in enumerate(per_cls):
            lbl_txt = f"{c['auroc']:.2f}" if c.get("auroc") is not None else "N/A"
            ax.text(max(aurocs[idx_y], f1s[idx_y]) + 0.02, idx_y, f"{lbl_txt} / {f1s[idx_y]:.2f}", va="center", fontsize=6.9)
        ax.set_yticks(yy)
        ax.set_yticklabels(cls_names, fontsize=7.6)
        ax.set_xlim(0, 1.24)
        ax.set_xlabel("Skor (0–1)  [AUROC / F1]", fontsize=8.6)
        ax.set_title("(d) 14-Hastalık Sınıf Başarımı (ViT-GHFE)", fontsize=10.8, fontweight="bold", pad=8)
        ax.legend(fontsize=7.8, loc="lower right", frameon=True)
        ax.grid(axis="x", alpha=0.25)
    else:
        ng_lbls = ["B-1", "B-2", "B-3", "B-4", "R-1", "R-2", "R-L", "METEOR"]
        ng_vals = [
            _safe_float(neural.get("corpus_bleu", {}).get("bleu_1")),
            _safe_float(neural.get("corpus_bleu", {}).get("bleu_2")),
            _safe_float(neural.get("corpus_bleu", {}).get("bleu_3")),
            _safe_float(neural.get("corpus_bleu", {}).get("bleu_4")),
            _safe_float(neural.get("macro_rouge", {}).get("rouge_1")),
            _safe_float(neural.get("macro_rouge", {}).get("rouge_2")),
            _safe_float(neural.get("macro_rouge", {}).get("rouge_l")),
            _safe_float(neural.get("meteor")),
        ]
        bars = ax.bar(ng_lbls, ng_vals, color="#3B82F6")
        for b, v in zip(bars, ng_vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_ylabel("Skor (%)", fontsize=8.8)
        ax.set_ylim(0, max(ng_vals + [20.0]) * 1.22)
        ax.set_title("(d) Nöral N-Gram & Anlamsal Profil (Grafsız Model)", fontsize=10.8, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # (e) ROC Curves (if npz valid) OR Per-Case Metric Histogram
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    roc_plotted = False
    if mlc_npz_path is not None and mlc_npz_path.exists():
        try:
            npz = np.load(mlc_npz_path, allow_pickle=True)
            y_test = npz["y_test"]
            p_test = npz["p_test"]
            classes = [str(c) for c in npz["classes"]]
            if y_test.shape[0] >= 3 and 0 < y_test.sum() < y_test.size:
                fpr_mi, tpr_mi, _ = roc_curve(y_test.ravel(), p_test.ravel())
                auc_mi = float(roc_auc_score(y_test.ravel(), p_test.ravel()))
                ax.plot(fpr_mi, tpr_mi, color="#1D4ED8", lw=2.3, label=f"Micro ROC (AUC={auc_mi:.3f})")

                # Top 3 prevalent valid classes
                valid_j = [j for j in range(y_test.shape[1]) if 0 < y_test[:, j].sum() < len(y_test)]
                valid_j = sorted(valid_j, key=lambda j: int(y_test[:, j].sum()), reverse=True)[:4]
                palette = ["#DC2626", "#059669", "#D97706", "#7C3AED"]
                for col, j in zip(palette, valid_j):
                    fpr_c, tpr_c, _ = roc_curve(y_test[:, j], p_test[:, j])
                    auc_c = float(roc_auc_score(y_test[:, j], p_test[:, j]))
                    ax.plot(fpr_c, tpr_c, color=col, lw=1.6, alpha=0.9, label=f"{classes[j]} ({auc_c:.2f})")

                ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.0)
                ax.set_xlabel("False Positive Rate", fontsize=8.6)
                ax.set_ylabel("True Positive Rate", fontsize=8.6)
                ax.set_title("(e) Çok-Etiketli ROC Eğrileri", fontsize=10.8, fontweight="bold", pad=8)
                ax.legend(fontsize=7.5, loc="lower right", frameon=True)
                ax.grid(alpha=0.25)
                roc_plotted = True
        except Exception:
            roc_plotted = False

    if not roc_plotted:
        case_rl = []
        case_cf1 = []
        for s in samples[:300]:
            cm_s = compute_single_case_metrics(s.get("ground_truth", ""), s.get("raw_neural", ""))
            if cm_s:
                case_rl.append(cm_s["rouge_l"])
                case_cf1.append(cm_s["clinical_f1"])
        if case_rl:
            ax.hist(case_rl, bins=12, alpha=0.65, color="#3B82F6", label=f"ROUGE-L (ort={np.mean(case_rl):.1f}%)")
            ax.hist(case_cf1, bins=12, alpha=0.55, color="#10B981", label=f"Klinik-F1 (ort={np.mean(case_cf1):.1f}%)")
            ax.set_xlabel("Vaka Skoru (%)", fontsize=8.6)
            ax.set_ylabel("Vaka Sayısı", fontsize=8.6)
            ax.legend(fontsize=8.0, loc="upper right", frameon=True)
        ax.set_title("(e) Vaka Bazlı ROUGE-L & Klinik-F1 Dağılımı", fontsize=10.8, fontweight="bold", pad=8)
        ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # (f) Report Word Count Distribution
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    gt_lens = [len(str(s.get("ground_truth", "")).split()) for s in samples]
    nr_lens = [len(str(s.get("raw_neural", "")).split()) for s in samples]
    pp_lens = [len(str(s.get("neural_postproc", "")).split()) for s in samples]
    if gt_lens:
        max_w = max(max(gt_lens), max(nr_lens), max(pp_lens), 30)
        bins = np.linspace(0, min(140, max_w + 5), 18)
        ax.hist(gt_lens, bins=bins, alpha=0.45, color="#64748B", label=f"Gerçek GT (ort={np.mean(gt_lens):.1f})")
        ax.hist(nr_lens, bins=bins, alpha=0.55, color="#2563EB", label=f"Nöral (ort={np.mean(nr_lens):.1f})")
        ax.hist(pp_lens, bins=bins, alpha=0.45, color="#10B981", label=f"Düzenlenmiş (ort={np.mean(pp_lens):.1f})")
        bp = _safe_float(neural.get("length_stats", {}).get("brevity_penalty"), 1.0)
        ax.set_xlabel(f"Kelime Sayısı  (Brevity Penalty = {bp:.3f})", fontsize=8.6)
        ax.set_ylabel("Vaka Sayısı", fontsize=8.6)
        ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax.set_title("(f) Rapor Uzunluğu Dağılımı", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(alpha=0.25)

    tmp_png = out_png.with_name(out_png.name + ".tmp")
    fig.savefig(tmp_png, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    os.replace(tmp_png, out_png)


def _build_summary_markdown(payload: dict[str, Any], samples: list[dict[str, Any]], exp_name: str) -> str:
    modes = payload.get("modes", {})
    n_test = payload.get("n_test", len(samples))
    ckpt = payload.get("checkpoint", "")
    splits = payload.get("splits_dir", "")

    lines: list[str] = [
        f"# Değerlendirme Özeti — `{exp_name}`",
        "",
        f"* **Checkpoint:** `{ckpt}`",
        f"* **Test Seti:** `{splits}` (**{n_test}** vaka)",
        f"* **ViT-GHFE Aktif:** {'Evet ✓' if payload.get('has_ghfe') else 'Hayır (Grafsız)'} | "
        f"**Bireysel Vaka Kartları:** {payload.get('case_cards_count', 0)} PNG",
        "",
        "## 1. Çıktı Modları Karşılaştırması (NLG & Klinik Etkililik)",
        "",
        "| Çıktı Modu | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-L | METEOR | Klinik Micro-F1 | Klinik Macro-F1 | Ort. Kelime |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    mode_titles = {
        "neural": "1) Doğrudan Nöral (`neural`)",
        "neural_postproc": "2) Anatomik Düzenlenmiş (`neural_postproc`)",
        "template_only": "3) GHFE + Şablon (`template_only`)",
    }
    for mk in ("neural", "neural_postproc", "template_only"):
        if mk not in modes:
            continue
        md = modes[mk]
        cb, rg, ce, ls = md["corpus_bleu"], md["macro_rouge"], md["clinical_efficacy"], md["length_stats"]
        lines.append(
            f"| {mode_titles[mk]} | {cb['bleu_1']:.2f} | {cb['bleu_2']:.2f} | {cb['bleu_3']:.2f} | {cb['bleu_4']:.2f} | "
            f"{rg['rouge_1']:.2f} | {rg['rouge_l']:.2f} | {md['meteor']:.2f} | {ce['micro_f1']:.2f} | "
            f"{ce['macro_f1']:.2f} | {ls['mean_pred_words']:.1f}/{ls['mean_ref_words']:.1f} |"
        )

    # Official CheXpert CE if present
    n_off = modes.get("neural", {}).get("clinical_efficacy_official_chexpert")
    if n_off:
        lines.extend([
            "",
            f"* **Resmi CheXpert Etiketleri Üzerinden Klinik-F1 (`{n_off['matched_studies']}` vaka):** "
            f"Micro-F1 = **{n_off['micro_f1']:.2f}%** (P={n_off['micro_precision']:.2f}%, R={n_off['micro_recall']:.2f}%), "
            f"Macro-F1 = **{n_off['macro_f1']:.2f}%**",
        ])

    # Subgroup table
    sg_n = modes.get("neural", {}).get("subgroup_breakdown", {})
    if sg_n:
        lines.extend([
            "",
            "## 2. Sağlıklı vs. Patolojik Alt Grup (Doğrudan Nöral)",
            "",
            "| Alt Grup | Vaka Sayısı | Macro BLEU-1 | Macro BLEU-4 | ROUGE-L | Klinik-F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sk, slbl in [("normal", "Sağlıklı"), ("pathological", "Patolojik")]:
            sd = sg_n.get(sk, {})
            lines.append(
                f"| {slbl} | {sd.get('count', 0)} | {sd.get('macro_bleu_1', 0):.2f} | "
                f"{sd.get('macro_bleu_4', 0):.2f} | {sd.get('macro_rouge_l', 0):.2f} | {sd.get('clinical_f1', 0):.2f} |"
            )

    # Error analysis
    ea_n = modes.get("neural", {}).get("error_analysis", {})
    ea_p = modes.get("neural_postproc", {}).get("error_analysis", {})
    if ea_n:
        lines.extend([
            "",
            "## 3. Klinik Hata Analizi (Düşük Daha İyi)",
            "",
            "| Hata Türü | Doğrudan Nöral | Anatomik Düzenlenmiş |",
            "| :--- | :---: | :---: |",
            f"| Yön (Sağ/Sol) Uyumsuzluğu | {ea_n.get('laterality_mismatch_pct', 0):.2f}% ({ea_n.get('laterality_counts', '0/0')}) | {ea_p.get('laterality_mismatch_pct', 0):.2f}% ({ea_p.get('laterality_counts', '0/0')}) |",
            f"| Lob (Üst/Alt) Uyumsuzluğu | {ea_n.get('lobe_mismatch_pct', 0):.2f}% ({ea_n.get('lobe_counts', '0/0')}) | {ea_p.get('lobe_mismatch_pct', 0):.2f}% ({ea_p.get('lobe_counts', '0/0')}) |",
            f"| Çıkarılmış Cihaz Yanlış Pozitif | {ea_n.get('removed_device_fp_pct', 0):.2f}% ({ea_n.get('removed_device_counts', '0/0')}) | {ea_p.get('removed_device_fp_pct', 0):.2f}% ({ea_p.get('removed_device_counts', '0/0')}) |",
            f"| Lateral Görüntü Halüsinasyonu | {ea_n.get('lateral_view_hallucination_pct', 0):.2f}% | {ea_p.get('lateral_view_hallucination_pct', 0):.2f}% |",
            f"| Önceki Film Halüsinasyonu | {ea_n.get('prior_comparison_hallucination_pct', 0):.2f}% | {ea_p.get('prior_comparison_hallucination_pct', 0):.2f}% |",
        ])

    # MLC section
    mlc = payload.get("multilabel_classification")
    if mlc and mlc.get("summary"):
        ms = mlc["summary"]
        lines.extend([
            "",
            "## 4. 14-Hastalık Çok-Etiketli Sınıflandırma (ViT-GHFE)",
            "",
            f"* **Micro AUROC:** `{ms.get('micro_auroc')}` | **Macro AUROC:** `{ms.get('macro_auroc')}` | "
            f"**Macro AUPRC:** `{ms.get('macro_auprc')}`",
            f"* **Val-Kalibreli Micro-F1:** `{ms.get('micro_f1')}` | **Macro-F1:** `{ms.get('macro_f1')}` | "
            f"**Weighted-F1:** `{ms.get('weighted_f1')}` | **Hamming Loss:** `{ms.get('hamming_loss')}`",
            "",
            "| Hastalık Sınıfı | Destek | Val Eşik | AUROC | AUPRC | Precision | Recall | F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c in mlc.get("per_class", []):
            auc_s = f"{c['auroc']:.4f}" if c.get("auroc") is not None else "—"
            ap_s = f"{c['auprc']:.4f}" if c.get("auprc") is not None else "—"
            lines.append(
                f"| {c['class']} | {c['support_test']} | {c['threshold_val']:.2f} | {auc_s} | {ap_s} | "
                f"{c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} |"
            )

    # Top-3 Best & Hardest cases from samples
    scored_cases: list[tuple[float, float, dict[str, Any], dict[str, Any]]] = []
    for s in samples[:500]:
        cm_s = compute_single_case_metrics(s.get("ground_truth", ""), s.get("raw_neural", ""))
        if cm_s:
            scored_cases.append((cm_s["clinical_f1"], cm_s["rouge_l"], cm_s, s))

    if scored_cases:
        scored_cases.sort(key=lambda t: (t[0], t[1]), reverse=True)
        lines.extend(["", "## 5. Öne Çıkan Vakalar (Makale Seçimi İçin)"])
        lines.append("")
        lines.append("### En Başarılı 3 Vaka (Doğrudan Nöral)")
        for cf1, rl, cm_s, s in scored_cases[:3]:
            lines.append(
                f"* **`{s.get('study_id')}`** — Klinik-F1: **{cf1:.1f}%**, ROUGE-L: **{rl:.1f}%**, B-1: **{cm_s['bleu_1']:.1f}%**"
            )
            lines.append(f"  * *GT:* {str(s.get('ground_truth', ''))[:160]}")
            lines.append(f"  * *Nöral:* {str(s.get('raw_neural', ''))[:160]}")

        lines.append("")
        lines.append("### En Zorlu / Geliştirilecek 3 Vaka")
        for cf1, rl, cm_s, s in scored_cases[-3:][::-1]:
            lines.append(
                f"* **`{s.get('study_id')}`** — Klinik-F1: **{cf1:.1f}%**, ROUGE-L: **{rl:.1f}%**, B-1: **{cm_s['bleu_1']:.1f}%**"
            )
            lines.append(f"  * *GT:* {str(s.get('ground_truth', ''))[:160]}")
            lines.append(f"  * *Nöral:* {str(s.get('raw_neural', ''))[:160]}")

    return "\n".join(lines) + "\n"


def generate_eval_dashboard(
    eval_payload: dict[str, Any],
    samples_path: Union[str, Path],
    out_dir: Union[str, Path],
    exp_name: str,
    mlc_npz_path: Optional[Union[str, Path]] = None,
    dpi: int = 200,
) -> dict[str, str]:
    """Generates `<exp_name>_eval_dashboard.png` and `<exp_name>_eval_summary.md` under `<out_dir>/eval_dashboards/`."""
    out_root = Path(out_dir)
    dash_dir = out_root / "eval_dashboards"
    dash_dir.mkdir(parents=True, exist_ok=True)

    samples = _load_samples(Path(samples_path))
    out_png = dash_dir / f"{exp_name}_eval_dashboard.png"
    out_md = dash_dir / f"{exp_name}_eval_summary.md"

    npz_p = Path(mlc_npz_path) if mlc_npz_path else None
    _render_dashboard_png(eval_payload, samples, out_png, exp_name=exp_name, mlc_npz_path=npz_p, dpi=dpi)

    md_text = _build_summary_markdown(eval_payload, samples, exp_name=exp_name)
    tmp_md = out_md.with_name(out_md.name + ".tmp")
    tmp_md.write_text(md_text, encoding="utf-8")
    os.replace(tmp_md, out_md)

    print(f"[✓] Saved Eval Dashboard PNG: {out_png}", flush=True)
    print(f"[✓] Saved Eval Summary MD   : {out_md}", flush=True)
    return {
        "eval_dashboard_png": str(out_png),
        "eval_summary_md": str(out_md),
    }
