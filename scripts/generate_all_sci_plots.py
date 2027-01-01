#!/usr/bin/env python3
"""
Automatic Publication-Quality Figure Generator for the SCI/SCIE Experiment Suite.
Generates 300 DPI figures in <out_dir> from completed experiment outputs in <exp_dir>
and checkpoints in <ckpt_dir>. Skips any figure cleanly if its required inputs do not exist.

Figures generated:
  01_training_convergence.png         - Loss & validation NLG/CF1 curves (abl5_full_pathloss)
  02_ablation_comparison.png          - 6-row ablation grouped bars (Item 2)
  03_label_fraction_curve.png         - 10/25/50/100% Supervised vs Semi-Supervised (Item 3)
  04_knowledge_graph_ablation.png     - none / prior / empirical / hybrid comparison (Item 8)
  05_generation_modes_and_errors.png  - template / neural / postproc & clinical errors (Items 5 & 7)
  06_multilabel_classification_sci.png - 14-class ROC, PR, metric heatmap, long-tail
  07_knowledge_graph_structure_sci.png - 14-node ontology graph & clean hybrid adjacency heatmap
  08_qualitative_cases_sci.png        - Real test X-ray + GT vs Neural vs Postproc cases
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import textwrap

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.report_generator import resolve_image_path  # noqa: E402
from vlm_pipeline.vit_ghfe import (  # noqa: E402
    DEFAULT_DISEASE_NODES,
    build_clinical_prior_adjacency,
    extract_clinical_disease_names,
    extract_clinical_disease_vector,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})

SHORT = {
    "No Finding": "No Finding", "Enlarged Cardiomediastinum": "Enl. Cardiomed.",
    "Cardiomegaly": "Cardiomegaly", "Lung Opacity": "Lung Opacity", "Lung Lesion": "Lung Lesion",
    "Edema": "Edema", "Consolidation": "Consolidation", "Pneumonia": "Pneumonia",
    "Atelectasis": "Atelectasis", "Pneumothorax": "Pneumothorax", "Pleural Effusion": "Pleural Effusion",
    "Pleural Other": "Pleural Other", "Fracture": "Fracture", "Support Devices": "Support Devices",
}
GROUP = {
    "Enlarged Cardiomediastinum": "Kardiyak", "Cardiomegaly": "Kardiyak", "Edema": "Kardiyak",
    "Lung Opacity": "Parankimal", "Consolidation": "Parankimal", "Pneumonia": "Parankimal",
    "Atelectasis": "Parankimal", "Lung Lesion": "Parankimal",
    "Pleural Effusion": "Plevral", "Pneumothorax": "Plevral", "Pleural Other": "Plevral",
    "Fracture": "Kemik / Cihaz", "Support Devices": "Kemik / Cihaz", "No Finding": "Normal",
}
GROUP_COLORS = {"Kardiyak": "#E15759", "Parankimal": "#4E79A7", "Plevral": "#59A14F",
                "Kemik / Cihaz": "#B07AA1", "Normal": "#9C9C9C"}
ORDER = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Edema", "Lung Opacity",
         "Consolidation", "Pneumonia", "Atelectasis", "Lung Lesion", "Pleural Effusion",
         "Pneumothorax", "Pleural Other", "Fracture", "Support Devices"]


def _load_evals(exp_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(exp_dir.glob("*_eval.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["exp_name"]] = d
    return out


def _primary_exp(evals: dict[str, dict[str, Any]]) -> Optional[str]:
    for cand in ["abl5_full_pathloss", "abl4_blip_ramt_ghfe", "frac25_semi"]:
        if cand in evals:
            return cand
    for k, v in evals.items():
        if v.get("has_ghfe"):
            return k
    return next(iter(evals.keys()), None)


def _metric(ev: Optional[dict[str, Any]], mode: str, key: str) -> Optional[float]:
    if not ev or mode not in ev.get("modes", {}):
        return None
    m = ev["modes"][mode]
    mapping = {
        "b1": m["corpus_bleu"]["bleu_1"],
        "b4": m["corpus_bleu"]["bleu_4"],
        "met": m["meteor"],
        "rl": m["macro_rouge"]["rouge_l"],
        "cp": m["clinical_efficacy"]["micro_precision"],
        "cr": m["clinical_efficacy"]["micro_recall"],
        "cf1": m["clinical_efficacy"]["micro_f1"],
        "pf1": m["subgroup_breakdown"]["pathological"]["clinical_f1"],
    }
    return mapping.get(key)


# ---------------------------------------------------------------------------------------------
# 1. Training convergence
# ---------------------------------------------------------------------------------------------
def plot_training_convergence(ckpt_dir: Path, out_dir: Path, primary: str, filename: str = "01_training_convergence.png"):
    hist = ckpt_dir / primary / "history.csv"
    if not hist.exists():
        print(f"[SKIP] {filename} (missing {hist})")
        return
    df = pd.read_csv(hist)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
    fig.suptitle(f"Eğitim Yakınsama Eğrileri — {primary}", fontsize=14, fontweight="bold", y=1.02)

    ep = df["epoch"]
    axes[0].plot(ep, df["train_loss"], "o-", lw=2.2, color="#2563EB", label="Train Loss")
    axes[0].plot(ep, df["val_loss"], "s--", lw=2.2, color="#DC2626", label="Val Loss")
    axes[0].set_title("(a) Toplam Eğitim ve Doğrulama Kaybı", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=0.25)

    for col, lbl, c in [("sup_loss", "Ls (Rapor CE)", "#0EA5E9"), ("cons_loss", "Lr (Tutarlılık)", "#F59E0B"),
                        ("feat_loss", "Li (Özellik MSE+Gram)", "#10B981"), ("mlc_loss", "Lmlc (14-Sınıf BCE)", "#8B5CF6")]:
        if col in df.columns:
            axes[1].plot(ep, df[col], "o-", lw=1.8, color=c, label=lbl)
    axes[1].set_title("(b) Çoklu-Görev Kayıp Bileşenleri", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Bileşen Kaybı"); axes[1].legend(fontsize=8.5); axes[1].grid(alpha=0.25)

    axes[2].plot(ep, df["val_rouge_l"], "o-", lw=2, color="#0D9488", label="Val ROUGE-L (%)")
    axes[2].plot(ep, df["val_bleu_4"], "s-", lw=2, color="#2563EB", label="Val BLEU-4 (%)")
    axes[2].plot(ep, df["val_clinical_f1"], "^-", lw=2.2, color="#DC2626", label="Val Klinik-F1 (%)")
    axes[2].set_title("(c) Doğrulama NLG & Klinik-F1 Seyri", fontweight="bold")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Skor (%)"); axes[2].legend(fontsize=8.5); axes[2].grid(alpha=0.25)

    plt.tight_layout()
    p = out_dir / filename
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# 2. 6-row ablation
# ---------------------------------------------------------------------------------------------
def plot_ablation_comparison(evals: dict[str, dict[str, Any]], out_dir: Path):
    specs = [
        ("1. BLIP\nTemel", "abl1_blip_base", "neural"),
        ("2. BLIP\n+RAMT", "abl2_blip_ramt", "neural"),
        ("3. BLIP\n+ViT-GHFE", "abl3_blip_ghfe", "neural"),
        ("4. BLIP+RAMT\n+ViT-GHFE", "abl4_blip_ramt_ghfe", "neural"),
        ("5. +Patoloji\nKaybı", "abl5_full_pathloss", "neural"),
        ("6. +Anatomik\nDüzenleme", "abl5_full_pathloss", "neural_postproc"),
    ]
    rows = [(lbl, evals[e], m) for lbl, e, m in specs if e in evals and m in evals[e].get("modes", {})]
    if len(rows) < 2:
        print("[SKIP] 02_ablation_comparison.png (<2 ablation experiments)")
        return

    metrics = [("b4", "BLEU-4 (%)", "#64748B"), ("rl", "ROUGE-L (%)", "#0EA5E9"),
               ("cf1", "Klinik F1 (%)", "#2563EB"), ("pf1", "Patolojik F1 (%)", "#DC2626")]
    x = np.arange(len(rows))
    w = 0.19
    fig, ax = plt.subplots(figsize=(14.5, 6.0), dpi=300)
    for k, (mk, mlbl, col) in enumerate(metrics):
        vals = [_metric(ev, md, mk) or 0.0 for _, ev, md in rows]
        bars = ax.bar(x + (k - 1.5) * w, vals, width=w, label=mlbl, color=col, edgecolor="white", lw=0.8)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Skor (%)", fontweight="bold")
    ax.set_title("Madde 2: Genişletilmiş Bileşen Ablasyonu (%25 Etiketli — RAMT Protokolü)", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(ncol=4, loc="upper left", frameon=True)
    ax.set_ylim(0, max([_metric(ev, md, mk) or 0 for _, ev, md in rows for mk, _, _ in metrics] + [10]) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    p = out_dir / "02_ablation_comparison.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# 3. Label fraction sweep
# ---------------------------------------------------------------------------------------------
def plot_label_fraction_curve(evals: dict[str, dict[str, Any]], out_dir: Path):
    fracs = [
        (10, "frac10_sup", "frac10_semi"),
        (25, "frac25_sup", "abl5_full_pathloss" if "abl5_full_pathloss" in evals else "frac25_semi"),
        (50, "frac50_sup", "frac50_semi"),
        (100, "frac100_sup", "frac100_semi"),
    ]
    avail = [(f, s, sm) for f, s, sm in fracs if s in evals or sm in evals]
    if len(avail) < 2:
        print("[SKIP] 03_label_fraction_curve.png (<2 fraction points)")
        return

    panels = [("cf1", "Klinik F1 (%)"), ("pf1", "Patolojik F1 (%)"), ("rl", "ROUGE-L (%)"), ("b4", "BLEU-4 (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=300)
    fig.suptitle("Madde 3: Etiketli Veri Oranına Göre Denetimli vs. Yarı-Denetimli Başarım", fontsize=14.5, fontweight="bold", y=0.98)

    for ax, (mk, title) in zip(axes.flat, panels):
        xs_s, ys_s, xs_m, ys_m = [], [], [], []
        for f, s, sm in avail:
            if s in evals:
                xs_s.append(f); ys_s.append(_metric(evals[s], "neural", mk) or 0.0)
            if sm in evals:
                xs_m.append(f); ys_m.append(_metric(evals[sm], "neural", mk) or 0.0)
        if xs_s:
            ax.plot(xs_s, ys_s, "s--", color="#64748B", lw=2.2, ms=7, label="Yalnızca Denetimli (BLIP+ViT-GHFE)")
            for x0, y0 in zip(xs_s, ys_s):
                ax.text(x0, y0 - 1.5, f"{y0:.1f}", ha="center", va="top", fontsize=8.5, color="#475569")
        if xs_m:
            ax.plot(xs_m, ys_m, "o-", color="#DC2626", lw=2.6, ms=8, label="Yarı-Denetimli (BLIP-RAMT+ViT-GHFE)")
            for x0, y0 in zip(xs_m, ys_m):
                ax.text(x0, y0 + 1.2, f"{y0:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#991B1B")
        common = sorted(set(xs_s) & set(xs_m))
        if len(common) >= 2:
            s_map, m_map = dict(zip(xs_s, ys_s)), dict(zip(xs_m, ys_m))
            ax.fill_between(common, [s_map[c] for c in common], [m_map[c] for c in common], color="#FECACA", alpha=0.35, label="Yarı-Denetimli Kazanç")
        ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["%10", "%25\n(RAMT)", "%50", "%100"])
        ax.set_title(title, fontweight="bold"); ax.set_ylabel("Skor (%)"); ax.grid(alpha=0.25); ax.legend(fontsize=8.2)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p = out_dir / "03_label_fraction_curve.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# 4. Knowledge Graph ablation
# ---------------------------------------------------------------------------------------------
def plot_kg_ablation(evals: dict[str, dict[str, Any]], out_dir: Path):
    specs = [
        ("Grafsız\n(none)", "kg_none"),
        ("Yalnız Klinik\nÖncül (prior)", "kg_prior"),
        ("Yalnız Empirik\n(empirical)", "kg_empirical"),
        ("Hibrit Graf\n(0.6/0.4)", "abl5_full_pathloss"),
    ]
    rows = [(lbl, evals[e]) for lbl, e in specs if e in evals]
    if len(rows) < 2:
        print("[SKIP] 04_knowledge_graph_ablation.png (<2 KG variants)")
        return
    x = np.arange(len(rows))
    w = 0.16
    fig, ax = plt.subplots(figsize=(13.0, 5.8), dpi=300)
    series = [
        ("CE F1 (%)", [(_metric(ev, "neural", "cf1") or 0) for _, ev in rows], "#2563EB"),
        ("Patolojik F1 (%)", [(_metric(ev, "neural", "pf1") or 0) for _, ev in rows], "#DC2626"),
        ("ROUGE-L (%)", [(_metric(ev, "neural", "rl") or 0) for _, ev in rows], "#0EA5E9"),
        ("MLC Micro AUROC (%)", [100 * (((ev.get("multilabel_classification") or {}).get("summary") or {}).get("micro_auroc") or 0) for _, ev in rows], "#10B981"),
        ("MLC Macro AUROC (%)", [100 * (((ev.get("multilabel_classification") or {}).get("summary") or {}).get("macro_auroc") or 0) for _, ev in rows], "#8B5CF6"),
    ]
    for k, (lbl, vals, col) in enumerate(series):
        bars = ax.bar(x + (k - 2) * w, vals, width=w, label=lbl, color=col, edgecolor="white")
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=10, fontweight="bold")
    ax.set_ylabel("Skor (%)", fontweight="bold")
    ax.set_title("Madde 8: Bilgi Grafı Yapılarının Karşılaştırmalı Başarımı (%25 Etiketli)", fontsize=13.5, fontweight="bold", pad=12)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    ax.set_ylim(0, max([v for _, vals, _ in series for v in vals] + [10]) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    p = out_dir / "04_knowledge_graph_ablation.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# 5. Generation modes & clinical error rates
# ---------------------------------------------------------------------------------------------
def plot_modes_and_errors(evals: dict[str, dict[str, Any]], out_dir: Path, primary: str, filename: str = "05_generation_modes_and_errors.png"):
    ev = evals.get(primary)
    if not ev:
        print(f"[SKIP] {filename}")
        return
    modes = [(m, lbl) for m, lbl in [("template_only", "Şablon Baseline"), ("neural", "Doğrudan BLIP"), ("neural_postproc", "Nöral + Anatomik\nDüzenleme")]
             if m in ev.get("modes", {})]
    if len(modes) < 2:
        print(f"[SKIP] {filename} (<2 modes)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=300)
    fig.suptitle(f"Madde 5 & 7: Rapor Üretim Modları ve Klinik Hata Oranları ({primary})", fontsize=14, fontweight="bold", y=1.01)

    x = np.arange(len(modes))
    w = 0.16
    for k, (mk, lbl, col) in enumerate([("b4", "BLEU-4", "#64748B"), ("rl", "ROUGE-L", "#0EA5E9"),
                                        ("cp", "CE P", "#10B981"), ("cr", "CE R", "#F59E0B"), ("cf1", "CE F1", "#2563EB")]):
        vals = [_metric(ev, m, mk) or 0.0 for m, _ in modes]
        bars = ax1.bar(x + (k - 2) * w, vals, width=w, label=lbl, color=col)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in modes], fontweight="bold")
    ax1.set_ylabel("Skor (%)"); ax1.set_title("(a) Metrik Karşılaştırması (↑ Yüksek İyi)", fontweight="bold")
    ax1.legend(ncol=5, fontsize=8.2, loc="upper left"); ax1.grid(axis="y", alpha=0.25)

    err_keys = [
        ("laterality_mismatch_pct", "Yön\nHatası", "#EF4444"),
        ("lobe_mismatch_pct", "Lob\nHatası", "#F97316"),
        ("removed_device_fp_pct", "Çıkarılmış\nTüp FP", "#EAB308"),
        ("lateral_view_hallucination_pct", "Lateral\nHalüs.", "#8B5CF6"),
        ("prior_comparison_hallucination_pct", "Önceki Film\nHalüs.", "#EC4899"),
    ]
    w2 = 0.24
    x2 = np.arange(len(err_keys))
    mode_colors = {"template_only": "#94A3B8", "neural": "#2563EB", "neural_postproc": "#10B981"}
    for k, (m, lbl) in enumerate(modes):
        vals = [ev["modes"][m]["error_analysis"].get(ek, 0.0) or 0.0 for ek, _, _ in err_keys]
        bars = ax2.bar(x2 + (k - (len(modes) - 1) / 2) * w2, vals, width=w2, label=lbl.replace("\n", " "), color=mode_colors[m])
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%",
                     ha="center", va="bottom", fontsize=7.4)
    ax2.set_xticks(x2); ax2.set_xticklabels([l for _, l, _ in err_keys], fontsize=9, fontweight="bold")
    ax2.set_ylabel("Hata / Halüsinasyon Oranı (%)"); ax2.set_title("(b) Klinik Hata Analizi (↓ Düşük İyi)", fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper right"); ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    p = out_dir / filename
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# 6. 14-class multi-label classification
# ---------------------------------------------------------------------------------------------
def plot_multilabel_classification(exp_dir: Path, evals: dict[str, dict[str, Any]], out_dir: Path, primary: str, filename: str = "06_multilabel_classification_sci.png"):
    npz_p = exp_dir / f"{primary}_mlc_probs.npz"
    ev = evals.get(primary)
    if not npz_p.exists() or not ev or not ev.get("multilabel_classification"):
        print(f"[SKIP] {filename}")
        return
    d = np.load(npz_p, allow_pickle=True)
    y, probs = d["y_test"], d["p_test"]
    classes = [str(c) for c in d["classes"]]
    mlc = ev["multilabel_classification"]
    pc = {c["class"]: c for c in mlc["per_class"]}
    s = mlc["summary"]

    cmap = plt.cm.tab20
    colors = {c: cmap(i / 14) for i, c in enumerate(classes)}
    valid_classes = [c for c in classes if pc[c]["auroc"] is not None]
    if not valid_classes:
        print(f"[SKIP] {filename} (no valid ROC classes)")
        return

    fig = plt.figure(figsize=(17.5, 14.0), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.885, bottom=0.06, wspace=0.28, hspace=0.30)
    fig.text(0.5, 0.975, f"ViT-GHFE 14-Etiketli Çok-Sınıflı Hastalık Sınıflandırması ({primary})", ha="center", va="top", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.945, f"Test N={ev['n_test']:,} · Micro AUROC {s['micro_auroc']} · Macro AUROC {s['macro_auroc']} · "
             f"Micro F1(val) {s['micro_f1']} · Micro F1(@0.5) {s['micro_f1_at_0.5']}", ha="center", va="top", fontsize=11, color="#444")

    ax = fig.add_subplot(gs[0, 0])
    for c in sorted(valid_classes, key=lambda x: -(pc[x]["auroc"] or 0)):
        j = classes.index(c)
        fpr, tpr, _ = roc_curve(y[:, j], probs[:, j])
        ax.plot(fpr, tpr, color=colors[c], lw=1.5, label=f"{SHORT[c]} ({pc[c]['auroc']:.3f})")
    if 0 < y.sum() < y.size:
        fpr, tpr, _ = roc_curve(y.ravel(), probs.ravel())
        ax.plot(fpr, tpr, color="black", lw=2.8, label=f"Micro ({s['micro_auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set_title("(a) ROC Eğrileri (AUROC)", fontweight="bold"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=7.6, loc="lower right", ncol=2); ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[0, 1])
    for c in sorted([c for c in classes if pc[c]["auprc"] is not None], key=lambda x: -(pc[x]["auprc"] or 0)):
        j = classes.index(c)
        pr, rc, _ = precision_recall_curve(y[:, j], probs[:, j])
        ax.plot(rc, pr, color=colors[c], lw=1.5, label=f"{SHORT[c]} ({pc[c]['auprc']:.3f})")
    if y.sum() > 0:
        pr, rc, _ = precision_recall_curve(y.ravel(), probs.ravel())
        ax.plot(rc, pr, color="black", lw=2.8, label=f"Micro ({average_precision_score(y.ravel(), probs.ravel()):.3f})")
    ax.set_title("(b) Precision–Recall Eğrileri (AUPRC)", fontweight="bold"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2); ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 0])
    hm_order = sorted(classes, key=lambda c: -pc[c]["support_test"])
    M = np.array([[pc[c][k] if pc[c][k] is not None else 0.0 for k in ["auroc", "auprc", "precision", "recall", "f1"]] for c in hm_order])
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold",
                    color="black" if 0.25 < M[i, k] < 0.8 else "white")
    ax.set_xticks(range(5)); ax.set_xticklabels(["AUROC", "AUPRC", "Precision", "Recall", "F1"], fontweight="bold")
    ax.set_yticks(range(14)); ax.set_yticklabels([f"{SHORT[c]} (n={pc[c]['support_test']})" for c in hm_order], fontsize=9)
    ax.set_title("(c) Sınıf Bazlı Metrik Isı Haritası", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax = fig.add_subplot(gs[1, 1])
    pts = [(c, pc[c]["support_test"], pc[c]["auroc"], pc[c]["auprc"] or 0.0) for c in valid_classes if pc[c]["support_test"] > 0]
    for c, sx, sy, ap in pts:
        ax.scatter(sx, sy, s=180 + 2400 * ap, color=colors[c], alpha=0.75, edgecolor="#333", lw=0.8)
        ax.text(sx * 1.05, sy + 0.015, SHORT[c], fontsize=8.4)
    if len(pts) >= 3:
        xs = np.array([p[1] for p in pts], dtype=float)
        ys = np.array([p[2] for p in pts], dtype=float)
        if xs.std() > 0:
            rho = np.corrcoef(np.log(xs), ys)[0, 1]
            xx = np.linspace(max(1.0, xs.min() * 0.9), xs.max() * 1.1, 100)
            ax.plot(xx, np.polyval(np.polyfit(np.log(xs), ys, 1), np.log(xx)), "--", color="#DC2626", lw=1.6,
                    label=f"log-doğrusal eğilim (r={rho:.2f})")
            ax.legend(loc="lower right")
    ax.set_xscale("log"); ax.set_ylim(0.0, 1.02)
    ax.set_title("(d) Uzun-Kuyruk Analizi (Destek vs. AUROC)", fontweight="bold")
    ax.set_xlabel("Test Pozitif Desteği (log)"); ax.set_ylabel("AUROC"); ax.grid(alpha=0.25, which="both")

    p_out = out_dir / filename
    fig.savefig(p_out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p_out)


# ---------------------------------------------------------------------------------------------
# 7. Knowledge graph structure
# ---------------------------------------------------------------------------------------------
def plot_kg_structure(splits_dir: Path, out_dir: Path):
    train_csv = splits_dir / "train.csv"
    emp_pt = splits_dir / "empirical_disease_graph.pt"
    if not train_csv.exists():
        print("[SKIP] 07_knowledge_graph_structure_sci.png")
        return

    df_tr = pd.read_csv(train_csv)
    y = np.array([extract_clinical_disease_vector(str(r)) for r in df_tr["target_report"]])
    prev = dict(zip(DEFAULT_DISEASE_NODES, y.mean(0)))

    prior_t = build_clinical_prior_adjacency(14)
    prior = prior_t.numpy()
    if emp_pt.exists():
        emp_t = torch.load(emp_pt, map_location="cpu")["adjacency"].float()
        hybrid = 0.6 * prior_t + 0.4 * emp_t
    else:
        hybrid = prior_t
    deg = hybrid.sum(dim=-1).clamp(min=1e-5)
    deg_inv = torch.pow(deg, -0.5)
    norm_adj = (deg_inv.unsqueeze(-1) * hybrid * deg_inv.unsqueeze(-2)).numpy()

    pos = {name: np.array([np.cos(np.pi / 2 - 2 * np.pi * k / 14), np.sin(np.pi / 2 - 2 * np.pi * k / 14)]) for k, name in enumerate(ORDER)}

    fig = plt.figure(figsize=(17.5, 8.0), dpi=300)
    ax_g = fig.add_axes([0.02, 0.06, 0.44, 0.80])
    ax_h = fig.add_axes([0.56, 0.12, 0.36, 0.72])
    ax_cb = fig.add_axes([0.935, 0.12, 0.012, 0.72])
    fig.text(0.5, 0.965, "ViT-GHFE 14-Düğümlü Temiz Hibrit Bilgi Grafı (Knowledge Graph)", ha="center", va="top", fontsize=16, fontweight="bold")

    G = nx.Graph()
    for n in DEFAULT_DISEASE_NODES:
        G.add_node(n)
    for i in range(14):
        for j in range(i + 1, 14):
            if prior[i, j] > 0:
                G.add_edge(DEFAULT_DISEASE_NODES[i], DEFAULT_DISEASE_NODES[j], w=float(prior[i, j]))
    cmap_e = plt.cm.Oranges
    for u, v, d in G.edges(data=True):
        w = d["w"]
        ax_g.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=cmap_e(0.35 + 0.65 * (w - 0.3) / 0.5),
                  lw=1.0 + 6.0 * (w - 0.3) / 0.5, alpha=0.85, zorder=1)
    for name in DEFAULT_DISEASE_NODES:
        ax_g.scatter(*pos[name], s=350 + 5200 * prev[name], color=GROUP_COLORS[GROUP[name]], edgecolor="white", lw=2.0, zorder=3)
        off = pos[name] * 1.20
        ha = "left" if pos[name][0] > 0.15 else ("right" if pos[name][0] < -0.15 else "center")
        ax_g.text(off[0], off[1], f"{SHORT[name]}\n%{100 * prev[name]:.1f} · d={G.degree(name)}", ha=ha, va="center", fontsize=9.1, fontweight="bold")
    ax_g.set_xlim(-1.75, 1.75); ax_g.set_ylim(-1.45, 1.45); ax_g.set_aspect("equal"); ax_g.axis("off")
    ax_g.set_title("(a) Klinik Ontoloji Öncül Grafı (14 düğüm, 21 kenar)", fontsize=12.5, fontweight="bold")
    handles = [mpatches.Patch(color=c, label=g) for g, c in GROUP_COLORS.items()]
    ax_g.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, fontsize=8.8, frameon=False)

    idx = [DEFAULT_DISEASE_NODES.index(n) for n in ORDER]
    M = norm_adj[np.ix_(idx, idx)]
    vmax = float(np.max(M))
    im = ax_h.imshow(M, cmap="YlGnBu", vmin=0, vmax=vmax)
    ax_h.set_xticks(range(14)); ax_h.set_yticks(range(14))
    ax_h.set_xticklabels([SHORT[n] for n in ORDER], rotation=55, ha="right", fontsize=8.8)
    ax_h.set_yticklabels([SHORT[n] for n in ORDER], fontsize=8.8)
    for i in range(14):
        for j in range(14):
            if M[i, j] >= 0.03:
                ax_h.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.6,
                          color="white" if M[i, j] > 0.55 * vmax else "#222")
    ax_h.set_title("(b) Temiz Hibrit Normalize Komşuluk Matrisi ($\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$)", fontsize=12, fontweight="bold")
    fig.colorbar(im, cax=ax_cb).set_label("Kenar ağırlığı")

    p = out_dir / "07_knowledge_graph_structure_sci.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# 8. Qualitative cases
# ---------------------------------------------------------------------------------------------
def plot_qualitative_cases(exp_dir: Path, out_dir: Path, primary: str, filename: str = "08_qualitative_cases_sci.png"):
    jsonl_p = exp_dir / f"{primary}_samples.jsonl"
    if not jsonl_p.exists():
        print(f"[SKIP] {filename}")
        return
    rows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return

    normals = [r for r in rows if not r["is_pathological"]]
    paths = [r for r in rows if r["is_pathological"]]

    def _cf1(r):
        g = extract_clinical_disease_names(r["ground_truth"])
        p = extract_clinical_disease_names(r.get("neural_postproc") or r.get("raw_neural") or "")
        tp = len(g & p)
        return (2 * tp / max(1, len(g) + len(p)), len(g))

    normals.sort(key=_cf1, reverse=True)
    paths.sort(key=_cf1, reverse=True)
    picked = (normals[:1] + paths[:2]) or rows[:3]

    fig, axes = plt.subplots(len(picked), 4, figsize=(19.0, 4.4 * len(picked)), dpi=300,
                             gridspec_kw={"width_ratios": [0.85, 1.35, 1.35, 1.35]})
    if len(picked) == 1:
        axes = axes[None, :]
    fig.suptitle(f"Niteliksel Test Vaka Örnekleri ({primary}) — GT vs. Doğrudan BLIP vs. Anatomik Düzenleme",
                 fontsize=14.5, fontweight="bold", y=0.995)

    for r_idx, case in enumerate(picked):
        ax0, ax1, ax2, ax3 = axes[r_idx]
        if case.get("image_path"):
            img = Image.open(resolve_image_path(case["image_path"], BASE_DIR)).convert("L")
            ax0.imshow(img, cmap="gray")
        ax0.set_xticks([]); ax0.set_yticks([])
        kind = "PATOLOJİK" if case["is_pathological"] else "NORMAL"
        ax0.set_title(f"{case['study_id']} ({kind})", fontweight="bold")

        gt_lbl = sorted(extract_clinical_disease_names(case["ground_truth"]))
        raw_lbl = sorted(extract_clinical_disease_names(case["raw_neural"]))
        post_lbl = sorted(extract_clinical_disease_names(case["neural_postproc"]))

        for ax, ttl, txt, lbls, fc in [
            (ax1, "Gerçek Radyolog Raporu (GT)", case["ground_truth"], gt_lbl, "#F8FAFC"),
            (ax2, "Doğrudan Nöral BLIP Çıktısı", case["raw_neural"], raw_lbl, "#EFF6FF"),
            (ax3, "Anatomik Düzenlenmiş Çıktı", case["neural_postproc"], post_lbl, "#F0FDF4"),
        ]:
            ax.set_facecolor(fc); ax.set_xticks([]); ax.set_yticks([])
            wrapped = "\n".join(textwrap.wrap(txt[:350], width=46))
            lbl_wrapped = "\n".join(textwrap.wrap("Etiketler: " + ", ".join(lbls), width=46))
            ax.text(0.04, 0.94, wrapped, transform=ax.transAxes, va="top", ha="left", fontsize=8.5)
            ax.text(0.04, 0.04, lbl_wrapped, transform=ax.transAxes, va="bottom", ha="left",
                    fontsize=8.0, fontweight="bold", color="#0F172A")
            ax.set_title(ttl, fontsize=10.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p = out_dir / filename
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


def export_per_experiment_bundle(
    exp_name: str,
    exp_dir: Path,
    ckpt_dir: Path,
    evals: Optional[dict[str, dict[str, Any]]] = None,
) -> Path:
    """
    Exports a self-contained folder `exp_dir/per_experiment/<exp_name>/` containing
    that experiment's own training curve, 6-panel eval dashboard, mode/error chart,
    14-class ROC/PR chart (if GHFE), qualitative cases, markdown summary, and JSON metrics.
    """
    if evals is None:
        evals = _load_evals(exp_dir)
    per_dir = exp_dir / "per_experiment" / exp_name
    per_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-experiment training convergence curve
    plot_training_convergence(ckpt_dir, per_dir, exp_name, filename="01_training_convergence.png")

    # 2. Copy 6-panel eval dashboard if already generated
    dash_png = exp_dir / "eval_dashboards" / f"{exp_name}_eval_dashboard.png"
    if dash_png.exists():
        shutil.copy2(dash_png, per_dir / "02_eval_dashboard.png")

    # 3. Modes & clinical error rates for this experiment
    plot_modes_and_errors(evals, per_dir, exp_name, filename="03_modes_and_errors.png")

    # 4. 14-class multi-label classification plots (GHFE models)
    plot_multilabel_classification(exp_dir, evals, per_dir, exp_name, filename="04_multilabel_classification.png")

    # 5. Qualitative test cases for this experiment
    plot_qualitative_cases(exp_dir, per_dir, exp_name, filename="05_qualitative_cases.png")

    # 6. Copy markdown summary & JSON metrics
    dash_md = exp_dir / "eval_dashboards" / f"{exp_name}_eval_summary.md"
    if dash_md.exists():
        shutil.copy2(dash_md, per_dir / "summary.md")
    eval_json = exp_dir / f"{exp_name}_eval.json"
    if eval_json.exists():
        shutil.copy2(eval_json, per_dir / "metrics.json")

    print(f"[✓] Per-experiment bundle ready -> {per_dir}", flush=True)
    return per_dir


def main():
    ap = argparse.ArgumentParser(description="Generate all publication-grade SCI figures")
    ap.add_argument("--exp_dir", default="outputs/sci_experiments")
    ap.add_argument("--ckpt_dir", default="checkpoints_sci")
    ap.add_argument("--splits_dir", default="data/splits_mimic_sci")
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir) if Path(args.exp_dir).is_absolute() else (BASE_DIR / args.exp_dir)
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else (BASE_DIR / args.ckpt_dir)
    splits_dir = Path(args.splits_dir) if Path(args.splits_dir).is_absolute() else (BASE_DIR / args.splits_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (exp_dir / "plots")
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    evals = _load_evals(exp_dir)
    primary = _primary_exp(evals) or "abl5_full_pathloss"

    plot_training_convergence(ckpt_dir, out_dir, primary)
    plot_ablation_comparison(evals, out_dir)
    plot_label_fraction_curve(evals, out_dir)
    plot_kg_ablation(evals, out_dir)
    plot_modes_and_errors(evals, out_dir, primary)
    plot_multilabel_classification(exp_dir, evals, out_dir, primary)
    plot_kg_structure(splits_dir, out_dir)
    plot_qualitative_cases(exp_dir, out_dir, primary)

    # Export dedicated per-experiment folders for EVERY completed/trained experiment
    exp_names = set(evals.keys())
    if ckpt_dir.exists():
        for d in ckpt_dir.iterdir():
            if d.is_dir() and (d / "history.csv").exists():
                exp_names.add(d.name)
    for en in sorted(exp_names):
        try:
            export_per_experiment_bundle(en, exp_dir, ckpt_dir, evals=evals)
        except Exception as exc:
            print(f"[!] Per-experiment export warning ({en}): {exc}", flush=True)

    print(f"[✓] Plot generation complete -> {out_dir}")
    print(f"[✓] Per-experiment folders ready ({len(exp_names)} experiments) -> {exp_dir / 'per_experiment'}")


if __name__ == "__main__":
    main()
