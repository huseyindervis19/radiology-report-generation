#!/usr/bin/env python3
"""
Figure: ViT-GHFE 14-label multi-label classification results on MIMIC-CXR test set (N=1000).
  (a) Per-class ROC curves + micro-average
  (b) Per-class Precision-Recall curves + micro-average
  (c) Per-class metric heatmap (AUROC, AUPRC, Precision, Recall, F1) at validation-selected thresholds
  (d) Long-tail analysis: test support vs. AUROC (bubble size = AUPRC)
Reads outputs/v2/multilabel_probs.npz and outputs/v2/MULTILABEL_CLASSIFICATION_RESULTS.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent
OUT = BASE_DIR / "outputs" / "plots"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

SHORT = {
    "No Finding": "No Finding", "Enlarged Cardiomediastinum": "Enl. Cardiomed.",
    "Cardiomegaly": "Cardiomegaly", "Lung Opacity": "Lung Opacity", "Lung Lesion": "Lung Lesion",
    "Edema": "Edema", "Consolidation": "Consolidation", "Pneumonia": "Pneumonia",
    "Atelectasis": "Atelectasis", "Pneumothorax": "Pneumothorax", "Pleural Effusion": "Pleural Effusion",
    "Pleural Other": "Pleural Other", "Fracture": "Fracture", "Support Devices": "Support Devices",
}


def main():
    d = np.load(BASE_DIR / "outputs" / "v2" / "multilabel_probs.npz", allow_pickle=True)
    y, p = d["y_test"], d["p_test"]
    classes = [str(c) for c in d["classes"]]
    res = json.loads((BASE_DIR / "outputs" / "v2" / "MULTILABEL_CLASSIFICATION_RESULTS.json").read_text())
    pc = {c["class"]: c for c in res["per_class"]}
    s = res["summary"]

    cmap = plt.cm.tab20
    colors = {c: cmap(i / 14) for i, c in enumerate(classes)}
    order = sorted(classes, key=lambda c: -pc[c]["auroc"])

    fig = plt.figure(figsize=(17.5, 14.2))
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.885, bottom=0.06, wspace=0.28, hspace=0.30)
    fig.text(0.5, 0.975, "ViT-GHFE Anlamsal Dalı: 14-Etiketli Çok-Etiketli Hastalık Sınıflandırması",
             ha="center", va="top", fontsize=17, fontweight="bold")
    fig.text(0.5, 0.945, f"MIMIC-CXR Test (N={res['n_test']:,}) · Eşikler doğrulama setinde (N={res['n_val']:,}) "
             f"seçildi · Micro AUROC {s['micro_auroc']:.3f} · Macro AUROC {s['macro_auroc']:.3f} · "
             f"Micro F1 {s['micro_f1']:.3f} · Macro F1 {s['macro_f1']:.3f} "
             f"(sabit 0.5 eşiğinde Micro F1 {res['summary_at_0.5']['micro_f1']:.3f})",
             ha="center", va="top", fontsize=11.5, color="#444")

    # (a) ROC
    ax = fig.add_subplot(gs[0, 0])
    for c in order:
        j = classes.index(c)
        fpr, tpr, _ = roc_curve(y[:, j], p[:, j])
        ax.plot(fpr, tpr, color=colors[c], lw=1.5, alpha=0.9, label=f"{SHORT[c]} ({pc[c]['auroc']:.3f})")
    fpr, tpr, _ = roc_curve(y.ravel(), p.ravel())
    ax.plot(fpr, tpr, color="black", lw=3.0, label=f"Micro-ortalama ({s['micro_auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set_xlabel("Yanlış Pozitif Oranı (1 − Özgüllük)")
    ax.set_ylabel("Doğru Pozitif Oranı (Duyarlılık)")
    ax.set_title("(a) Sınıf Bazlı ROC Eğrileri (AUROC)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", ncol=2, frameon=True, framealpha=0.92)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.25)

    # (b) PR
    ax = fig.add_subplot(gs[0, 1])
    order_pr = sorted(classes, key=lambda c: -pc[c]["auprc"])
    for c in order_pr:
        j = classes.index(c)
        pr, rc, _ = precision_recall_curve(y[:, j], p[:, j])
        ax.plot(rc, pr, color=colors[c], lw=1.5, alpha=0.9, label=f"{SHORT[c]} ({pc[c]['auprc']:.3f})")
    pr, rc, _ = precision_recall_curve(y.ravel(), p.ravel())
    micro_ap = average_precision_score(y.ravel(), p.ravel())
    ax.plot(rc, pr, color="black", lw=3.0, label=f"Micro-ortalama ({micro_ap:.3f})")
    ax.set_xlabel("Duyarlılık (Recall)")
    ax.set_ylabel("Kesinlik (Precision)")
    ax.set_title("(b) Sınıf Bazlı Precision–Recall Eğrileri (AUPRC)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", ncol=2, frameon=True, framealpha=0.92)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.25)

    # (c) heatmap
    ax = fig.add_subplot(gs[1, 0])
    hm_order = sorted(classes, key=lambda c: -pc[c]["support_test"])
    cols = ["auroc", "auprc", "precision", "recall", "f1"]
    col_lbl = ["AUROC", "AUPRC", "Precision", "Recall", "F1"]
    M = np.array([[pc[c][k] for k in cols] for c in hm_order])
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", fontsize=9,
                    color="black" if 0.25 < M[i, k] < 0.8 else "white", fontweight="bold")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(col_lbl, fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(hm_order)))
    ax.set_yticklabels([f"{SHORT[c]}  (n={pc[c]['support_test']})" for c in hm_order], fontsize=9.2)
    ax.set_title("(c) Sınıf Bazlı Metrikler (doğrulama eşikleriyle, destek sayısına göre sıralı)",
                 fontsize=12.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=8)

    # (d) long tail
    ax = fig.add_subplot(gs[1, 1])
    for c in classes:
        sx, sy = pc[c]["support_test"], pc[c]["auroc"]
        ax.scatter(sx, sy, s=200 + 2600 * pc[c]["auprc"], color=colors[c], alpha=0.75, edgecolor="#333", lw=0.8)
        dy = {"Pleural Other": -0.024, "Lung Opacity": -0.024, "Support Devices": -0.032,
              "Pleural Effusion": 0.022, "Enlarged Cardiomediastinum": 0.022}.get(c, 0.018)
        ax.text(sx * 1.06, sy + dy, SHORT[c], fontsize=8.6, va="center")
    xs = np.array([pc[c]["support_test"] for c in classes])
    ys = np.array([pc[c]["auroc"] for c in classes])
    rho = np.corrcoef(np.log(xs), ys)[0, 1]
    coef = np.polyfit(np.log(xs), ys, 1)
    xx = np.linspace(xs.min() * 0.9, xs.max() * 1.1, 100)
    ax.plot(xx, np.polyval(coef, np.log(xx)), "--", color="#d62728", lw=1.6,
            label=f"log-doğrusal eğilim (Pearson r = {rho:.2f})")
    ax.axhline(0.5, color="#999", ls=":", lw=1)
    ax.text(xs.max() * 1.8, 0.506, "rastgele sınıflandırıcı (AUROC = 0.5)", fontsize=8, color="#777",
            va="bottom", ha="right")
    ax.axvspan(xs.min() * 0.85, 100, color="#fdd", alpha=0.45, zorder=0)
    ax.text(48, 0.895, "Nadir sınıflar (n < 100)", fontsize=9.5, color="#b71c1c", fontweight="bold", ha="center")
    ax.set_xscale("log")
    ax.set_xlim(xs.min() * 0.85, xs.max() * 1.9)
    ax.set_ylim(0.44, 0.92)
    ax.set_xlabel("Test setindeki pozitif örnek sayısı (log ölçek)")
    ax.set_ylabel("AUROC")
    ax.set_title("(d) Uzun-Kuyruk Analizi: Sınıf Desteği vs. AUROC (balon = AUPRC)", fontsize=12.5,
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25, which="both")

    p_out = OUT / "07_multilabel_classification.png"
    fig.savefig(p_out, dpi=300, bbox_inches="tight", facecolor="white")
    print("[✓]", p_out, f"(log-support vs AUROC r={rho:.3f})")


if __name__ == "__main__":
    main()
