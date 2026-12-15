#!/usr/bin/env python3
"""
Publication-Quality Figure Generator for MIMIC-CXR BLIP-RAMT + ViT-GHFE Training & Benchmarks.
Generates:
  1. outputs/plots/01_phase1_loss_convergence.png: Multi-task Loss and Validation curves
  2. outputs/plots/02_phase2_scst_reward_progress.png: SCST RL reward and composite metrics
  3. outputs/plots/03_benchmark_vs_ramt_paper.png: Full side-by-side comparison with Zhang et al. (IEEE TMM 2024)
  4. outputs/plots/04_subgroup_analysis.png: Normal vs Pathological performance breakdown
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure writable matplotlib cache dir
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Set high-quality plotting style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 15,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
})


def plot_phase1_convergence():
    csv_path = BASE_DIR / "outputs" / "metrics" / "training" / "blip_ghfe_ramt_history.csv"
    if not csv_path.exists():
        print(f"[!] Warning: {csv_path} not found.")
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

    # 1. Total Train vs Val Loss
    epochs = df["epoch"].values
    axes[0].plot(epochs, df["train_loss"], marker="o", color="#1f77b4", label="Eğitim Kaybı (Train Loss)")
    axes[0].plot(epochs, df["val_loss"], marker="s", color="#d62728", label="Doğrulama Kaybı (Val Loss)")
    axes[0].set_title("A. Toplam Eğitim ve Doğrulama Kaybı", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Kayıp (Loss)")
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. Multi-Task Loss Components
    axes[1].plot(epochs, df["sup_loss"], marker="o", color="#2ca02c", label=r"Denetimli Kayıp ($L_s$)")
    axes[1].plot(epochs, df["mlc_loss"], marker="^", color="#9467bd", label=r"14-Hastalık Graf Kaybı ($L_{mlc}$)")
    axes[1].plot(epochs, df["feat_loss"], marker="v", color="#ff7f0e", label=r"Hibrit Öznitelik Tutarlılığı ($L_i$)")
    axes[1].plot(epochs, df["cons_loss"], marker="d", color="#8c564b", label=r"Toplam Tutarlılık ($L_r + \beta L_i$)")
    axes[1].set_title("B. Çoklu-Görev Kayıp Bileşenleri", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Bileşen Kayıp")
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3. Validation Generation Metrics
    axes[2].plot(epochs, df["val_rouge_l"], marker="o", color="#e377c2", label="Val ROUGE-L (%)")
    axes[2].plot(epochs, df["val_bleu_4"], marker="s", color="#17becf", label="Val BLEU-4 (%)")
    axes[2].plot(epochs, df["val_clinical_f1"], marker="D", color="#bcbd22", label="Val Klinik F1 (%)")
    axes[2].set_title("C. Doğrulama Metrikleri Seyri", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Başarı Skoru (%)")
    axes[2].set_xticks(epochs)
    axes[2].legend(frameon=True)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Faz-1: Yarı-Denetimli BLIP-RAMT + ViT-GHFE Eğitim ve Yakınsama Grafikleri (MIMIC-CXR)", fontweight="bold", y=1.02)
    plt.tight_layout()
    out_file = PLOTS_DIR / "01_phase1_loss_convergence.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {out_file}")


def plot_phase2_scst_progress():
    csv_path = BASE_DIR / "outputs" / "metrics" / "training" / "blip_frontal_scst_history.csv"
    if not csv_path.exists():
        print(f"[!] Warning: {csv_path} not found.")
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    epochs = df["epoch"].values

    # 1. SCST Reward
    axes[0].bar(epochs, df["avg_reward"], color=["#3498db", "#2ecc71"], width=0.4, edgecolor="black", alpha=0.85)
    axes[0].set_title("A. Ortalama SCST Pekiştirmeli Öğrenme Ödülü", fontweight="bold")
    axes[0].set_xlabel("SCST Epoch")
    axes[0].set_ylabel("Ortalama Ödül (Reward)")
    axes[0].set_xticks(epochs)
    axes[0].set_ylim(0, max(df["avg_reward"]) * 1.3)
    for i, v in enumerate(df["avg_reward"]):
        axes[0].text(epochs[i], v + 0.008, f"+{v:.4f}", ha="center", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5, axis="y")

    # 2. Validation Metrics Evolution
    axes[1].plot(epochs, df["val_clinical_f1"], marker="D", color="#e74c3c", label="Val Klinik-F1 (%)")
    axes[1].plot(epochs, df["val_rouge_l"], marker="o", color="#9b59b6", label="Val ROUGE-L (%)")
    axes[1].plot(epochs, df["val_composite"], marker="s", color="#f39c12", label="Val Bileşik Skor (%)")
    axes[1].plot(epochs, df["val_bleu_4"], marker="^", color="#1abc9c", label="Val BLEU-4 (%)")
    axes[1].set_title("B. Doğrulama Metrikleri ve Bileşik Skor", fontweight="bold")
    axes[1].set_xlabel("SCST Epoch")
    axes[1].set_ylabel("Skor (%)")
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Faz-2: CIDEr-D + Klinik F1 SCST (Pekiştirmeli Öğrenme) İlerlemesi", fontweight="bold", y=1.02)
    plt.tight_layout()
    out_file = PLOTS_DIR / "02_phase2_scst_reward_progress.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {out_file}")


def plot_benchmark_vs_paper():
    metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "Klinik P", "Klinik R", "Klinik F1"]
    paper_scores = [35.80, 22.10, 14.80, 10.60, 15.30, 28.90, 36.20, 30.40, 30.90]
    our_scores   = [35.85, 22.97, 16.09, 11.21, 45.51, 29.13, 42.02, 69.54, 52.39]

    x = np.arange(len(metrics))
    width = 0.38

    fig, ax = plt.subplots(figsize=(15, 6.5), dpi=300)
    rects1 = ax.bar(x - width/2, paper_scores, width, label="Referans RAMT Makalesi (Zhang et al., IEEE TMM 2024)", color="#7f8c8d", edgecolor="black", alpha=0.85)
    rects2 = ax.bar(x + width/2, our_scores, width, label="Önerilen Model (BLIP-RAMT + ViT-GHFE)", color="#2980b9", edgecolor="black", alpha=0.95)

    ax.set_ylabel("Skor (%)", fontweight="bold")
    ax.set_title("MIMIC-CXR Test Benchmark: Referans RAMT Makalesi vs. Bizim Modelimiz", fontweight="bold", fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.legend(frameon=True, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax.set_ylim(0, 80)

    # Add score labels on bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color="#555")

    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a5276")

    # Add delta annotations for key jumps
    deltas = [f"+{o - p:.1f}" for o, p in zip(our_scores, paper_scores)]
    for i, d in enumerate(deltas):
        ax.text(x[i] + width/2, our_scores[i] + 5.5, d, ha="center", va="bottom", fontsize=8, color="#27ae60", fontweight="bold")

    plt.tight_layout()
    out_file = PLOTS_DIR / "03_benchmark_vs_ramt_paper.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {out_file}")


def plot_subgroup_analysis():
    categories = ["Macro BLEU-1", "Macro BLEU-4", "Macro ROUGE-L", "Klinik F1 (CE)"]
    normal_scores = [35.94, 14.69, 35.76, 86.00]
    pathological_scores = [25.25, 5.32, 22.50, 37.13]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    rects1 = ax.bar(x - width/2, normal_scores, width, label="Sağlıklı / Normal Vakalar (n=50)", color="#27ae60", edgecolor="black", alpha=0.88)
    rects2 = ax.bar(x + width/2, pathological_scores, width, label="Patolojik / Hastalıklı Vakalar (n=50)", color="#e67e22", edgecolor="black", alpha=0.88)

    ax.set_ylabel("Skor (%)", fontweight="bold")
    ax.set_title("Alt Grup Analizi: Sağlıklı vs. Patolojik Vakalar (MIMIC-CXR)", fontweight="bold", fontsize=13, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax.set_ylim(0, 100)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_file = PLOTS_DIR / "04_subgroup_analysis.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved: {out_file}")


def main():
    print("[*] Generating Publication-Quality Figures for Medical Report Generation Project...")
    plot_phase1_convergence()
    plot_phase2_scst_progress()
    plot_benchmark_vs_paper()
    plot_subgroup_analysis()
    print(f"[✓] All 4 plots successfully generated in {PLOTS_DIR}!")


if __name__ == "__main__":
    main()

