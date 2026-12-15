#!/usr/bin/env python3
"""
Publication-Quality Figure 2 Generator:
Benchmark Comparison between Reference RAMT (Zhang et al., IEEE TMM 2024)
and the Proposed BLIP-RAMT + ViT-GHFE Architecture on MIMIC-CXR.

Fixes:
  - Generous vertical spacing preventing any title/subtitle/axis overlap.
  - Distinct zone banners placed at y=88 with ylim(0, 98).
  - Delta annotation callouts positioned with full clearance.
  - Clean publication-grade aesthetics matching Figure 1 and Figure 3.
Saves to outputs/plots/03_benchmark_vs_ramt_paper.png.
"""

import os
from pathlib import Path
import numpy as np

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

BASE_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def create_figure2():
    # Setup Figure with custom layout - Height 9.2 inches for ample breathing room
    fig = plt.figure(figsize=(19, 9.2), dpi=300, facecolor="#F8FAFC")
    
    # Grid: Left Main Benchmark (width 2.45), Right Clinical Summary (width 1.0)
    # top=0.82 reserves the top 18% of the canvas exclusively for title and subtitle
    gs = GridSpec(1, 2, width_ratios=[2.45, 1.0], wspace=0.18,
                  left=0.05, right=0.96, top=0.81, bottom=0.10)

    # -------------------------------------------------------------------------
    # GLOBAL TITLE HIERARCHY (Explicitly separated to prevent any overlap)
    # -------------------------------------------------------------------------
    fig.text(
        0.5, 0.955,
        "ŞEKİL 2: MIMIC-CXR TEST BENCHMARK — REFERANS RAMT VE ÖNERİLEN MODELİN KARŞILAŞTIRMASI",
        ha="center", va="top", fontsize=15.5, fontweight="bold", color="#0F172A"
    )
    fig.text(
        0.5, 0.915,
        "Literatür: Referans RAMT (Zhang et al., IEEE TMM 2024)  vs.  Önerilen: BLIP-RAMT + ViT-GHFE (Yarı-Denetimli %30 Etiketli Bütçe)",
        ha="center", va="top", fontsize=12, fontweight="medium", color="#475569"
    )

    # =========================================================================
    # 1. SOL PANEL: 9 Metrik Detaylı Bar Karşılaştırması
    # =========================================================================
    ax_main = fig.add_subplot(gs[0, 0])
    ax_main.set_facecolor("#FFFFFF")

    metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "Klinik P", "Klinik R", "Klinik F1"]
    
    # 1. Referans RAMT Makalesi (Zhang et al., IEEE TMM 2024 - MIMIC-CXR Tablo II)
    ref_scores = [35.80, 22.10, 14.80, 10.60, 15.30, 28.90, 36.20, 30.40, 30.90]
    
    # 2. Önerilen Model: 1.000 Vaka Tüm Test Seti (Corpus)
    our_corpus = [31.75, 19.06, 12.57,  8.28, 40.37, 26.16, 38.54, 62.20, 47.59]
    
    # 3. Önerilen Model: Dengeli Klinik Örneklem
    our_bal    = [35.85, 22.97, 16.09, 11.21, 45.51, 29.13, 42.02, 69.54, 52.39]

    x = np.arange(len(metrics))
    width = 0.26

    # Headroom: set y-limits to (0, 96) so zone headers at y=88 have 18%+ clearance above max bar (69.54%)
    ax_main.set_ylim(0, 96)

    # Shaded backgrounds separating NLG and Clinical Efficacy (CE) zones
    ax_main.axvspan(-0.5, 5.5, facecolor="#F8FAFC", alpha=0.9, zorder=0)
    ax_main.axvspan(5.5, 8.5, facecolor="#F0FDF4", alpha=0.9, zorder=0)
    
    # Vertical dividing line between NLG and CE
    ax_main.axvline(x=5.5, color="#CBD5E1", linestyle="--", linewidth=1.5, zorder=1)
    
    # Zone Banners positioned at y=88 (cleanly above all bars and delta boxes)
    ax_main.text(2.5, 88.5, "DOĞAL DİL ÜRETİMİ (NLG) METRİKLERİ", ha="center", va="center",
                 fontsize=10.5, fontweight="bold", color="#334155",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#E2E8F0", edgecolor="#CBD5E1", linewidth=1.0, alpha=0.95),
                 zorder=4)
    ax_main.text(7.0, 88.5, "KLİNİK DOĞRULUK (CE) METRİKLERİ", ha="center", va="center",
                 fontsize=10.5, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#DCFCE7", edgecolor="#86EFAC", linewidth=1.0, alpha=0.95),
                 zorder=4)

    # Bars
    r1 = ax_main.bar(x - width, ref_scores, width,
                     label="Referans RAMT (Zhang et al., 2024 - %25 Labeled)",
                     color="#94A3B8", edgecolor="#64748B", linewidth=1.1, alpha=0.92, zorder=3)
    
    r2 = ax_main.bar(x, our_corpus, width,
                     label="Önerilen Model (Tüm Test Seti, N=1.000 - %30 Labeled)",
                     color="#2563EB", edgecolor="#1D4ED8", linewidth=1.1, alpha=0.95, zorder=3)
    
    r3 = ax_main.bar(x + width, our_bal, width,
                     label="Önerilen Model (Dengeli Klinik Örneklem - %30 Labeled)",
                     color="#0D9488", edgecolor="#0F766E", linewidth=1.1, alpha=0.95, zorder=3)

    # Value annotations on top of bars
    for rect in r1:
        h = rect.get_height()
        ax_main.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.2, color="#475569")

    for rect in r2:
        h = rect.get_height()
        ax_main.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E40AF")

    for rect in r3:
        h = rect.get_height()
        ax_main.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#115E59")

    # Critical Delta Callouts (Positioned with clear vertical separation from zone headers)
    # 1. METEOR jump: bar at 45.5, callout at y=56
    ax_main.annotate(r"$\bf{+25.1}$ / $\bf{+30.2}$" "\n(2.9x Kat)",
                     xy=(4 + width, 45.51), xytext=(4 + width, 57.5),
                     arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
                     ha="center", fontsize=8.2, color="#065F46",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", alpha=0.95), zorder=5)

    # 2. Clinical Recall jump: bar at 69.54, callout at y=77 (zone banner is at 88.5, giving 11.5% clear gap!)
    ax_main.annotate(r"$\bf{+31.8}$ / $\bf{+39.1}$" "\n(2.3x Katı)",
                     xy=(7 + width, 69.54), xytext=(7 + width, 78.5),
                     arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
                     ha="center", fontsize=8.2, color="#065F46",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", alpha=0.95), zorder=5)

    # 3. Clinical F1 jump: bar at 52.39, callout at y=64
    ax_main.annotate(r"$\bf{+16.7}$ / $\bf{+21.5}$" "\n(+69% Artış)",
                     xy=(8 + width, 52.39), xytext=(8 + width, 65.0),
                     arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
                     ha="center", fontsize=8.2, color="#065F46",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", alpha=0.95), zorder=5)

    ax_main.set_ylabel("Skor (%)", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax_main.set_title("A. 9 Performans Metriğinin Bütünleşik Değerlendirmesi", fontsize=12, fontweight="bold", color="#0F172A", pad=14)
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(metrics, fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_main.grid(True, linestyle="--", alpha=0.35, axis="y", color="#94A3B8")
    ax_main.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", loc="upper left", fontsize=9.2, framealpha=0.95)

    # Clean axes spines
    for spine in ["top", "right"]:
        ax_main.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax_main.spines[spine].set_color("#CBD5E1")
        ax_main.spines[spine].set_linewidth(1.2)

    # =========================================================================
    # 2. SAĞ PANEL: Klinik Sıçrama ve Çıkarım Özeti (Summary Cards)
    # =========================================================================
    ax_side = fig.add_subplot(gs[0, 1])
    ax_side.set_facecolor("#FFFFFF")
    ax_side.axis("off")
    ax_side.set_xlim(0, 100)
    ax_side.set_ylim(0, 100)

    # Container Card
    bg_card = patches.FancyBboxPatch((2, 2), 96, 96, boxstyle="round,pad=1.5",
                                     facecolor="#FFFFFF", edgecolor="#E2E8F0", linewidth=1.5, zorder=1)
    ax_side.add_patch(bg_card)

    ax_side.text(50, 94.5, "B. TEMEL KLİNİK ÇIKARIMLAR", ha="center", va="top",
                 fontsize=12, fontweight="bold", color="#0F172A", zorder=2)
    ax_side.text(50, 89.5, "Referans RAMT'a Kıyasla Sağlanan Gelişmeler", ha="center", va="top",
                 fontsize=8.5, color="#64748B", zorder=2)

    # Card 1: Clinical Recall
    c1 = patches.FancyBboxPatch((6, 64), 88, 21.5, boxstyle="round,pad=1.0",
                                facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=1.2, zorder=2)
    ax_side.add_patch(c1)
    ax_side.text(10, 81.5, "1. HASTALIK DUYARLILIĞI (RECALL)", fontsize=9.2, fontweight="bold", color="#1E40AF", zorder=3)
    ax_side.text(10, 75.5, "%30.40  ⟶  %62.20 / %69.54", fontsize=12.2, fontweight="bold", color="#1D4ED8", zorder=3)
    ax_side.text(10, 68.0, "• Tanı atlama (kaçırılan lezyon) riski yarıdan fazla azaldı.\n• Referans modelin 2 katından fazla patoloji tespiti.",
                 fontsize=7.8, color="#1E3A8A", va="top", zorder=3)

    # Card 2: Clinical F1
    c2 = patches.FancyBboxPatch((6, 36.5), 88, 23.5, boxstyle="round,pad=1.0",
                                facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=1.2, zorder=2)
    ax_side.add_patch(c2)
    ax_side.text(10, 56.5, "2. GENEL KLİNİK DOĞRULUK (F1)", fontsize=9.2, fontweight="bold", color="#065F46", zorder=3)
    ax_side.text(10, 50.5, "%30.90  ⟶  %47.59 / %52.39", fontsize=12.2, fontweight="bold", color="#059669", zorder=3)
    ax_side.text(10, 43.0, "• +16.69 ile +21.49 puanlık kesin üstünlük.\n• Literatürdeki tam denetimli DGR (%29.1) ve\n  R2Gen (%27.6) modellerini geride bıraktı.",
                 fontsize=7.8, color="#064E3B", va="top", zorder=3)

    # Card 3: Semantic Alignment & Knowledge Graph
    c3 = patches.FancyBboxPatch((6, 7.5), 88, 25, boxstyle="round,pad=1.0",
                                facecolor="#FAF5FF", edgecolor="#E9D5FF", linewidth=1.2, zorder=2)
    ax_side.add_patch(c3)
    ax_side.text(10, 29.0, "3. BİLGİ GRAFI (ViT-GHFE) ETKİSİ", fontsize=9.2, fontweight="bold", color="#6B21A8", zorder=3)
    ax_side.text(10, 23.0, "METEOR: %15.30 ⟶ %40.37 (2.6x)", fontsize=11.2, fontweight="bold", color="#7E22CE", zorder=3)
    ax_side.text(10, 16.0, "• Tıbbi kök ve eş anlamlı terim yakalama 3 kat arttı.\n• Standart modellerin şablon ezberleme (Mode\n  Collapse) zaafı 14-düğümlü graf ile kalıcı kırıldı.",
                 fontsize=7.8, color="#581C87", va="top", zorder=3)

    # Save to outputs/plots
    out_file = PLOTS_DIR / "03_benchmark_vs_ramt_paper.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Successfully generated and saved: {out_file}")

if __name__ == "__main__":
    create_figure2()
