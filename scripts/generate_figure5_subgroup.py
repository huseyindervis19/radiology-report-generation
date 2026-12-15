#!/usr/bin/env python3
"""
Publication-Quality Figure 5 Generator:
Subgroup Performance Analysis (Healthy/Normal vs. Pathological Cases)
for BLIP-RAMT + ViT-GHFE on MIMIC-CXR.

Visualizes:
  - Panel A: Subgroup comparison across Macro BLEU-1, Macro BLEU-4, Macro ROUGE-L,
             and Clinical F1 (Balanced Cohort: n=50 Normal vs. n=50 Pathological)
             with Baseline Mode-Collapse (%0.00 Pathological F1) callout.
  - Panel B: Full Test Set Validation (N=1,000: n=187 Normal vs. n=813 Pathological)
             and Clinical Safety Takeaways.
Saves to outputs/plots/04_subgroup_analysis.png (300 DPI).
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


def create_figure5():
    fig = plt.figure(figsize=(18.5, 8.8), dpi=300, facecolor="#F8FAFC")

    # Generous top margin (top=0.81) to guarantee zero overlap with title/subtitle
    gs = GridSpec(
        1, 2,
        width_ratios=[1.85, 1.0],
        wspace=0.18,
        left=0.055, right=0.96, top=0.81, bottom=0.10
    )

    # -------------------------------------------------------------------------
    # GLOBAL TITLE HIERARCHY
    # -------------------------------------------------------------------------
    fig.text(
        0.5, 0.955,
        "ŞEKİL 5: SAĞLIKLI VE PATOLOJİK VAKALARDA ALT GRUP BAŞARIM ANALİZİ (MIMIC-CXR)",
        ha="center", va="top", fontsize=15.5, fontweight="bold", color="#0F172A"
    )
    fig.text(
        0.5, 0.915,
        "Önerilen Model (BLIP-RAMT + ViT-GHFE): Normal Vakalarda Halüsinasyon Önleme ve Patolojik Vakalarda Şablon Çöküşünü Kırma Performansı",
        ha="center", va="top", fontsize=11.5, fontweight="normal", color="#475569"
    )

    # =========================================================================
    # PANEL A: Dengeli Klinik Kohort Alt Grup Bar Karşılaştırması (Tablo 3)
    # =========================================================================
    ax_main = fig.add_subplot(gs[0, 0])
    ax_main.set_facecolor("#FFFFFF")

    categories = ["Macro BLEU-1", "Macro BLEU-4", "Macro ROUGE-L", "Klinik F1 (CE)"]
    normal_scores = [35.94, 14.69, 35.76, 86.00]
    pathological_scores = [25.25, 5.32, 22.50, 37.13]

    x = np.arange(len(categories))
    width = 0.34

    ax_main.set_ylim(0, 108)
    ax_main.set_xlim(-0.5, 3.72)

    # Subtle shaded zones: NLG (0..2.5) vs Clinical Efficacy (2.5..3.72)
    ax_main.axvspan(-0.5, 2.5, facecolor="#F8FAFC", alpha=0.85, zorder=0)
    ax_main.axvspan(2.5, 3.72, facecolor="#EFF6FF", alpha=0.75, zorder=0)
    ax_main.axvline(x=2.5, color="#CBD5E1", linestyle="--", linewidth=1.4, zorder=1)

    ax_main.text(
        1.0, 99.5, "DİLSEL KALİTE (NLG) METRİKLERİ",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E2E8F0", edgecolor="#CBD5E1", alpha=0.95),
        zorder=4
    )
    ax_main.text(
        3.11, 99.5, "KLİNİK DOĞRULUK",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#DBEAFE", edgecolor="#93C5FD", alpha=0.95),
        zorder=4
    )

    rects1 = ax_main.bar(
        x - width / 2, normal_scores, width,
        label="Sağlıklı / Normal Vakalar (n=50)",
        color="#0D9488", edgecolor="#0F766E", linewidth=1.1, alpha=0.94, zorder=3
    )
    rects2 = ax_main.bar(
        x + width / 2, pathological_scores, width,
        label="Patolojik / Hastalıklı Vakalar (n=50)",
        color="#EA580C", edgecolor="#C2410C", linewidth=1.1, alpha=0.94, zorder=3
    )

    # Bar value labels
    for rect in rects1:
        h = rect.get_height()
        ax_main.annotate(
            f"%{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F766E"
        )

    for rect in rects2:
        h = rect.get_height()
        ax_main.annotate(
            f"%{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#C2410C"
        )

    # Callout highlighting Mode Collapse broken on Pathological F1
    ax_main.annotate(
        "Grafsız Modeller:\n%0.00\n(Mode Collapse Kırıldı:\n+37.13 Puan)",
        xy=(3 + width / 2, 43.2),
        xytext=(3.34, 62.5),
        arrowprops=dict(arrowstyle="->", color="#C2410C", lw=1.6),
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=1.1, alpha=0.97),
        zorder=5
    )

    ax_main.set_ylabel("Başarı Skoru (%)", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax_main.set_title(
        "A. Dengeli Klinik Örneklem Alt Grup Karşılaştırması (n=100: 50 Normal / 50 Patolojik)",
        fontsize=11.8, fontweight="bold", color="#0F172A", pad=14
    )
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(categories, fontsize=10.5, fontweight="bold", color="#1E293B")
    ax_main.grid(True, linestyle="--", alpha=0.35, axis="y", color="#94A3B8")
    ax_main.legend(
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=9.5, framealpha=0.96
    )

    for spine in ["top", "right"]:
        ax_main.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax_main.spines[spine].set_color("#CBD5E1")
        ax_main.spines[spine].set_linewidth(1.2)

    # =========================================================================
    # PANEL B: 1.000 Vakalık Tüm Test Seti Doğrulaması & Klinik Çıkarımlar
    # =========================================================================
    ax_side = fig.add_subplot(gs[0, 1])
    ax_side.set_facecolor("#FFFFFF")
    ax_side.axis("off")
    ax_side.set_xlim(0, 100)
    ax_side.set_ylim(0, 100)

    # Outer Container Card
    bg_card = patches.FancyBboxPatch(
        (2, 2), 96, 96, boxstyle="round,pad=1.5",
        facecolor="#FFFFFF", edgecolor="#E2E8F0", linewidth=1.5, zorder=1
    )
    ax_side.add_patch(bg_card)

    ax_side.text(
        50, 94.5, "B. KLİNİK GÜVENİLİRLİK VE ÖLÇEK ANALİZİ",
        ha="center", va="top", fontsize=11.5, fontweight="bold", color="#0F172A", zorder=2
    )
    ax_side.text(
        50, 89.5, "Dengeli Örneklem (n=100) ve Tüm Test Seti (N=1.000) Tutarlılığı",
        ha="center", va="top", fontsize=8.4, color="#64748B", zorder=2
    )

    # Card 1: Full 1,000-case Verification
    c1 = patches.FancyBboxPatch(
        (6, 62.5), 88, 22.5, boxstyle="round,pad=1.0",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=2
    )
    ax_side.add_patch(c1)
    ax_side.text(10, 81.5, "1. TÜM TEST SETİ DOĞRULAMASI (N=1.000)", fontsize=9.3, fontweight="bold", color="#0F172A", zorder=3)
    ax_side.text(10, 75.5, "Normal (n=187):  %85.56 Klinik F1   |   %36.14 ROUGE-L", fontsize=9.5, fontweight="bold", color="#0F766E", zorder=3)
    ax_side.text(10, 70.0, "Patolojik (n=813): %32.84 Klinik F1  |   %23.86 ROUGE-L", fontsize=9.5, fontweight="bold", color="#C2410C", zorder=3)
    ax_side.text(10, 64.5, "• Model büyük ölçekli test setinde de kararlılığını korumuştur.", fontsize=7.9, color="#475569", zorder=3)

    # Card 2: Healthy Specificity
    c2 = patches.FancyBboxPatch(
        (6, 34.5), 88, 23.5, boxstyle="round,pad=1.0",
        facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=1.2, zorder=2
    )
    ax_side.add_patch(c2)
    ax_side.text(10, 54.5, "2. SAĞLIKLI VAKALARDA HALÜSİNASYON ÖNLEME", fontsize=9.3, fontweight="bold", color="#0F766E", zorder=3)
    ax_side.text(10, 48.2, "Klinik F1: %86.00   |   BLEU-4: %14.69", fontsize=11.5, fontweight="bold", color="#0D9488", zorder=3)
    ax_side.text(
        10, 42.5,
        "• Sağlıklı grafilerde gereksiz patoloji uydurma (False Positive)\n  eğilimi engellenerek yüksek klinik özgüllük sağlanmıştır.",
        fontsize=8.0, color="#115E59", va="top", zorder=3
    )

    # Card 3: Pathological Sensitivity
    c3 = patches.FancyBboxPatch(
        (6, 6.5), 88, 23.5, boxstyle="round,pad=1.0",
        facecolor="#FFF7ED", edgecolor="#FED7AA", linewidth=1.2, zorder=2
    )
    ax_side.add_patch(c3)
    ax_side.text(10, 26.5, "3. PATOLOJİK VAKALARDA ŞABLON ÇÖKÜŞÜNÜ KIRMA", fontsize=9.3, fontweight="bold", color="#9A3412", zorder=3)
    ax_side.text(10, 20.2, "Klinik F1: %0.00 (Temel) ⟶ %37.13 (Önerilen)", fontsize=10.8, fontweight="bold", color="#EA580C", zorder=3)
    ax_side.text(
        10, 14.5,
        "• ViT-GHFE bilgi grafı sayesinde karmaşık ve çoklu lezyonlar\n  doğru anatomik terimlerle rapor metnine aktarılmıştır.",
        fontsize=8.0, color="#7C2D12", va="top", zorder=3
    )

    out_file = PLOTS_DIR / "04_subgroup_analysis.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Successfully generated and saved: {out_file}")


if __name__ == "__main__":
    create_figure5()
