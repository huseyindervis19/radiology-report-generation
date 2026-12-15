#!/usr/bin/env python3
"""
Publication-Quality Figure 6 Generator:
Qualitative Case Studies & Chest X-Ray Report Comparisons on MIMIC-CXR.

Displays 3 real test cases from docs/ACADEMIC_REPORT_MIMIC_CXR_RAMT.md:
  1. s56863676: Healthy Control (Klinik F1: %100.0, ROUGE-L: %75.00, BLEU-4: %53.36)
  2. s55439624: Multi-Pathology (Atelectasis, Pleural Effusion, Support Devices - Klinik F1: %85.71)
  3. s51149151: Pulmonary Edema & Cardiomegaly (6/7 Clinical Findings Matched - Klinik F1: %85.71)
Saves to outputs/plots/05_qualitative_case_studies.png (300 DPI).
"""

import os
import textwrap
from pathlib import Path
from PIL import Image

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

BASE_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
IMG_DIR = BASE_DIR / "data" / "mimic" / "resized_images" / "256"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


CASES = [
    {
        "id": "VAKA 1 • s56863676",
        "badge": "SAĞLIKLI KONTROL",
        "badge_bg": "#CCFBF1",
        "badge_fg": "#0F766E",
        "accent": "#0D9488",
        "pred_bg": "#F0FDFA",
        "pred_border": "#99F6E4",
        "img": IMG_DIR / "8f9fbf79-79865172-849705cc-0872440a-3546fd57.jpg",
        "gt_text": (
            "pa and lateral views of the chest show no consolidation, pulmonary edema, "
            "pleural effusion or pneumothorax. the cardiomediastinal silhouette is normal. "
            "no acute cardiopulmonary process."
        ),
        "pred_text": (
            "pa and lateral views of the chest. the lungs are clear. there is no pleural "
            "effusion or pneumothorax. the cardiomediastinal silhouette is normal. heart size "
            "is normal. no acute cardiopulmonary process."
        ),
        "gt_labels": "['No Finding']",
        "pred_labels": "['No Finding']",
        "f1": "%100.0",
        "rouge": "%75.00",
        "bleu4": "%53.36",
        "summary": "Tam klinik uyum;\nsıfır halüsinasyon\n(False Positive = 0).",
    },
    {
        "id": "VAKA 2 • s55439624",
        "badge": "ÇOKLU PATOLOJİ",
        "badge_bg": "#FFEDD5",
        "badge_fg": "#9A3412",
        "accent": "#EA580C",
        "pred_bg": "#FFF7ED",
        "pred_border": "#FED7AA",
        "img": IMG_DIR / "ad41d9ed-37ff140e-afe872af-224a8477-f98ac392.jpg",
        "gt_text": (
            "as compared to the previous radiograph, all monitoring and support devices have "
            "been removed. bilateral pleural effusions of mild-to-moderate extent persist... "
            "mild retrocardiac atelectasis. no pneumothorax."
        ),
        "pred_text": (
            "as compared to the previous radiograph, in comparison with the study of the chest, "
            "a tube is in the right lower lung. low lung volumes with mild bibasilar atelectasis. "
            "opacity in the lower lung bases. there is a small right and left pleural effusion. "
            "there is no pneumothorax. the cardiomediastinal silhouette is normal..."
        ),
        "gt_labels": "['Atelectasis', 'Pleural Effusion', 'Support Devices']",
        "pred_labels": "['Atelectasis', 'Lung Opacity', 'Pleural Effusion', 'Support Devices']",
        "f1": "%85.71",
        "rouge": "%25.60",
        "bleu4": "%9.75",
        "summary": "3 temel patolojinin\n3'ü de eksiksiz\nyakalandı (3/3).",
    },
    {
        "id": "VAKA 3 • s51149151",
        "badge": "ÖDEM & KARDİYOMEGALİ",
        "badge_bg": "#DBEAFE",
        "badge_fg": "#1E40AF",
        "accent": "#2563EB",
        "pred_bg": "#EFF6FF",
        "pred_border": "#BFDBFE",
        "img": IMG_DIR / "7dfec85e-4b581518-685de8b9-85309be5-04b6a656.jpg",
        "gt_text": (
            "the patient is status post median sternotomy and cardiac valve replacement... "
            "prominence of the central pulmonary vasculature suggests pulmonary edema. "
            "left base retrocardiac opacity is seen..."
        ),
        "pred_text": (
            "as compared to the previous radiograph, in comparison with the study of the chest, "
            "a tube is in the right lower lung. low lung volumes with mild bibasilar atelectasis. "
            "opacity in the lower lung bases. there is mild pulmonary edema. there is a small "
            "right and left pleural effusion... mild cardiomegaly. left lower lobe pneumonia..."
        ),
        "gt_labels": "7 Klinik Bulgu (Ödem, Opasite, Efüzyon, Atelektazi, Destek Cihazı vb.)",
        "pred_labels": "['Atelectasis', 'Edema', 'Lung Opacity', 'Pleural Effusion', 'Pneumonia', 'Support Devices']",
        "f1": "%85.71",
        "rouge": "%23.40",
        "bleu4": "%6.45",
        "summary": "7 klinik bulgunun\n6'sı doğru tespit\nedildi (6/7).",
    },
]


def wrap(text, width=54):
    return "\n".join(textwrap.wrap(text, width=width))


def create_figure6():
    fig = plt.figure(figsize=(19, 13.2), dpi=300, facecolor="#F8FAFC")

    # Reserve top 11% for Title/Subtitle
    outer_gs = GridSpec(
        3, 1,
        hspace=0.14,
        left=0.03, right=0.97, top=0.88, bottom=0.03
    )

    fig.text(
        0.5, 0.965,
        "ŞEKİL 6: NİTELİKSEL VAKA ÇIKTILARI VE RADYOGRAFİ KARŞILAŞTIRMALARI (MIMIC-CXR)",
        ha="center", va="top", fontsize=16, fontweight="bold", color="#0F172A"
    )
    fig.text(
        0.5, 0.930,
        "Gerçek Radyolog Raporları (Ground Truth) ile Önerilen Modelin (BLIP-RAMT + ViT-GHFE) Ürettiği Raporların ve Klinik Etiketlerin Karşılaştırılması",
        ha="center", va="top", fontsize=11.5, color="#475569"
    )

    for row_idx, case in enumerate(CASES):
        row_gs = outer_gs[row_idx].subgridspec(
            1, 4,
            width_ratios=[0.95, 1.55, 1.65, 0.72],
            wspace=0.08
        )

        # ---------------------------------------------------------------------
        # COL 1: X-Ray Image + Case Header Badge
        # ---------------------------------------------------------------------
        ax_img = fig.add_subplot(row_gs[0, 0])
        ax_img.set_facecolor("#0F172A")
        if case["img"].exists():
            xray = Image.open(case["img"]).convert("L")
            ax_img.imshow(xray, cmap="gray")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_edgecolor(case["accent"])
            spine.set_linewidth(2.2)

        ax_img.set_title(
            f"{case['id']}",
            fontsize=10.5, fontweight="bold", color="#0F172A", pad=8
        )
        # Place status badge cleanly inside the bottom of the X-ray frame (zero inter-row overlap)
        ax_img.text(
            0.5, 0.04, case["badge"],
            transform=ax_img.transAxes,
            ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            color=case["badge_fg"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor=case["badge_bg"], edgecolor=case["accent"], linewidth=1.0, alpha=0.94)
        )

        # ---------------------------------------------------------------------
        # COL 2: Ground Truth Report Card
        # ---------------------------------------------------------------------
        ax_gt = fig.add_subplot(row_gs[0, 1])
        ax_gt.axis("off")
        ax_gt.set_xlim(0, 100)
        ax_gt.set_ylim(0, 100)

        gt_card = patches.FancyBboxPatch(
            (1, 2), 98, 96, boxstyle="round,pad=1.2",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.3, zorder=1
        )
        ax_gt.add_patch(gt_card)
        ax_gt.text(5, 92, "GERÇEK RADYOLOG RAPORU (GROUND TRUTH)", fontsize=9.5, fontweight="bold", color="#334155", va="top", zorder=2)
        ax_gt.plot([4, 96], [83, 83], color="#E2E8F0", lw=1.0, zorder=2)

        ax_gt.text(
            5, 78,
            f'"{wrap(case["gt_text"], width=55)}"',
            fontsize=9.1, color="#1E293B", va="top", linespacing=1.42, zorder=2
        )

        gt_lbl_box = patches.FancyBboxPatch(
            (4, 5), 92, 20, boxstyle="round,pad=0.8",
            facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.9, zorder=2
        )
        ax_gt.add_patch(gt_lbl_box)
        ax_gt.text(6, 22.0, "Klinik Etiketler (GT):", fontsize=8.3, fontweight="bold", color="#475569", va="top", zorder=3)
        ax_gt.text(6, 14.5, wrap(case["gt_labels"], width=58), fontsize=8.1, color="#0F172A", va="top", linespacing=1.28, zorder=3)

        # ---------------------------------------------------------------------
        # COL 3: Model Prediction Card
        # ---------------------------------------------------------------------
        ax_pred = fig.add_subplot(row_gs[0, 2])
        ax_pred.axis("off")
        ax_pred.set_xlim(0, 100)
        ax_pred.set_ylim(0, 100)

        pred_card = patches.FancyBboxPatch(
            (1, 2), 98, 96, boxstyle="round,pad=1.2",
            facecolor=case["pred_bg"], edgecolor=case["pred_border"], linewidth=1.5, zorder=1
        )
        ax_pred.add_patch(pred_card)
        ax_pred.text(
            5, 92,
            "ÖNERİLEN MODEL ÇIKTISI (BLIP-RAMT + ViT-GHFE)",
            fontsize=9.5, fontweight="bold", color=case["badge_fg"], va="top", zorder=2
        )
        ax_pred.plot([4, 96], [83, 83], color=case["pred_border"], lw=1.0, zorder=2)

        ax_pred.text(
            5, 78,
            f'"{wrap(case["pred_text"], width=58)}"',
            fontsize=8.9, color="#0F172A", va="top", linespacing=1.38, zorder=2
        )

        pred_lbl_box = patches.FancyBboxPatch(
            (4, 5), 92, 20, boxstyle="round,pad=0.8",
            facecolor="#FFFFFF", edgecolor=case["pred_border"], linewidth=0.9, zorder=2
        )
        ax_pred.add_patch(pred_lbl_box)
        ax_pred.text(6, 22.0, "Tahmin Edilen Klinik Etiketler:", fontsize=8.3, fontweight="bold", color=case["badge_fg"], va="top", zorder=3)
        ax_pred.text(6, 14.5, wrap(case["pred_labels"], width=62), fontsize=8.0, color="#0F172A", va="top", linespacing=1.28, zorder=3)

        # ---------------------------------------------------------------------
        # COL 4: Case Metrics Card
        # ---------------------------------------------------------------------
        ax_met = fig.add_subplot(row_gs[0, 3])
        ax_met.axis("off")
        ax_met.set_xlim(0, 100)
        ax_met.set_ylim(0, 100)

        met_card = patches.FancyBboxPatch(
            (2, 2), 96, 96, boxstyle="round,pad=1.2",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.3, zorder=1
        )
        ax_met.add_patch(met_card)
        ax_met.text(50, 92, "VAKA BAŞARIMI", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0F172A", zorder=2)
        ax_met.plot([10, 90], [83, 83], color="#E2E8F0", lw=1.0, zorder=2)

        # Highlight F1 Box
        f1_box = patches.FancyBboxPatch(
            (10, 58), 80, 20, boxstyle="round,pad=0.8",
            facecolor=case["badge_bg"], edgecolor=case["accent"], linewidth=1.2, zorder=2
        )
        ax_met.add_patch(f1_box)
        ax_met.text(50, 74.5, "Klinik F1", ha="center", va="top", fontsize=8.5, fontweight="bold", color=case["badge_fg"], zorder=3)
        ax_met.text(50, 66.5, case["f1"], ha="center", va="top", fontsize=15, fontweight="bold", color=case["badge_fg"], zorder=3)

        ax_met.text(50, 50, f"ROUGE-L:  {case['rouge']}", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#334155", zorder=2)
        ax_met.text(50, 40, f"BLEU-4:   {case['bleu4']}", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#334155", zorder=2)

        ax_met.plot([10, 90], [31, 31], color="#E2E8F0", lw=1.0, zorder=2)
        ax_met.text(
            50, 26, case["summary"],
            ha="center", va="top", fontsize=8.6, fontweight="bold", color="#475569", linespacing=1.35, zorder=2
        )

    out_file = PLOTS_DIR / "05_qualitative_case_studies.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Successfully generated and saved: {out_file}")


if __name__ == "__main__":
    create_figure6()
