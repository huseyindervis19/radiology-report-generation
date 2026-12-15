#!/usr/bin/env python3
"""
Publication-Quality Extra Qualitative Case Studies Figure Generator:
Displays 3 additional real MIMIC-CXR test cases evaluated with
checkpoints/blip_ramt_mimic_frontal_semisup/best_teacher:
  1. s59679912: Healthy Control (Klinik F1: %100.0, ROUGE-L: %62.86, BLEU-4: %31.76)
  2. s51973398: Multi-Pathology & Support Devices (4/4 GT Findings Matched - Klinik F1: %72.73)
  3. s53349315: Cardiomegaly, Edema, Effusion & Pneumonia (4/4 GT Findings Matched - Klinik F1: %72.73)
Saves to outputs/plots/06_qualitative_case_studies_extra.png (300 DPI).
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
        "id": "VAKA 4 • s59679912",
        "badge": "SAĞLIKLI KONTROL",
        "badge_bg": "#CCFBF1",
        "badge_fg": "#0F766E",
        "accent": "#0D9488",
        "pred_bg": "#F0FDFA",
        "pred_border": "#99F6E4",
        "img": IMG_DIR / "7bb1489a-8a1608bf-dd695aa9-4800f279-f6121b39.jpg",
        "gt_text": (
            "pa and lateral views of the chest provided. there is no focal consolidation, "
            "effusion, or pneumothorax. the cardiomediastinal silhouette is normal. imaged "
            "osseous structures are intact. no free air below the right hemidiaphragm is seen. "
            "no acute intrathoracic process."
        ),
        "pred_text": (
            "pa and lateral views of the chest. the lungs are clear. there is no pleural "
            "effusion or pneumothorax. the cardiomediastinal silhouette is normal. heart size "
            "is normal. no acute cardiopulmonary process."
        ),
        "gt_labels": "['No Finding']",
        "pred_labels": "['No Finding']",
        "f1": "%100.0",
        "rouge": "%62.86",
        "bleu4": "%31.76",
        "summary": "Tam klinik uyum;\nsıfır halüsinasyon\n(False Positive = 0).",
    },
    {
        "id": "VAKA 5 • s51973398",
        "badge": "ÇOKLU PATOLOJİ & TÜP",
        "badge_bg": "#FFEDD5",
        "badge_fg": "#9A3412",
        "accent": "#EA580C",
        "pred_bg": "#FFF7ED",
        "pred_border": "#FED7AA",
        "img": IMG_DIR / "f542df34-ac601da2-4c85abbf-5d8ab72a-3540a9da.jpg",
        "gt_text": (
            "in comparison with the study of , there is again increasing an cardiac size with "
            "mild elevation of pulmonary venous pressure. retrocardiac opacification is consistent "
            "with volume loss in the left lower lobe associated with pleural effusion. a superimposed "
            "pneumonia would have to be considered. endotracheal and nasogastric tubes present."
        ),
        "pred_text": (
            "as compared to the previous radiograph, in comparison with the study of the chest, "
            "a tube is in the right lower lung. low lung volumes with mild bibasilar atelectasis. "
            "opacity in the lower lung bases. there is mild pulmonary edema. small bilateral pleural "
            "effusion. mild cardiomegaly. left lower lobe pneumonia."
        ),
        "gt_labels": "['Atelectasis', 'Pleural Effusion', 'Pneumonia', 'Support Devices']",
        "pred_labels": "['Atelectasis', 'Cardiomegaly', 'Edema', 'Lung Opacity', 'Pleural Effusion', 'Pneumonia', 'Support Devices']",
        "f1": "%72.73",
        "rouge": "%22.38",
        "bleu4": "%11.46",
        "summary": "4 temel patolojinin\n4'ü de eksiksiz\nyakalandı (4/4).",
    },
    {
        "id": "VAKA 6 • s53349315",
        "badge": "ÖDEM & KARDİYOMEGALİ",
        "badge_bg": "#DBEAFE",
        "badge_fg": "#1E40AF",
        "accent": "#2563EB",
        "pred_bg": "#EFF6FF",
        "pred_border": "#BFDBFE",
        "img": IMG_DIR / "79a55506-e0bf9af3-da7ae1bc-c7a767b0-577a7327.jpg",
        "gt_text": (
            "right pleural effusion, rul pneumonia, cardiomegaly, mild interstitial edema."
        ),
        "pred_text": (
            "as compared to the previous radiograph, in comparison with the study of the chest, "
            "a tube is in the right lower lung. low lung volumes with mild bibasilar atelectasis. "
            "there is mild pulmonary edema. there is a small right and left pleural effusion. "
            "cardiomediastinal silhouette is stable with mild cardiomegaly. left lower lobe pneumonia."
        ),
        "gt_labels": "['Cardiomegaly', 'Edema', 'Pleural Effusion', 'Pneumonia']",
        "pred_labels": "['Atelectasis', 'Cardiomegaly', 'Edema', 'Lung Opacity', 'Pleural Effusion', 'Pneumonia', 'Support Devices']",
        "f1": "%72.73",
        "rouge": "%9.52",
        "bleu4": "%0.34",
        "summary": "Kısa GT raporundaki\n4/4 patolojinin tamamı\nyakalandı (Recall %100).",
    },
]


def wrap(text, width=54):
    return "\n".join(textwrap.wrap(text, width=width))


def create_figure6_extra():
    fig = plt.figure(figsize=(19, 13.2), dpi=300, facecolor="#F8FAFC")

    outer_gs = GridSpec(
        3, 1,
        hspace=0.14,
        left=0.03, right=0.97, top=0.88, bottom=0.03
    )

    fig.text(
        0.5, 0.965,
        "EK NİTELİKSEL VAKA ANALİZLERİ VE RADYOGRAFİ KARŞILAŞTIRMALARI (MIMIC-CXR)",
        ha="center", va="top", fontsize=16, fontweight="bold", color="#0F172A"
    )
    fig.text(
        0.5, 0.930,
        "Farklı Test Vakalarında Gerçek Radyolog Raporları (Ground Truth) ile Önerilen Model Çıktılarının (BLIP-RAMT + ViT-GHFE) Kıyaslanması",
        ha="center", va="top", fontsize=11.5, color="#475569"
    )

    for row_idx, case in enumerate(CASES):
        row_gs = outer_gs[row_idx].subgridspec(
            1, 4,
            width_ratios=[0.95, 1.55, 1.65, 0.72],
            wspace=0.08
        )

        # COL 1: X-Ray Image + Case Header Badge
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
        ax_img.text(
            0.5, 0.04, case["badge"],
            transform=ax_img.transAxes,
            ha="center", va="bottom", fontsize=8.4, fontweight="bold",
            color=case["badge_fg"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor=case["badge_bg"], edgecolor=case["accent"], linewidth=1.0, alpha=0.94)
        )

        # COL 2: Ground Truth Report Card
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
            fontsize=9.1, color="#1E293B", va="top", linespacing=1.40, zorder=2
        )

        gt_lbl_box = patches.FancyBboxPatch(
            (4, 5), 92, 20, boxstyle="round,pad=0.8",
            facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.9, zorder=2
        )
        ax_gt.add_patch(gt_lbl_box)
        ax_gt.text(6, 22.0, "Klinik Etiketler (GT):", fontsize=8.3, fontweight="bold", color="#475569", va="top", zorder=3)
        ax_gt.text(6, 14.5, wrap(case["gt_labels"], width=58), fontsize=8.1, color="#0F172A", va="top", linespacing=1.28, zorder=3)

        # COL 3: Model Prediction Card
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
            fontsize=8.9, color="#0F172A", va="top", linespacing=1.36, zorder=2
        )

        pred_lbl_box = patches.FancyBboxPatch(
            (4, 5), 92, 20, boxstyle="round,pad=0.8",
            facecolor="#FFFFFF", edgecolor=case["pred_border"], linewidth=0.9, zorder=2
        )
        ax_pred.add_patch(pred_lbl_box)
        ax_pred.text(6, 22.0, "Tahmin Edilen Klinik Etiketler:", fontsize=8.3, fontweight="bold", color=case["badge_fg"], va="top", zorder=3)
        ax_pred.text(6, 14.5, wrap(case["pred_labels"], width=62), fontsize=8.0, color="#0F172A", va="top", linespacing=1.28, zorder=3)

        # COL 4: Case Metrics Card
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

    out_file = PLOTS_DIR / "06_qualitative_case_studies_extra.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[✓] Successfully generated and saved: {out_file}")


if __name__ == "__main__":
    create_figure6_extra()
