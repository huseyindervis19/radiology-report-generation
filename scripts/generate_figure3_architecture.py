#!/usr/bin/env python3
"""
Publication-Quality Figure 3 Generator:
Detailed Architecture Block Diagram of BLIP-RAMT + ViT-GHFE + SCST Pipeline.

Illustrates:
  - Input & Dual Perturbation (Student/Teacher)
  - Vision Transformer Backbone (ViT-B/16 Patch Projection & MSA)
  - 14-Node Medical Knowledge Graph (ViT-GHFE with GCN & Dynamic Gating)
  - BLIP Multimodal Autoregressive Text Decoder
  - Two-Phase Optimization: Semi-Supervised RAMT EMA & Phase-2 CIDEr-D SCST
Saves to outputs/plots/00_detailed_architecture_pipeline.png (300 DPI).
"""

import os
from pathlib import Path
import numpy as np

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def draw_rounded_box(ax, x, y, w, h, bg_color, border_color, title, subtitle="", linewidth=1.8, title_color="#0F172A", title_size=10):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.8,rounding_size=1.2",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=linewidth,
        zorder=2
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h - 2.2, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
    if subtitle:
        ax.text(x + w / 2.0, y + h - 5.5, subtitle, ha="center", va="top", fontsize=8.2, color="#334155", zorder=3)
    return box


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", width=1.5, style="->", text="", text_offset=(0, 0), text_size=8, text_color="#1E293B"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=width, shrinkA=2, shrinkB=2, mutation_scale=12),
        zorder=4
    )
    if text:
        mx = (x1 + x2) / 2.0 + text_offset[0]
        my = (y1 + y2) / 2.0 + text_offset[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=text_size, fontweight="bold", color=text_color,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor=color, alpha=0.9, lw=0.8), zorder=5)


def create_figure3():
    fig = plt.figure(figsize=(20, 11), dpi=300, facecolor="#F8FAFC")
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Global Super Title
    fig.suptitle(
        "ŞEKİL 3: BÜTÜNLEŞİK SİSTEM MİMARİSİ VE ÇİFT AŞAMALI EĞİTİM AKIŞI\n"
        r"$\bf{BLIP-RAMT + ViT-GHFE + SCST:}$ Görsel Yama Kodlama, 14-Patoloji Bilgi Grafı, Yarı-Denetimli Mean-Teacher ve Pekiştirmeli Dizi Öğrenimi",
        fontsize=15, fontweight="bold", color="#0F172A", y=0.965
    )

    # =========================================================================
    # SÜTUN 1: GİRDİ VE VERİ ZENGİNLEŞTİRME (x: 2 - 18)
    # =========================================================================
    draw_rounded_box(ax, 2, 8, 17, 83, "#FFFFFF", "#94A3B8", "1. GİRDİ & PERTÜRBASYON", "Ön Açılı Göğüs Grafisi", linewidth=1.5)

    # Frontal X-Ray box
    box_xray = patches.Rectangle((4, 66), 13, 16, facecolor="#0F172A", edgecolor="#38BDF8", linewidth=1.8, zorder=3)
    ax.add_patch(box_xray)
    # Stylized rib lines
    for yy in [70, 73, 76]:
        ax.plot([5.5, 9.5], [yy, yy+1.2], color="#94A3B8", lw=1.2, zorder=4)
        ax.plot([15.5, 11.5], [yy, yy+1.2], color="#94A3B8", lw=1.2, zorder=4)
    ax.text(10.5, 67.5, "Frontal CXR\n(256 x 256)", ha="center", fontsize=8.5, fontweight="bold", color="#E2E8F0", zorder=5)

    # Student Augmentation Branch
    draw_rounded_box(ax, 3.5, 43, 14, 15, "#FEF3C7", "#D97706", "Güçlü Pertürbasyon", "Student: Affine + ColorJitter\n+ Random Rotation", title_color="#92400E", title_size=8.8)
    # Teacher Augmentation Branch
    draw_rounded_box(ax, 3.5, 14, 14, 15, "#E0F2FE", "#0284C7", "Zayıf Pertürbasyon", "Teacher: Hafif Kırpma\n+ Yatay Çevirme", title_color="#0369A1", title_size=8.8)

    draw_arrow(ax, 10.5, 66, 10.5, 58, color="#D97706", text=r"Öğrenci Girdisi ($I^s$)")
    draw_arrow(ax, 10.5, 66, 4.5, 29, color="#0284C7", text=r"Öğretmen Girdisi ($I^t$)", text_offset=(1, 6))

    # =========================================================================
    # SÜTUN 2: GÖRSEL OMURGA - ViT-B/16 (x: 21 - 38)
    # =========================================================================
    draw_rounded_box(ax, 21, 8, 18, 83, "#FFFFFF", "#6366F1", "2. GÖRSEL OMURGA: ViT-B/16", "Vision Transformer Kodlayıcı", linewidth=2, title_color="#4338CA")

    # Patch Partition
    draw_rounded_box(ax, 22.5, 68, 15, 13, "#EEF2FF", "#818CF8", "Yama Bölümleme (Patch)", r"$P=16\times 16 \rightarrow N=256$", title_color="#3730A3", title_size=9)
    # Linear Projection + Pos Embedding
    draw_rounded_box(ax, 22.5, 48, 15, 14, "#EEF2FF", "#818CF8", "Doğrusal İzdüşüm & Pozisyon", r"$[\mathbf{x}_{cls}; \mathbf{x}_p \mathbf{E}] + \mathbf{E}_{pos}$" + "\n" + r"$D=768$ gizli boyut", title_color="#3730A3", title_size=8.8)
    # 12x Transformer Blocks
    draw_rounded_box(ax, 22.5, 14, 15, 27, "#E0E7FF", "#4F46E5", "12x Transformer Katmanı", "Multi-Head Self Attention (12-Kafa)\nLayerNorm + MLP Blokları\nGörsel Patch Temsili:\n" + r"$\mathbf{F}_v \in \mathbb{R}^{B \times 577 \times 768}$", title_color="#312E81", title_size=9.2)

    draw_arrow(ax, 17.5, 50.5, 22.5, 74.5, color="#6366F1", text="Student Akışı")
    draw_arrow(ax, 30, 68, 30, 62, color="#6366F1")
    draw_arrow(ax, 30, 48, 30, 41, color="#6366F1")

    # =========================================================================
    # SÜTUN 3: BİLGİ GRAFI - ViT-GHFE (x: 41 - 60)
    # =========================================================================
    draw_rounded_box(ax, 41, 8, 20, 83, "#FFFFFF", "#10B981", "3. BİLGİ GRAFI: ViT-GHFE", "Heterojen Özellik Geliştirme", linewidth=2.2, title_color="#065F46")

    # 14 Disease Nodes
    draw_rounded_box(ax, 42.5, 68, 17, 14, "#ECFDF5", "#34D399", "14-Patoloji Ontolojisi", "BioClinicalBERT Gömmeleri\n" + r"$\mathbf{H}_0 \in \mathbb{R}^{14 \times 768}$ (Kardiyo/Ödem/vb.)", title_color="#047857", title_size=8.8)
    # 2-Layer GCN
    draw_rounded_box(ax, 42.5, 49, 17, 14, "#ECFDF5", "#34D399", "2-Katmanlı Çizge Evrişimi", r"$\mathbf{H}_{l+1} = \sigma(\tilde{\mathbf{D}}^{-\frac{1}{2}}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-\frac{1}{2}}\mathbf{H}_l \mathbf{W}_l)$" + "\nEş-oluşum matrisi ile ilişki", title_color="#047857", title_size=8.5)
    # Cross Attention & Gating
    draw_rounded_box(ax, 42.5, 27, 17, 17, "#D1FAE5", "#059669", "Çapraz Dikkat & Dinamik Kapı", "Görsel Yamalar $\\times$ Graf Düğümleri\n" + r"$\mathbf{g} = \sigma(\mathbf{W}_g [\mathbf{F}_v; \mathbf{F}_{graph}])$" + "\n" + r"$\mathbf{F}_{fused} = \mathbf{g}\odot\mathbf{F}_v + (1-\mathbf{g})\odot\mathbf{F}_{gr}$", title_color="#064E3B", title_size=8.8)
    # Multi-label classification branch
    draw_rounded_box(ax, 42.5, 11, 17, 11, "#FEF2F2", "#EF4444", "14-Hastalık Sınıflandırma", r"$\hat{\mathbf{y}}_{dis} = \sigma(\mathbf{W}_d \text{Pool}(\mathbf{F}_{fused})) \rightarrow L_{mlc}$", title_color="#991B1B", title_size=8.5)

    draw_arrow(ax, 37.5, 27.5, 42.5, 35.5, color="#10B981", text=r"$\mathbf{F}_v$")
    draw_arrow(ax, 51, 68, 51, 63, color="#10B981")
    draw_arrow(ax, 51, 49, 51, 44, color="#10B981")
    draw_arrow(ax, 51, 27, 51, 22, color="#EF4444")

    # =========================================================================
    # SÜTUN 4: BLIP ÇOK MODLU METİN ÇÖZÜCÜ (x: 63 - 79)
    # =========================================================================
    draw_rounded_box(ax, 63, 8, 16.5, 83, "#FFFFFF", "#F59E0B", "4. DİL ÇÖZÜCÜ: BLIP DECODER", "Otoregresif Medikal Rapor", linewidth=2, title_color="#B45309")

    # Prefix Token Prompt
    draw_rounded_box(ax, 64.5, 71, 13.5, 11, "#FFFBEB", "#FCD34D", "Metin Başlangıç İpuçları", 'Prefix: "chest x-ray report:"\nBOS Token (id: 30522)', title_color="#92400E", title_size=8.5)
    # Multimodal Decoder Blocks
    draw_rounded_box(ax, 64.5, 38, 13.5, 27, "#FEF3C7", "#F59E0B", "Metin Transformer Blokları", "Nedensel Öz-Dikkat (Causal Self-Attn)\n+ Çapraz Dikkat (Cross-Attn)\n" + r"Encoder States: $\mathbf{F}_{fused}$" + "\nÖrtüşme ve bağlamsal sentez", title_color="#78350F", title_size=8.8)
    # Output Report Box
    draw_rounded_box(ax, 64.5, 11, 13.5, 21, "#F0FDF4", "#16A34A", "Nihai Klinik Rapor", 'Bulgular & İzlenim:\n"mild cardiomegaly and\npulmonary edema. small\nbilateral pleural effusion\nwith bibasilar atelectasis."', title_color="#14532D", title_size=8.8)

    draw_arrow(ax, 59.5, 35.5, 64.5, 51.5, color="#F59E0B", text=r"$\mathbf{F}_{fused}$")
    draw_arrow(ax, 71.2, 71, 71.2, 65, color="#F59E0B")
    draw_arrow(ax, 71.2, 38, 71.2, 32, color="#16A34A")

    # =========================================================================
    # SÜTUN 5: EĞİTİM MOTORU (FAZ-1 RAMT + FAZ-2 SCST) (x: 82 - 98)
    # =========================================================================
    draw_rounded_box(ax, 82, 8, 16, 83, "#FFFFFF", "#EC4899", "5. ÇİFT FAZLI EĞİTİM MOTORU", "Yarı-Denetimli & Pekiştirmeli", linewidth=2, title_color="#BE185D")

    # Phase-1: Mean Teacher
    draw_rounded_box(ax, 83.2, 51, 13.6, 31, "#FDF2F8", "#F472B6", "FAZ-1: YARI-DENETİMLİ RAMT",
                     "• %30 Etiketli / %70 Etiketsiz Veri\n"
                     "• Öğrenci (Student) Gradyanla Eğitilir\n"
                     "• Öğretmen (Teacher) EMA ile:\n"
                     r"  $\theta_t \leftarrow \alpha \theta_t + (1-\alpha)\theta_s$" + " (α=0.999)\n"
                     "• Denetimli Kayıp: " + r"$L_s$ (Cross-Entropy)" + "\n"
                     "• Tutarlılık: " + r"$L_r$ (KL) + $L_i$ (MSE)",
                     title_color="#9D174D", title_size=8.8)

    # Phase-2: SCST RL
    draw_rounded_box(ax, 83.2, 11, 13.6, 35, "#EFF6FF", "#3B82F6", "FAZ-2: CIDEr-D SCST RL",
                     "• Öz-Eleştirel Dizi Pekiştirmesi\n"
                     "• Açgözlü Temel Rapor: " + r"$\hat{Y}^g$" + "\n"
                     "• Örneklenmiş Keşif Raporu: " + r"$\hat{Y}^s$" + "\n"
                     "• Bileşik Ödül Fonksiyonu:\n"
                     r"  $R = 0.55\text{CIDEr} + 0.25\text{B4}$" + "\n"
                     r"  $+ 0.20\text{CE-F1} - 0.15\text{Tekrar}$" + "\n"
                     "• Politika Gradyanı:\n"
                     r"  $-(R(\hat{Y}^s) - R(\hat{Y}^g))\sum \nabla \log P$",
                     title_color="#1D4ED8", title_size=8.8)

    # Feedback Arrows from Decoders to Training Modules
    draw_arrow(ax, 78, 51.5, 83.2, 66.5, color="#EC4899", text=r"Faz-1: $L_s + L_{cons}$", text_offset=(0, 2))
    draw_arrow(ax, 78, 21.5, 83.2, 28.5, color="#3B82F6", text=r"Faz-2: $\mathcal{L}_{RL}$", text_offset=(0, 2))

    # EMA feedback arrow from student to teacher
    ax.annotate(
        "EMA Güncellemesi (α=0.999)",
        xy=(17.5, 21.5), xytext=(83.2, 70),
        arrowprops=dict(arrowstyle="->", color="#9333EA", lw=1.6, ls="--", connectionstyle="arc3,rad=-0.38"),
        fontsize=8.5, fontweight="bold", color="#6B21A8", zorder=6,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FAF5FF", edgecolor="#A855F7", lw=0.8)
    )

    out_file = PLOTS_DIR / "00_detailed_architecture_pipeline.png"
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[✓] Publication-Quality Figure 3 generated and saved successfully to: {out_file}")


if __name__ == "__main__":
    create_figure3()

