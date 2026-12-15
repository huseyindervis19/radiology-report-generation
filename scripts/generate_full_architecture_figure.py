#!/usr/bin/env python3
"""
Generate Publication-Grade Full End-to-End Architecture, Semi-Supervised Training,
and Clinical Evaluation Flow Figure for BLIP-RAMT + ViT-GHFE (abl5_full_pathloss).

Visual style matches clean IEEE / Elsevier light-blue technical architecture figures
with crisp 3D-shaded encoder blocks, mini 14-node KG diagram, histogram bars, real
MIMIC-CXR frontal radiograph thumbnails, and exact LaTeX/STIX mathematical equations.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageEnhance

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PNG = BASE_DIR / "outputs" / "plots" / "00_detailed_architecture_pipeline.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
})

# Palette (Light IEEE / Elsevier Sky-Blue Theme)
C_BG_PANEL   = "#f4f9ff"
C_BD_PANEL   = "#7cb5f2"
C_BG_CARD    = "#ffffff"
C_BD_CARD    = "#b7d6f7"
C_BG_SOFT    = "#eaf3ff"
C_BG_TEAL    = "#e8faf7"
C_BD_TEAL    = "#38b2ac"
C_BG_EMERALD = "#ecfdf5"
C_BD_EMERALD = "#34d399"
C_BG_ROSE    = "#fff1f2"
C_BD_ROSE    = "#fb7185"
C_BLUE_DARK  = "#0f2c59"
C_BLUE_MID   = "#1f6feb"
C_BLUE_BADGE = "#2374d6"
C_TEXT       = "#0f172a"
C_MUTED      = "#334155"


def load_sample_cxr() -> np.ndarray:
    """Loads a real frontal MIMIC-CXR image if available, otherwise synthesizes a clean phantom."""
    candidates = [
        BASE_DIR / "data" / "mimic" / "resized_images" / "256" / "0fe8dcf9-bac1b0f6-9de073f5-179723c9-3382b037.jpg",
    ]
    img_dir = BASE_DIR / "data" / "mimic" / "resized_images" / "256"
    if img_dir.exists():
        for p in sorted(img_dir.glob("*.jpg"))[:3]:
            candidates.append(p)
    for p in candidates:
        if p.exists():
            return np.asarray(Image.open(p).convert("L"))
    # Clean synthetic fallback
    yy, xx = np.mgrid[0:128, 0:128]
    bg = np.full((128, 128), 35, dtype=np.float32)
    left_lung = ((xx - 42) ** 2 / 360.0 + (yy - 64) ** 2 / 1400.0) < 1.0
    right_lung = ((xx - 86) ** 2 / 360.0 + (yy - 64) ** 2 / 1400.0) < 1.0
    bg[left_lung | right_lung] = 165
    return bg.astype(np.uint8)


def rbox(ax, x, y, w, h, fc=C_BG_CARD, ec=C_BD_CARD, lw=1.2, r=0.010, zorder=2, ls="-"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color=C_BLUE_MID, lw=1.7, dashed=False, rad=0.0, zorder=5):
    ls = (0, (4, 3)) if dashed else "-"
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_section_header(ax, x, y, w, num: str, title: str):
    badge_r = 0.0135
    cx, cy = x + badge_r + 0.008, y - 0.022
    ax.add_patch(Circle((cx, cy), badge_r, fc=C_BLUE_BADGE, ec="#1557ad", lw=1.2, zorder=4))
    ax.text(cx, cy, num, color="#ffffff", fontsize=12.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(cx + badge_r + 0.009, cy + 0.001, title, color=C_BLUE_DARK, fontsize=12.5, fontweight="bold", ha="left", va="center", zorder=4)
    ax.plot([cx + badge_r + 0.009, x + w - 0.012], [cy - 0.014, cy - 0.014], color="#9ac7f7", lw=1.1, zorder=3)


def draw_3d_slab(ax, x, y, w, h, dx=0.005, dy=0.006, fc="#4b89dc", tc="#7ab0f4", sc="#2b5ca8", zorder=4):
    # Front face
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="#1e447d", lw=0.7, zorder=zorder))
    # Top face
    top = Polygon([[x, y + h], [x + dx, y + h + dy], [x + w + dx, y + h + dy], [x + w, y + h]],
                  closed=True, fc=tc, ec="#1e447d", lw=0.7, zorder=zorder)
    # Side face
    side = Polygon([[x + w, y], [x + w, y + h], [x + w + dx, y + h + dy], [x + w + dx, y + dy]],
                   closed=True, fc=sc, ec="#1e447d", lw=0.7, zorder=zorder)
    ax.add_patch(top)
    ax.add_patch(side)


def draw_encoder_stack(ax, cx, cy, scale=1.0):
    """Draws two 3D transformer slabs flanking a central mini graph icon (matching ref style)."""
    sw, sh = 0.009 * scale, 0.056 * scale
    # Left 2 slabs
    draw_3d_slab(ax, cx - 0.036 * scale, cy - sh / 2, sw, sh, dx=0.004 * scale, dy=0.005 * scale)
    draw_3d_slab(ax, cx - 0.023 * scale, cy - sh / 2, sw, sh, dx=0.004 * scale, dy=0.005 * scale)
    # Right 2 slabs
    draw_3d_slab(ax, cx + 0.014 * scale, cy - sh / 2, sw, sh, dx=0.004 * scale, dy=0.005 * scale)
    draw_3d_slab(ax, cx + 0.027 * scale, cy - sh / 2, sw, sh, dx=0.004 * scale, dy=0.005 * scale)
    # Mini center graph nodes
    pts = [(cx - 0.006 * scale, cy + 0.013 * scale), (cx + 0.006 * scale, cy + 0.010 * scale),
           (cx, cy - 0.002 * scale), (cx - 0.005 * scale, cy - 0.015 * scale), (cx + 0.007 * scale, cy - 0.013 * scale)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if (i + j) % 2 == 0 or i == 2:
                ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color="#1e447d", lw=0.7, zorder=4)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.0032 * scale, fc="#5aa0f2", ec="#0f2c59", lw=0.6, zorder=5))


def draw_feature_cubes(ax, x, y, n=3, cube_s=0.012, fc="#5595e6", tc="#85b7f7", sc="#2f66b2"):
    for i in range(n):
        draw_3d_slab(ax, x + i * (cube_s + 0.006), y, cube_s, cube_s * 1.15, dx=0.004, dy=0.0045, fc=fc, tc=tc, sc=sc)


def draw_mini_bars(ax, x, y, w, h, vals, colors=None):
    n = len(vals)
    bw = (w - (n - 1) * 0.0025) / n
    for i, v in enumerate(vals):
        c = colors[i] if colors else ("#2374d6" if i % 2 == 0 else "#4294ed")
        ax.add_patch(Rectangle((x + i * (bw + 0.0025), y), bw, h * v, fc=c, ec="#1e447d", lw=0.5, zorder=4))


def draw_mini_kg_14(ax, cx, cy, rx=0.029, ry=0.044):
    """Draws a crisp 14-node ring KG icon with isolated green No Finding node at top."""
    coords = []
    for i in range(14):
        ang = math.pi / 2 - (2 * math.pi * i) / 14.0
        coords.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    # Isolation dashed halo around node 0 (No Finding)
    ax.add_patch(Circle(coords[0], 0.0072, fc="#d1fae5", ec="#059669", lw=0.8, ls="--", zorder=4))
    # Edges only among pathology nodes 1..13
    edges = [(1, 2), (2, 5), (2, 10), (3, 5), (3, 6), (3, 7), (3, 8), (5, 10), (6, 7), (8, 10), (8, 13), (9, 13), (10, 13)]
    for u, v in edges:
        ax.plot([coords[u][0], coords[v][0]], [coords[u][1], coords[v][1]], color="#6495ed", lw=0.8, alpha=0.8, zorder=3)
    for i, (px, py) in enumerate(coords):
        fc = "#10b981" if i == 0 else ("#2374d6" if i in (2, 5, 8, 10, 13) else "#7ab4f5")
        ax.add_patch(Circle((px, py), 0.0033, fc=fc, ec="#0f2c59", lw=0.5, zorder=5))
    ax.text(coords[0][0], coords[0][1] + 0.009, "NF=0", fontsize=6.5, fontweight="bold", color="#047857", ha="center", va="bottom", zorder=6)


def draw_cxr_thumb(ax, img_arr: np.ndarray, x: float, y: float, w: float, h: float, strong: bool = False):
    pil_im = Image.fromarray(img_arr)
    if strong:
        pil_im = ImageEnhance.Contrast(pil_im).enhance(1.35)
        pil_im = pil_im.rotate(4, resample=Image.BILINEAR, fillcolor=25)
    arr = np.asarray(pil_im)
    rbox(ax, x - 0.002, y - 0.002, w + 0.004, h + 0.004, fc="#0f172a", ec="#475569", lw=0.9, r=0.004, zorder=3)
    inset = ax.inset_axes([x, y, w, h], transform=ax.transAxes, zorder=4)
    inset.imshow(arr, cmap="gray", aspect="auto")
    inset.axis("off")


def draw_doc_icon(ax, cx, cy, w=0.028, h=0.044):
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc="#f8fafc", ec="#334155", lw=1.1, r=0.003, zorder=4)
    for k, ly in enumerate([0.011, 0.002, -0.007, -0.015]):
        lw_line = 0.016 if k != 3 else 0.011
        ax.plot([cx - 0.009, cx - 0.009 + lw_line], [cy + ly, cy + ly], color="#475569", lw=1.1, zorder=5)
    # Medical plus badge
    ax.add_patch(Circle((cx + w * 0.28, cy + h * 0.25), 0.0055, fc="#1e293b", ec="#ffffff", lw=0.6, zorder=6))
    ax.text(cx + w * 0.28, cy + h * 0.25, "+", color="#ffffff", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7)


def main():
    cxr_img = load_sample_cxr()

    fig = plt.figure(figsize=(23, 13.8), dpi=300, facecolor="#ffffff")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#ffffff")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Main Figure Title
    ax.text(
        0.5, 0.970,
        "Şekil 3. BLIP-RAMT + ViT-GHFE — Uçtan Uca Mimari, Yarı-Denetimli Eğitim ve Klinik Değerlendirme Akışı",
        fontsize=17.5, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )
    ax.text(
        0.5, 0.946,
        "Ana Model (abl5_full_pathloss · %25 Etiketli / %75 Etiketsiz MIMIC-CXR Ön-Açı Protokolü)",
        fontsize=10.5, fontweight="bold", color="#2563eb", ha="center", va="center",
    )

    # =====================================================================
    # 4 OUTER PANELS
    # =====================================================================
    # Panel 1: Top-Left (ViT-GHFE & 591 Token)
    p1 = (0.012, 0.492, 0.544, 0.440)
    rbox(ax, *p1, fc=C_BG_PANEL, ec=C_BD_PANEL, lw=1.6, r=0.012, zorder=1)
    draw_section_header(ax, p1[0], p1[1] + p1[3], p1[2], "1", "ViT-GHFE Mimarisi ve 14-Kavram Token Enjeksiyonu")

    # Panel 2: Top-Right (Semi-Supervised RAMT)
    p2 = (0.568, 0.492, 0.420, 0.440)
    rbox(ax, *p2, fc=C_BG_PANEL, ec=C_BD_PANEL, lw=1.6, r=0.012, zorder=1)
    draw_section_header(ax, p2[0], p2[1] + p2[3], p2[2], "2", "Yarı-Denetimli RAMT Öğretmen–Öğrenci Eğitimi")

    # Panel 3: Bottom-Left (Multi-task Losses & Consistency)
    p3 = (0.012, 0.052, 0.544, 0.426)
    rbox(ax, *p3, fc=C_BG_PANEL, ec=C_BD_PANEL, lw=1.6, r=0.012, zorder=1)
    draw_section_header(ax, p3[0], p3[1] + p3[3], p3[2], "3", "Çoklu-Görev Kayıpları ve İlişkisel Tutarlılık")

    # Panel 4: Bottom-Right (Inference, 3-Mode & 5-Error Audit)
    p4 = (0.568, 0.052, 0.420, 0.426)
    rbox(ax, *p4, fc=C_BG_PANEL, ec=C_BD_PANEL, lw=1.6, r=0.012, zorder=1)
    draw_section_header(ax, p4[0], p4[1] + p4[3], p4[2], "4", "Çıkarım, 3-Modlu Çıktı ve Klinik Hata Denetimi")

    # =====================================================================
    # PANEL 1 CONTENTS: ViT-GHFE Architecture & 591 Token Injection
    # =====================================================================
    # 1.1 Frontal CXR Input
    rbox(ax, 0.022, 0.595, 0.082, 0.195, fc=C_BG_CARD, ec=C_BD_CARD, r=0.008)
    ax.text(0.063, 0.773, "Ön-Açı CXR (I)", fontsize=9.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    draw_cxr_thumb(ax, cxr_img, 0.029, 0.642, 0.068, 0.112, strong=False)
    ax.text(0.063, 0.625, r"$256^2 \rightarrow 384^2$", fontsize=8.5, color=C_TEXT, ha="center", va="center")
    ax.text(0.063, 0.606, "Tekil AP / PA", fontsize=7.8, color=C_MUTED, ha="center", va="center")

    arrow(ax, 0.104, 0.692, 0.121, 0.692)

    # 1.2 ViT-B/16 Backbone
    rbox(ax, 0.121, 0.595, 0.092, 0.195, fc=C_BG_CARD, ec=C_BD_CARD, r=0.008)
    ax.text(0.167, 0.773, "ViT-B/16", fontsize=9.5, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.167, 0.752, "16×16 Yama", fontsize=8.0, color=C_MUTED, ha="center", va="center")
    # 3D ViT slab stack
    for k in range(3):
        draw_3d_slab(ax, 0.139 + k * 0.017, 0.668, 0.011, 0.056, dx=0.004, dy=0.005)
    ax.text(0.167, 0.642, r"$\mathbf{F}_v \in \mathbb{R}^{577\times 768}$", fontsize=8.8, fontweight="bold", color=C_BLUE_MID, ha="center", va="center")
    ax.text(0.167, 0.612, "Son 4 katman açık", fontsize=7.6, color="#047857", fontweight="bold", ha="center", va="center")

    # Split arrows to Dal 1 & Dal 2
    arrow(ax, 0.213, 0.720, 0.231, 0.790)
    arrow(ax, 0.213, 0.660, 0.231, 0.592)

    # 1.3a Dal 1: Hibrit Bilgi Grafı (GCN)
    rbox(ax, 0.231, 0.706, 0.174, 0.170, fc=C_BG_CARD, ec=C_BD_CARD, r=0.008)
    ax.text(0.318, 0.861, "Dal 1: Hibrit Bilgi Grafı (GCN)", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    draw_mini_kg_14(ax, 0.268, 0.790, rx=0.028, ry=0.042)
    ax.text(0.354, 0.834, r"$0.5\cdot\mathrm{CLS}+0.5\cdot\mu$", fontsize=8.0, color=C_TEXT, ha="center", va="center")
    ax.text(0.354, 0.808, r"$\tilde{\mathbf{A}}=0.6\mathbf{A}_{\mathrm{kl}}+0.4\mathbf{A}_{\mathrm{emp}}$", fontsize=8.2, color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.354, 0.781, "2-Katman Artık GCN", fontsize=7.8, color=C_MUTED, ha="center", va="center")
    ax.text(0.354, 0.757, r"Çapraz-Dikkat $\rightarrow \mathbf{V}_g$", fontsize=8.2, fontweight="bold", color=C_BLUE_MID, ha="center", va="center")
    rbox(ax, 0.239, 0.714, 0.158, 0.025, fc=C_BG_SOFT, ec="#9ec5f8", lw=0.8, r=0.005)
    ax.text(0.318, 0.726, "4 Mod: none | prior | empirical | hybrid", fontsize=7.4, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")

    # 1.3b Dal 2: Sürekli Semantik Öncül (Teal theme)
    rbox(ax, 0.231, 0.510, 0.174, 0.176, fc=C_BG_TEAL, ec=C_BD_TEAL, lw=1.2, r=0.008)
    ax.text(0.318, 0.671, "Dal 2: Sürekli Semantik Öncül", fontsize=8.8, fontweight="bold", color="#0f766e", ha="center", va="center")
    ax.text(0.266, 0.635, r"$\hat{\mathbf{y}}_{14}=\sigma(\mathrm{MLP})$", fontsize=8.2, color="#0f766e", ha="center", va="center")
    draw_mini_bars(ax, 0.242, 0.558, 0.048, 0.056, [0.35, 0.88, 0.55, 0.78, 0.42, 0.68],
                   colors=["#14b8a6", "#0d9488", "#2dd4bf", "#0f766e", "#14b8a6", "#0d9488"])
    ax.text(0.266, 0.530, "14 Hastalık", fontsize=7.5, color="#115e59", ha="center", va="center")
    ax.text(0.351, 0.625, r"$\mathbf{S}=\mathbf{E}_{\mathrm{dis}}\odot(0.5+1.5\hat{\mathbf{y}}_{14})$", fontsize=8.0, color=C_TEXT, ha="center", va="center")
    ax.text(0.351, 0.592, "2. Uzamsal Çapraz-Dikkat", fontsize=7.8, color=C_MUTED, ha="center", va="center")
    ax.text(0.351, 0.562, r"$\rightarrow \mathbf{V}_s \in \mathbb{R}^{577\times 768}$", fontsize=8.3, fontweight="bold", color="#0f766e", ha="center", va="center")
    ax.text(0.351, 0.528, "Uzun-Kuyruk Hassasiyeti", fontsize=7.5, color="#115e59", ha="center", va="center")

    # Merge arrows to Artık Kapılı Füzyon
    arrow(ax, 0.405, 0.790, 0.419, 0.790)
    arrow(ax, 0.405, 0.598, 0.419, 0.755)

    # 1.4a Artık Kapılı Füzyon
    rbox(ax, 0.419, 0.706, 0.128, 0.170, fc=C_BG_CARD, ec=C_BD_CARD, r=0.008)
    ax.text(0.483, 0.858, "Artık Kapılı Füzyon", fontsize=9.0, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.483, 0.824, r"$\mathbf{G}=\sigma(\mathbf{W}_z[\mathbf{F}_v;\mathbf{C}])$", fontsize=8.4, color=C_TEXT, ha="center", va="center")
    ax.text(0.483, 0.792, r"$\mathbf{F}_{\mathrm{base}}=\mathbf{F}_v+\mathbf{W}_o(\mathbf{G}\odot\mathbf{C})$", fontsize=8.3, fontweight="bold", color=C_BLUE_MID, ha="center", va="center")
    rbox(ax, 0.427, 0.742, 0.112, 0.028, fc=C_BG_EMERALD, ec=C_BD_EMERALD, lw=0.9, r=0.005)
    ax.text(0.483, 0.756, "std=0.005 (Adım 1 grad)", fontsize=7.5, fontweight="bold", color="#047857", ha="center", va="center")
    ax.text(0.483, 0.721, r"$\mathbf{F}_{\mathrm{base}} \in \mathbb{R}^{577\times 768}$", fontsize=8.0, color=C_MUTED, ha="center", va="center")

    arrow(ax, 0.483, 0.706, 0.483, 0.688)

    # 1.4b 14-Kavram Token Enjeksiyonu & BLIP Çözücü
    rbox(ax, 0.419, 0.510, 0.128, 0.176, fc=C_BG_CARD, ec="#6366f1", lw=1.3, r=0.008)
    ax.text(0.483, 0.669, "14-Kavram Enjeksiyonu", fontsize=8.8, fontweight="bold", color="#3730a3", ha="center", va="center")
    # Visual Concat bar [577] + [14]
    rbox(ax, 0.426, 0.620, 0.068, 0.030, fc="#dbeafe", ec="#3b82f6", lw=0.9, r=0.004)
    ax.text(0.460, 0.635, "577 Görsel", fontsize=7.5, fontweight="bold", color="#1e40af", ha="center", va="center")
    rbox(ax, 0.498, 0.620, 0.042, 0.030, fc="#ccfbf1", ec="#0d9488", lw=0.9, r=0.004)
    ax.text(0.519, 0.635, "14 Kvr.", fontsize=7.4, fontweight="bold", color="#0f766e", ha="center", va="center")
    ax.text(0.483, 0.598, r"$\mathbf{F}_{\mathrm{fused}} \in \mathbb{R}^{591\times 768}$", fontsize=8.7, fontweight="bold", color="#be123c", ha="center", va="center")
    # Mini BLIP decoder icon + label
    draw_3d_slab(ax, 0.431, 0.532, 0.011, 0.036, dx=0.004, dy=0.004, fc="#4f46e5", tc="#818cf8", sc="#3730a3")
    ax.text(0.494, 0.556, "BLIP Çözücü", fontsize=8.5, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.494, 0.531, "591 Token'a Dikkat", fontsize=7.4, color=C_MUTED, ha="center", va="center")

    # =====================================================================
    # PANEL 2 CONTENTS: Semi-Supervised RAMT Student-Teacher
    # =====================================================================
    # 2.1 Frontal Input CXR
    rbox(ax, 0.578, 0.658, 0.070, 0.165, fc=C_BG_CARD, ec=C_BD_CARD, r=0.008)
    ax.text(0.613, 0.808, "Ön-Açı CXR", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    draw_cxr_thumb(ax, cxr_img, 0.584, 0.706, 0.058, 0.088, strong=False)
    ax.text(0.613, 0.688, r"$D_L(\%25)\cup D_U(\%75)$", fontsize=7.5, fontweight="bold", color=C_BLUE_MID, ha="center", va="center")
    ax.text(0.613, 0.669, r"$B\times 3\times 384^2$", fontsize=7.5, color=C_MUTED, ha="center", va="center")

    arrow(ax, 0.648, 0.768, 0.663, 0.808)
    arrow(ax, 0.648, 0.715, 0.663, 0.664)

    # 2.2 Student Row (y: 0.748..0.876)
    rbox(ax, 0.663, 0.748, 0.078, 0.128, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.702, 0.862, "Güçlü Artırma", fontsize=8.3, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.702, 0.845, "±5° Rot · ColorJitter", fontsize=7.0, color=C_MUTED, ha="center", va="center")
    draw_cxr_thumb(ax, cxr_img, 0.675, 0.768, 0.054, 0.068, strong=True)
    ax.text(0.702, 0.757, "AutoContrast", fontsize=7.0, color=C_MUTED, ha="center", va="center")

    arrow(ax, 0.741, 0.812, 0.755, 0.812)

    rbox(ax, 0.755, 0.748, 0.114, 0.128, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.812, 0.861, r"Öğrenci $\theta_s$", fontsize=9.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.812, 0.843, "ViT + GHFE + BLIP", fontsize=7.5, color=C_MUTED, ha="center", va="center")
    draw_encoder_stack(ax, 0.812, 0.793, scale=0.88)
    ax.text(0.812, 0.757, "Gradyanla Güncellenir", fontsize=7.2, fontweight="bold", color="#047857", ha="center", va="center")

    arrow(ax, 0.869, 0.812, 0.883, 0.812)

    rbox(ax, 0.883, 0.748, 0.095, 0.128, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.930, 0.862, "Çıktılar (Öğrenci)", fontsize=8.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.906, 0.835, r"$p_s(y_t)$", fontsize=8.3, color=C_TEXT, ha="center", va="center")
    draw_mini_bars(ax, 0.928, 0.818, 0.042, 0.032, [0.35, 0.90, 0.50, 0.70])
    ax.text(0.906, 0.790, r"$\mathbf{F}_s$", fontsize=8.5, color=C_TEXT, ha="center", va="center")
    draw_feature_cubes(ax, 0.924, 0.779, n=3, cube_s=0.009)
    ax.text(0.930, 0.758, r"$591\times 768,\;\hat{\mathbf{y}}_s$", fontsize=7.6, color=C_MUTED, ha="center", va="center")

    # Dashed EMA vertical arrow Student -> Teacher
    arrow(ax, 0.812, 0.748, 0.812, 0.717, dashed=True, lw=2.0)
    ax.text(0.833, 0.732, "EMA", fontsize=8.2, fontweight="bold", color=C_BLUE_MID, ha="left", va="center")

    # 2.3 Teacher Row (y: 0.588..0.716)
    rbox(ax, 0.663, 0.588, 0.078, 0.128, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.702, 0.702, "Zayıf Artırma", fontsize=8.3, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.702, 0.685, "±2° Rot · ±1% Affine", fontsize=7.0, color=C_MUTED, ha="center", va="center")
    draw_cxr_thumb(ax, cxr_img, 0.675, 0.608, 0.054, 0.068, strong=False)
    ax.text(0.702, 0.597, "Temiz Görünüm", fontsize=7.0, color=C_MUTED, ha="center", va="center")

    arrow(ax, 0.741, 0.652, 0.755, 0.652)

    rbox(ax, 0.755, 0.588, 0.114, 0.128, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.812, 0.701, r"EMA Öğretmen $\theta_t$", fontsize=9.0, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.812, 0.683, "ViT + GHFE + BLIP", fontsize=7.5, color=C_MUTED, ha="center", va="center")
    draw_encoder_stack(ax, 0.812, 0.633, scale=0.88)
    ax.text(0.812, 0.597, r"stop-grad: $\nabla\theta_t = 0$", fontsize=7.6, fontweight="bold", color="#be123c", ha="center", va="center")

    arrow(ax, 0.869, 0.652, 0.883, 0.652)

    rbox(ax, 0.883, 0.588, 0.095, 0.128, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.930, 0.702, "Çıktılar (Öğretmen)", fontsize=8.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.906, 0.675, r"$p_t(y_t)$", fontsize=8.3, color=C_TEXT, ha="center", va="center")
    draw_mini_bars(ax, 0.928, 0.658, 0.042, 0.032, [0.40, 0.88, 0.52, 0.74])
    ax.text(0.906, 0.630, r"$\mathbf{F}_t$", fontsize=8.5, color=C_TEXT, ha="center", va="center")
    draw_feature_cubes(ax, 0.924, 0.619, n=3, cube_s=0.009)
    ax.text(0.930, 0.598, r"$591\times 768,\;\hat{\mathbf{y}}_t$", fontsize=7.6, color=C_MUTED, ha="center", va="center")

    # 2.4 Bottom Dual Card: Adaptive EMA + Diversity Guard
    rbox(ax, 0.578, 0.506, 0.194, 0.068, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.675, 0.558, "Adaptif EMA Güncellemesi", fontsize=8.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.675, 0.538, r"$\theta_t \leftarrow \alpha_t\theta_t + (1-\alpha_t)\theta_s$", fontsize=8.5, color=C_TEXT, ha="center", va="center")
    ax.text(0.675, 0.517, r"$\alpha_t = \min(0.995,\; 1 - 1/(t+1))$", fontsize=7.8, color=C_BLUE_MID, ha="center", va="center")

    rbox(ax, 0.782, 0.506, 0.196, 0.068, fc=C_BG_EMERALD, ec=C_BD_EMERALD, r=0.007)
    ax.text(0.880, 0.558, "Çeşitlilik Korumalı Sözde-Etiket Süzgeci", fontsize=8.1, fontweight="bold", color="#047857", ha="center", va="center")
    ax.text(0.880, 0.537, r"$\lambda(t)>0.15 \;\wedge\; \mathrm{mean\_uniq}\geq 8.0$", fontsize=8.0, fontweight="bold", color=C_TEXT, ha="center", va="center")
    ax.text(0.880, 0.517, "no_repeat_ngram=4 · rep_pen=1.15", fontsize=7.3, color=C_MUTED, ha="center", va="center")

    # =====================================================================
    # PANEL 3 CONTENTS: Multi-Task Losses & Relational Consistency
    # =====================================================================
    # 3a: İstem-Maskeli Patoloji Kaybı (L_s)
    rbox(ax, 0.022, 0.296, 0.258, 0.132, fc=C_BG_CARD, ec=C_BD_CARD, r=0.008)
    ax.text(0.151, 0.415, r"Rapor Kaybı ($\mathcal{L}_s$) · Etiketli Veriler ($D_L$)", fontsize=8.6, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    draw_doc_icon(ax, 0.048, 0.365)
    ax.text(0.048, 0.326, r"Hedef $y^*$", fontsize=7.5, fontweight="bold", color=C_TEXT, ha="center", va="center")
    arrow(ax, 0.066, 0.365, 0.088, 0.365, lw=1.3)
    # Token-weight visual bars
    draw_mini_bars(ax, 0.092, 0.348, 0.072, 0.044, [0.18, 0.18, 0.55, 0.98, 0.55, 0.98],
                   colors=["#cbd5e1", "#cbd5e1", "#3b82f6", "#e11d48", "#3b82f6", "#e11d48"])
    ax.text(0.128, 0.326, "İstem=-100 | Patoloji=2.0×", fontsize=7.3, fontweight="bold", color="#be123c", ha="center", va="center")
    ax.text(0.222, 0.376, r"$\mathcal{L}_s=-\sum w_t\log p_s(y_t^*|y_{<t}^*)$", fontsize=8.6, color=C_TEXT, ha="center", va="center")
    ax.text(0.222, 0.340, "frontal_clean_report", fontsize=7.4, color=C_MUTED, ha="center", va="center")

    # 3b: Prevalans-Dengeli MLC (L_mlc)
    rbox(ax, 0.290, 0.296, 0.256, 0.132, fc=C_BG_TEAL, ec=C_BD_TEAL, lw=1.2, r=0.008)
    ax.text(0.418, 0.415, r"MLC — 14 Hastalık ($\mathcal{L}_{\mathrm{mlc}}$) · Yardımcı Görev", fontsize=8.6, fontweight="bold", color="#0f766e", ha="center", va="center")
    ax.text(0.344, 0.391, r"$\hat{\mathbf{y}}_{14}$ (Tahmin)", fontsize=7.8, color="#0f766e", ha="center", va="center")
    draw_mini_bars(ax, 0.312, 0.348, 0.064, 0.036, [0.4, 0.7, 0.5, 0.9, 0.6], colors=["#0d9488"] * 5)
    ax.plot([0.395, 0.395], [0.345, 0.395], color="#64748b", lw=0.8)
    ax.text(0.448, 0.391, r"$\mathbf{y}_{14}$ (CheXpert)", fontsize=7.8, color=C_BLUE_DARK, ha="center", va="center")
    draw_mini_bars(ax, 0.414, 0.348, 0.064, 0.036, [0.3, 0.8, 0.4, 0.95, 0.5], colors=["#2374d6"] * 5)
    ax.text(0.418, 0.326, r"$\mathcal{L}_{\mathrm{mlc}}=\mathrm{BCE}_{\mathrm{pos\_w}}(\mathbf{y},\hat{\mathbf{y}})+0.5\|\mathbf{p}_s-\mathbf{p}_t\|_2^2$", fontsize=8.0, color=C_TEXT, ha="center", va="center")
    ax.text(0.418, 0.306, "pos_w = clip(neg/pos, 1.0, 8.0) · No Finding ≤ 2.5", fontsize=7.2, color="#115e59", ha="center", va="center")

    # 3c & 3d Container: Tutarlılık Kayıpları
    rbox(ax, 0.022, 0.142, 0.524, 0.144, fc=C_BG_SOFT, ec="#9ac7f7", lw=1.1, r=0.008)
    ax.text(0.284, 0.273, "Tutarlılık ve Sözde-Etiket Kayıpları (Öğretmen – Öğrenci · Etiketli & %75 Etiketsiz)", fontsize=8.5, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")

    # 3c: L_r & L_pseudo
    rbox(ax, 0.031, 0.150, 0.248, 0.110, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.155, 0.248, r"Dağılım ($\mathcal{L}_r$) ve Sözde-Etiket ($\mathcal{L}_{\mathrm{pseudo}}$)", fontsize=8.0, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    draw_mini_bars(ax, 0.044, 0.194, 0.042, 0.034, [0.4, 0.8, 0.5, 0.9])
    ax.text(0.065, 0.181, r"$p_t(y_t)$", fontsize=7.6, color=C_TEXT, ha="center", va="center")
    ax.plot([0.095, 0.095], [0.184, 0.230], color="#94a3b8", lw=0.8)
    draw_mini_bars(ax, 0.104, 0.194, 0.042, 0.034, [0.35, 0.72, 0.55, 0.85])
    ax.text(0.125, 0.181, r"$p_s(y_t)$", fontsize=7.6, color=C_TEXT, ha="center", va="center")
    ax.text(0.214, 0.212, r"$\mathcal{L}_r = T^2\,\mathrm{KL}(p_t^{(T)}\,\|\,p_s^{(T)})$", fontsize=8.3, color=C_TEXT, ha="center", va="center")
    ax.text(0.214, 0.186, r"$T=2.0$ + Süzgeçli $\mathcal{L}_{\mathrm{pseudo}}$", fontsize=7.4, color="#047857", fontweight="bold", ha="center", va="center")
    ax.text(0.155, 0.160, "Etiketsiz şablon çöküşünü engeller", fontsize=7.2, color=C_MUTED, ha="center", va="center")

    # 3d: L_i (Token MSE + Gram)
    rbox(ax, 0.289, 0.150, 0.248, 0.110, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.413, 0.248, r"Özellik ve İlişkisel Gram Tutarlılığı ($\mathcal{L}_i$)", fontsize=8.0, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    draw_feature_cubes(ax, 0.300, 0.198, n=2, cube_s=0.010)
    ax.text(0.317, 0.181, r"$\mathbf{F}_t$", fontsize=7.8, color=C_TEXT, ha="center", va="center")
    draw_feature_cubes(ax, 0.344, 0.198, n=2, cube_s=0.010, fc="#10b981", tc="#6ee7b7", sc="#047857")
    ax.text(0.361, 0.181, r"$\mathbf{F}_s$", fontsize=7.8, color=C_TEXT, ha="center", va="center")
    ax.text(0.456, 0.214, r"$\mathcal{L}_i = 0.5\,\mathrm{MSE}(\tilde{\mathbf{F}}_s,\tilde{\mathbf{F}}_t)$", fontsize=8.0, color=C_TEXT, ha="center", va="center")
    ax.text(0.456, 0.189, r"$+\;0.5\,(\mathrm{MSE}_{\mathrm{Gram}} + 1 - \cos)$", fontsize=8.0, color=C_BLUE_MID, ha="center", va="center")
    ax.text(0.413, 0.160, "591 Token + Küme içi (B×B) hasta korelasyonu", fontsize=7.2, color=C_MUTED, ha="center", va="center")

    # 3e: Total Loss Footer Box
    rbox(ax, 0.022, 0.062, 0.524, 0.072, fc=C_BG_CARD, ec="#2374d6", lw=1.4, r=0.008)
    ax.text(0.284, 0.120, "Toplam Yarı-Denetimli Eğitim Kaybı (Gauss Ramp-Up Takvimli)", fontsize=8.5, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.284, 0.095, r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_s + \alpha_{\mathrm{mlc}}\mathcal{L}_{\mathrm{mlc}} + \lambda(t)\left(\mathcal{L}_r + \beta \mathcal{L}_i + \gamma \mathcal{L}_{\mathrm{pseudo}}\right)$", fontsize=10.5, fontweight="bold", color=C_TEXT, ha="center", va="center")
    ax.text(0.284, 0.072, r"$\lambda(t)=\exp(-5(1-t/T_{\mathrm{ramp}})^2)$   |   $\alpha_{\mathrm{mlc}}=0.35,\;\beta=0.20,\;\gamma=0.35$   |   Öğrenci gradyanla, Öğretmen EMA ile güncellenir", fontsize=7.6, color=C_MUTED, ha="center", va="center")

    # =====================================================================
    # PANEL 4 CONTENTS: Inference, 3-Mode Outputs & 5 Clinical Error Audits
    # =====================================================================
    # 4.1 Best Teacher -> Beam Search Bar
    rbox(ax, 0.578, 0.366, 0.162, 0.062, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.659, 0.408, "EMA Öğretmen (best_teacher)", fontsize=8.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.659, 0.384, "En yüksek doğrulama skoru", fontsize=7.3, color=C_MUTED, ha="center", va="center")

    arrow(ax, 0.740, 0.397, 0.758, 0.397)

    rbox(ax, 0.758, 0.366, 0.220, 0.062, fc=C_BG_CARD, ec=C_BD_CARD, r=0.007)
    ax.text(0.868, 0.408, "Işın Araması (Beam Search, num_beams=4)", fontsize=8.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    ax.text(0.868, 0.384, "min_len=20 · max_len=120 · no_repeat=4", fontsize=7.3, color=C_MUTED, ha="center", va="center")

    # 3 arrows down to 3 modes
    arrow(ax, 0.785, 0.366, 0.640, 0.344)
    arrow(ax, 0.868, 0.366, 0.778, 0.344)
    arrow(ax, 0.935, 0.366, 0.915, 0.344)

    # 4.2 Three Evaluation Modes
    rbox(ax, 0.578, 0.222, 0.126, 0.120, fc=C_BG_CARD, ec="#2563eb", lw=1.3, r=0.008)
    ax.text(0.641, 0.326, "1. neural", fontsize=8.8, fontweight="bold", color="#1e40af", ha="center", va="center")
    ax.text(0.641, 0.304, "(Saf Nöral BLIP)", fontsize=7.5, fontweight="bold", color=C_BLUE_MID, ha="center", va="center")
    ax.text(0.641, 0.264, "Hiçbir kural veya\nşablon olmadan ham\nçözücü metni\n(Ana bilimsel ölçüt)", fontsize=7.2, color=C_MUTED, ha="center", va="center")

    rbox(ax, 0.715, 0.222, 0.126, 0.120, fc=C_BG_EMERALD, ec=C_BD_EMERALD, lw=1.3, r=0.008)
    ax.text(0.778, 0.326, "2. neural_postproc", fontsize=8.5, fontweight="bold", color="#047857", ha="center", va="center")
    ax.text(0.778, 0.304, "(Yıkıcı Olmayan)", fontsize=7.5, fontweight="bold", color="#059669", ha="center", va="center")
    ax.text(0.778, 0.264, "Tek-açı temizlik +\nanatomik sıralama +\np ≥ 0.72 eksik nötr\nbulgu ekleme", fontsize=7.2, color=C_MUTED, ha="center", va="center")

    rbox(ax, 0.852, 0.222, 0.126, 0.120, fc="#f8fafc", ec="#94a3b8", lw=1.2, r=0.008)
    ax.text(0.915, 0.326, "3. template_only", fontsize=8.6, fontweight="bold", color="#334155", ha="center", va="center")
    ax.text(0.915, 0.304, "(Şablon Referansı)", fontsize=7.5, fontweight="bold", color="#475569", ha="center", va="center")
    ax.text(0.915, 0.264, "Dil üreticisiz, salt\n14-sınıf olasılıkla\nşablon cümle\n(Kontrol referansı)", fontsize=7.2, color=C_MUTED, ha="center", va="center")

    # 4.3 Comprehensive Evaluation + 5 Clinical Error Checks
    rbox(ax, 0.578, 0.062, 0.400, 0.148, fc=C_BG_CARD, ec=C_BD_CARD, lw=1.3, r=0.008)
    ax.text(0.778, 0.194, "Çok-Boyutlu Değerlendirme ve 5 İnce Taneli Klinik Hata Denetimi", fontsize=8.6, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")
    rbox(ax, 0.588, 0.150, 0.380, 0.028, fc=C_BG_SOFT, ec="#9ac7f7", lw=0.8, r=0.005)
    ax.text(0.778, 0.164, "NLG (BLEU-1..4, METEOR, ROUGE-L) · Resmi CheXpert CE · 14-Sınıf AUROC/AUPRC · Vaka Alt-Graf Kartları", fontsize=7.2, fontweight="bold", color=C_BLUE_DARK, ha="center", va="center")

    # 5 Error Audit Badges (Row 1: 3 badges, Row 2: 2 badges)
    audits_top = [
        (0.588, 0.109, 0.122, "1. Yön (Sağ / Sol)", C_BG_ROSE, C_BD_ROSE, "#9f1239"),
        (0.717, 0.109, 0.122, "2. Lob (Üst / Alt)", "#fffbeb", "#f59e0b", "#92400e"),
        (0.846, 0.109, 0.122, "3. Çıkarılmış Tüp FP", C_BG_ROSE, C_BD_ROSE, "#9f1239"),
    ]
    for bx, by, bw, lbl, bfc, bec, btc in audits_top:
        rbox(ax, bx, by, bw, 0.030, fc=bfc, ec=bec, lw=0.9, r=0.005)
        ax.text(bx + bw / 2, by + 0.015, lbl, fontsize=7.4, fontweight="bold", color=btc, ha="center", va="center")

    audits_bot = [
        (0.588, 0.072, 0.190, "4. Yan-Açı & Önceki Tetkik Halüsinasyonu", "#f5f3ff", "#8b5cf6", "#5b21b6"),
        (0.786, 0.072, 0.182, "5. Şiddet Uyumu (Mild/Mod./Severe)", C_BG_EMERALD, C_BD_EMERALD, "#065f46"),
    ]
    for bx, by, bw, lbl, bfc, bec, btc in audits_bot:
        rbox(ax, bx, by, bw, 0.030, fc=bfc, ec=bec, lw=0.9, r=0.005)
        ax.text(bx + bw / 2, by + 0.015, lbl, fontsize=7.4, fontweight="bold", color=btc, ha="center", va="center")

    # =====================================================================
    # BOTTOM LEGEND STRIP
    # =====================================================================
    arrow(ax, 0.025, 0.025, 0.072, 0.025, lw=2.2)
    ax.text(0.080, 0.025, "Düz ok: veri / öznitelik / hedef akışı", fontsize=9.0, fontweight="bold", color=C_BLUE_DARK, ha="left", va="center")

    arrow(ax, 0.285, 0.025, 0.332, 0.025, lw=2.2, dashed=True)
    ax.text(0.340, 0.025, "Kesikli ok: adaptif EMA ağırlık güncellemesi", fontsize=9.0, fontweight="bold", color=C_BLUE_DARK, ha="left", va="center")

    rbox(ax, 0.565, 0.014, 0.024, 0.022, fc=C_BG_TEAL, ec=C_BD_TEAL, lw=1.1, r=0.004)
    ax.text(0.595, 0.025, "Teal bloklar: 14-hastalık kavram & semantik öncül", fontsize=9.0, fontweight="bold", color="#0f766e", ha="left", va="center")

    ax.add_patch(Circle((0.835, 0.025), 0.006, fc="#10b981", ec="#059669", lw=1.0))
    ax.text(0.847, 0.025, "İzole No Finding = 0.0000", fontsize=9.0, fontweight="bold", color="#047857", ha="left", va="center")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print(f"[✓] Saved full architecture diagram: {OUT_PNG}")


if __name__ == "__main__":
    main()
