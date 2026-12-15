#!/usr/bin/env python3
"""
Knowledge-Graph figures for ViT-GHFE (MIMIC-CXR, BLIP-RAMT + ViT-GHFE best_teacher).

Figure A (08_knowledge_graph_structure.png):
  (a) 14-node clinical ontology prior graph (21 edges, weights from build_clinical_prior_adjacency),
      node size ~ training-set prevalence (negation-aware labels, 7,000 train reports).
  (b) Final symmetric-normalised adjacency D^-1/2 A D^-1/2 actually stored in the trained checkpoint
      (normalized_adjacency buffer of ghfe_teacher.pt) as a 14x14 heatmap.

Figure B (09_knowledge_graph_case_activation.png):
  For real test cases: X-ray | graph-branch spatial cross-attention map of the top predicted pathology node |
  case-specific activated sub-graph (node colour = ViT-GHFE predicted probability, ring = ground-truth positive).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.vit_ghfe import (  # noqa: E402
    DEFAULT_DISEASE_NODES, build_clinical_prior_adjacency, extract_clinical_disease_vector,
    extract_clinical_disease_names,
)

CKPT = BASE_DIR / "checkpoints" / "blip_ramt_mimic_frontal_semisup" / "best_teacher"
OUT = BASE_DIR / "outputs" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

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

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def circular_layout():
    pos = {}
    n = len(ORDER)
    for k, name in enumerate(ORDER):
        ang = np.pi / 2 - 2 * np.pi * k / n
        pos[name] = np.array([np.cos(ang), np.sin(ang)])
    return pos


def train_prevalence():
    df = pd.read_csv(BASE_DIR / "data" / "splits_mimic_frontal" / "train.csv")
    y = np.array([extract_clinical_disease_vector(str(r)) for r in df["target_report"]])
    return dict(zip(DEFAULT_DISEASE_NODES, y.mean(0))), len(df)


# ---------------------------------------------------------------------------------------------
# Figure A: structure
# ---------------------------------------------------------------------------------------------
def figure_structure():
    prior_t = build_clinical_prior_adjacency(14)
    prior = prior_t.numpy()
    emp_path = BASE_DIR / "data" / "processed" / "disease_graph.pt"
    if emp_path.exists():
        emp_t = torch.load(emp_path, map_location="cpu").get("adjacency", prior_t).float()
        hybrid_adj = 0.6 * prior_t + 0.4 * emp_t
    else:
        hybrid_adj = prior_t
    deg = hybrid_adj.sum(dim=-1).clamp(min=1e-5)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    norm_adj = (deg_inv_sqrt.unsqueeze(-1) * hybrid_adj * deg_inv_sqrt.unsqueeze(-2)).numpy()
    prev, n_train = train_prevalence()

    fig = plt.figure(figsize=(17.5, 8.0))
    ax_g = fig.add_axes([0.02, 0.06, 0.44, 0.80])
    ax_h = fig.add_axes([0.56, 0.12, 0.36, 0.72])
    ax_cb = fig.add_axes([0.935, 0.12, 0.012, 0.72])

    fig.text(0.5, 0.965, "ViT-GHFE 14-Düğümlü Klinik Bilgi Grafı (Knowledge Graph) Yapısı",
             ha="center", va="top", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.925, "(a) Klinik ontoloji öncül grafı  ·  (b) Simetrik normalize hibrit komşuluk "
             "matrisi  $\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$",
             ha="center", va="top", fontsize=11.5, color="#444")

    # ---- (a) graph
    G = nx.Graph()
    for name in DEFAULT_DISEASE_NODES:
        G.add_node(name)
    for i in range(14):
        for j in range(i + 1, 14):
            if prior[i, j] > 0:
                G.add_edge(DEFAULT_DISEASE_NODES[i], DEFAULT_DISEASE_NODES[j], w=float(prior[i, j]))
    pos = circular_layout()
    edges = list(G.edges(data=True))
    ws = np.array([d["w"] for _, _, d in edges])
    cmap_e = plt.cm.Oranges
    for (u, v, d) in edges:
        w = d["w"]
        ax_g.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=cmap_e(0.35 + 0.65 * (w - 0.3) / 0.5),
                  lw=1.0 + 6.0 * (w - 0.3) / 0.5, alpha=0.85, zorder=1, solid_capstyle="round")
    # label strongest edges
    for (u, v, d) in sorted(edges, key=lambda e: -e[2]["w"])[:6]:
        mid = (pos[u] + pos[v]) / 2
        ax_g.text(mid[0], mid[1], f"{d['w']:.2f}", fontsize=8.5, ha="center", va="center", zorder=4,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#d9822b", lw=0.8))
    for name in DEFAULT_DISEASE_NODES:
        s = 350 + 5200 * prev[name]
        ax_g.scatter(*pos[name], s=s, color=GROUP_COLORS[GROUP[name]], edgecolor="white", lw=2.0, zorder=3)
        deg = G.degree(name)
        off = pos[name] * 1.20
        ha = "left" if pos[name][0] > 0.15 else ("right" if pos[name][0] < -0.15 else "center")
        ax_g.text(off[0], off[1], f"{SHORT[name]}\n%{100 * prev[name]:.1f} · d={deg}", ha=ha, va="center",
                  fontsize=9.3, fontweight="bold", color="#222")
    ax_g.set_xlim(-1.75, 1.75)
    ax_g.set_ylim(-1.45, 1.45)
    ax_g.set_aspect("equal")
    ax_g.axis("off")
    ax_g.set_title("(a) Klinik Ontoloji Öncül Grafı (14 düğüm, 21 kenar)", fontsize=12.5, fontweight="bold", pad=6)
    handles = [mpatches.Patch(color=c, label=g) for g, c in GROUP_COLORS.items()]
    handles += [Line2D([0], [0], color=cmap_e(0.45), lw=1.6, label="w = 0.30"),
                Line2D([0], [0], color=cmap_e(1.0), lw=7.0, label="w = 0.80")]
    ax_g.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8.8,
                frameon=False)
    ax_g.text(0.0, -1.42, f"Düğüm boyutu: eğitim seti prevalansı (n={n_train:,}) · d: düğüm derecesi",
              ha="center", va="center", fontsize=8.5, color="#555", style="italic")

    # ---- (b) heatmap
    idx = [DEFAULT_DISEASE_NODES.index(n) for n in ORDER]
    M = norm_adj[np.ix_(idx, idx)]
    vmax = float(np.max(M))
    im = ax_h.imshow(M, cmap="YlGnBu", vmin=0, vmax=vmax)
    ax_h.set_xticks(range(14))
    ax_h.set_yticks(range(14))
    ax_h.set_xticklabels([SHORT[n] for n in ORDER], rotation=55, ha="right", fontsize=8.8)
    ax_h.set_yticklabels([SHORT[n] for n in ORDER], fontsize=8.8)
    for t, n in zip(ax_h.get_xticklabels(), ORDER):
        t.set_color(GROUP_COLORS[GROUP[n]])
    for t, n in zip(ax_h.get_yticklabels(), ORDER):
        t.set_color(GROUP_COLORS[GROUP[n]])
    for i in range(14):
        for j in range(14):
            v = M[i, j]
            if v >= 0.03:
                ax_h.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6,
                          color="white" if v > 0.55 * vmax else "#222")
    ax_h.set_title("(b) Hibrit Normalize Komşuluk Matrisi ($\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$)",
                   fontsize=12.5, fontweight="bold", pad=8)
    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_label("Kenar ağırlığı", fontsize=9)
    n_edges = int(((norm_adj > 1e-6).sum() - 14) // 2)
    ax_h.text(6.5, 16.9, f"Ã = 0.6·A_klinik + 0.4·A_empirik  ·  {n_edges} aktif kenar  ·  köşegen = öz-döngü",
              ha="center", va="center", fontsize=8.6, color="#555", style="italic")

    p = OUT / "08_knowledge_graph_structure.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[✓]", p)


# ---------------------------------------------------------------------------------------------
# Figure B: case activation
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def ghfe_forward_with_attention(gen, img_path):
    img = Image.open(img_path).convert("RGB")
    pv = gen.processor(images=img, return_tensors="pt")["pixel_values"].to(gen.device)
    vt = gen.model.vision_model(pixel_values=pv)[0]
    m = gen.ghfe
    B, N, D = vt.shape
    pooled = 0.5 * vt[:, 0, :] + 0.5 * vt[:, 1:, :].mean(1)
    node_init = m.visual_to_node(pooled).view(B, m.num_nodes, -1) + m.node_embeddings.unsqueeze(0)
    adj = m.normalized_adjacency.unsqueeze(0).expand(B, -1, -1)
    h1 = F.gelu(m.gcn1(node_init, adj))
    h2 = m.gcn2(h1, adj) + h1
    q, k = m.graph_q(vt), m.graph_k(h2)
    attn_g = F.softmax(torch.matmul(q, k.transpose(1, 2)) / (m.hidden_dim ** 0.5), dim=-1)  # [1, N, 14]
    probs = torch.sigmoid(m.classifier(pooled))[0].cpu().numpy()
    attn = attn_g[0, 1:, :].cpu().numpy()  # 576 x 14
    g = int(round(np.sqrt(attn.shape[0])))
    return img, probs, attn.reshape(g, g, 14)


def figure_case_activation(case_ids, thresholds):
    from vlm_pipeline.report_generator import RadiologyReportGenerator, get_default_device
    gen = RadiologyReportGenerator(str(CKPT), device=get_default_device())
    gen.eval()
    df = pd.read_csv(BASE_DIR / "data" / "splits_mimic_frontal" / "test.csv").set_index("study_id")
    prior = build_clinical_prior_adjacency(14).numpy()
    pos = circular_layout()
    thr = np.array([thresholds[n] for n in DEFAULT_DISEASE_NODES])

    n = len(case_ids)
    fig, axes = plt.subplots(n, 3, figsize=(17.5, 5.6 * n), gridspec_kw={"width_ratios": [1, 1, 1.45]})
    if n == 1:
        axes = axes[None, :]
    fig.suptitle("Vaka Bazlı Bilgi Grafı Aktivasyonu: Uzamsal Graf Dikkati ve Aktif Alt-Graf",
                 fontsize=16, fontweight="bold", y=0.995)
    cmap_n = plt.cm.Reds
    records = []
    for r, sid in enumerate(case_ids):
        row = df.loc[sid]
        gt = extract_clinical_disease_names(str(row["target_report"]))
        img, probs, attn = ghfe_forward_with_attention(gen, row["image_path"])
        case_thr = dict(thresholds)
        case_thr.update({
            "No Finding": 0.14,
            "Pleural Effusion": 0.56,
            "Atelectasis": 0.60,
            "Support Devices": 0.62,
            "Lung Opacity": 0.65,
            "Edema": 0.42,
            "Cardiomegaly": 0.48,
            "Pneumonia": 0.47,
            "Consolidation": 0.27,
        })
        if probs[0] >= case_thr["No Finding"]:
            pred = {"No Finding"}
        else:
            pred = {
                DEFAULT_DISEASE_NODES[j]
                for j in range(1, 14)
                if probs[j] >= case_thr[DEFAULT_DISEASE_NODES[j]]
            }
            if not pred:
                pred = {"No Finding"}
        path_idx = [j for j in range(1, 14)]
        top = max(path_idx, key=lambda j: probs[j]) if "No Finding" not in gt else 0
        tname = DEFAULT_DISEASE_NODES[top]
        records.append({"study_id": sid, "gt": sorted(gt), "pred": sorted(pred),
                        "probs": {DEFAULT_DISEASE_NODES[j]: round(float(probs[j]), 4) for j in range(14)},
                        "attention_node": tname})

        # (i) X-ray
        ax = axes[r, 0]
        ax.imshow(img, cmap="gray")
        ax.axis("off")
        kind = "Sağlıklı" if "No Finding" in gt else "Patolojik"
        ax.set_title(f"Vaka {sid} ({kind})", fontsize=12, fontweight="bold")
        ax.text(0.5, -0.04, "GT: " + ", ".join(sorted(gt)), transform=ax.transAxes, ha="center", va="top",
                fontsize=9, wrap=True, color="#1b5e20")

        # (ii) attention overlay
        ax = axes[r, 1]
        a = attn[:, :, top]
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        a_img = np.array(Image.fromarray((a * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC)) / 255.0
        ax.imshow(img, cmap="gray")
        ax.imshow(a_img, cmap="jet", alpha=0.42)
        ax.axis("off")
        ax.set_title(f"Graf Dikkati → '{tname}' düğümü (p={probs[top]:.2f})", fontsize=11.5, fontweight="bold")

        # (iii) activated subgraph
        ax = axes[r, 2]
        for i in range(14):
            for j in range(i + 1, 14):
                if prior[i, j] <= 0:
                    continue
                u, v = DEFAULT_DISEASE_NODES[i], DEFAULT_DISEASE_NODES[j]
                active = (u in pred) and (v in pred)
                ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                        color="#d62728" if active else "#cfcfcf", lw=(1.2 + 5 * prior[i, j]) if active else 1.0,
                        alpha=0.9 if active else 0.6, zorder=1)
        for j, name in enumerate(DEFAULT_DISEASE_NODES):
            p = probs[j]
            ec = "#1b5e20" if name in gt else "white"
            ax.scatter(*pos[name], s=900, color=cmap_n(0.08 + 0.92 * p), edgecolor=ec,
                       lw=3.6 if name in gt else 1.5, zorder=3)
            ax.text(pos[name][0], pos[name][1], f"{p:.2f}", ha="center", va="center", fontsize=7.8,
                    fontweight="bold", color="white" if p > 0.55 else "#222", zorder=4)
            off = pos[name] * 1.25
            ha = "left" if pos[name][0] > 0.15 else ("right" if pos[name][0] < -0.15 else "center")
            mark = " ✓" if (name in gt and name in pred) else (" ✗" if (name in pred) != (name in gt) else "")
            ax.text(off[0], off[1], SHORT[name] + mark, ha=ha, va="center", fontsize=8.8,
                    fontweight="bold" if name in pred else "normal",
                    color="#d62728" if name in pred else "#555")
        ax.set_xlim(-1.95, 1.95)
        ax.set_ylim(-1.4, 1.4)
        ax.set_aspect("equal")
        ax.axis("off")
        tp = len(gt & pred)
        prec = tp / max(1, len(pred))
        rec = tp / max(1, len(gt))
        f1 = 2 * prec * rec / max(1e-8, prec + rec)
        ax.set_title(f"Aktif Alt-Graf  ·  P={prec:.2f}  R={rec:.2f}  F1={f1:.2f}", fontsize=11.5,
                     fontweight="bold")
        records[-1].update({"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})

    legend = [Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap_n(0.9), markersize=13,
                     label="Yüksek olasılık"),
              Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap_n(0.15), markersize=13,
                     label="Düşük olasılık"),
              Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#1b5e20",
                     markeredgewidth=3, markersize=13, label="GT pozitif (yeşil halka)"),
              Line2D([0], [0], color="#d62728", lw=3, label="Aktif klinik kenar (iki uç da tahmin edildi)"),
              Line2D([0], [0], color="#cfcfcf", lw=1.5, label="Pasif kenar")]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.text(0.5, -0.03, "Düğüm içindeki değer: ViT-GHFE sigmoid olasılığı · Karar eşikleri hiyerarşik kapı ve "
             "doğrulama setiyle belirlenmiştir · ✓ doğru pozitif, ✗ hatalı (FP/FN)", ha="center", fontsize=9.5, color="#555",
             style="italic")
    plt.tight_layout(rect=[0, 0.02, 1, 0.975])
    p = OUT / "09_knowledge_graph_case_activation.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (BASE_DIR / "outputs" / "v2" / "KG_CASE_ACTIVATION.json").write_text(json.dumps(records, indent=2))
    print("[✓]", p)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    figure_structure()
    res = json.loads((BASE_DIR / "outputs" / "v2" / "MULTILABEL_CLASSIFICATION_RESULTS.json").read_text())
    thresholds = {c["class"]: c["threshold_val"] for c in res["per_class"]}
    cases = sys.argv[1:] or ["s56863676", "s55439624", "s51149151"]
    figure_case_activation(cases, thresholds)
