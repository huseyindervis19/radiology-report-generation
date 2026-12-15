"""
Per-Image Knowledge Graph Case Activation Visualizer.
Generates a clean standalone or embedded 3-panel visualization for every test or live image:
  1. Original Chest X-Ray + Ground Truth / Prediction caption
  2. Spatial Graph Attention Heatmap overlaid on X-Ray for the dominant node
  3. 14-Node Active Knowledge Subgraph with probabilities, active red clinical edges,
     green GT rings, and Precision / Recall / F1 summary.

Supports both offscreen atomic PNG rendering (`render_single_case_card`) and live
embedded Qt canvas rendering (`draw_case_activation_figure`).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import textwrap
from typing import Any, Optional, Union

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
import numpy as np
from PIL import Image
from rouge_score import rouge_scorer

from vlm_pipeline.report_generator import resolve_image_path
from vlm_pipeline.vit_ghfe import (
    DEFAULT_DISEASE_NODES,
    build_clinical_prior_adjacency,
    extract_clinical_disease_names,
)

_ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
_SMOOTHER = SmoothingFunction().method1


def _compute_meteor_safe(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    try:
        from nltk.translate.meteor_score import single_meteor_score
        return float(single_meteor_score(ref_tokens, hyp_tokens))
    except Exception:
        ref_stems = [w[:5] for w in ref_tokens]
        hyp_stems = [w[:5] for w in hyp_tokens]
        matches = 0
        used = [False] * len(ref_stems)
        for hw in hyp_stems:
            for i, rw in enumerate(ref_stems):
                if not used[i] and hw == rw:
                    matches += 1
                    used[i] = True
                    break
        if matches == 0:
            return 0.0
        p = matches / max(1, len(hyp_tokens))
        r = matches / max(1, len(ref_tokens))
        return float((10.0 * p * r) / (r + 9.0 * p + 1e-8))


def compute_single_case_metrics(gt_text: str, pred_text: str) -> Optional[dict[str, Any]]:
    """Computes BLEU-1..4, ROUGE-1/2/L, METEOR, Clinical-P/R/F1, and word counts for a single case."""
    gt_clean = re.sub(r"\s+", " ", str(gt_text or "").strip().lower())
    pr_clean = re.sub(r"\s+", " ", str(pred_text or "").strip().lower())
    if not gt_clean or not pr_clean:
        return None

    ref_tok = gt_clean.split() or [""]
    hyp_tok = pr_clean.split() or [""]

    b1 = sentence_bleu([ref_tok], hyp_tok, weights=(1, 0, 0, 0), smoothing_function=_SMOOTHER)
    b2 = sentence_bleu([ref_tok], hyp_tok, weights=(0.5, 0.5, 0, 0), smoothing_function=_SMOOTHER)
    b3 = sentence_bleu([ref_tok], hyp_tok, weights=(0.33, 0.33, 0.33, 0), smoothing_function=_SMOOTHER)
    b4 = sentence_bleu([ref_tok], hyp_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=_SMOOTHER)
    met = _compute_meteor_safe(ref_tok, hyp_tok)
    rs = _ROUGE_SCORER.score(gt_clean, pr_clean)

    gt_ent = extract_clinical_disease_names(gt_clean)
    pr_ent = extract_clinical_disease_names(pr_clean)
    tp = len(gt_ent & pr_ent)
    cp = tp / max(1, len(pr_ent)) if pr_ent else (1.0 if not gt_ent else 0.0)
    cr = tp / max(1, len(gt_ent)) if gt_ent else (1.0 if not pr_ent else 0.0)
    denom = 2 * tp + len(pr_ent - gt_ent) + len(gt_ent - pr_ent)
    cf1 = (2.0 * tp / denom) if denom > 0 else (1.0 if not gt_ent and not pr_ent else 0.0)

    return {
        "bleu_1": round(float(b1) * 100.0, 2),
        "bleu_2": round(float(b2) * 100.0, 2),
        "bleu_3": round(float(b3) * 100.0, 2),
        "bleu_4": round(float(b4) * 100.0, 2),
        "rouge_1": round(float(rs["rouge1"].fmeasure) * 100.0, 2),
        "rouge_2": round(float(rs["rouge2"].fmeasure) * 100.0, 2),
        "rouge_l": round(float(rs["rougeL"].fmeasure) * 100.0, 2),
        "meteor": round(float(met) * 100.0, 2),
        "clinical_precision": round(float(cp) * 100.0, 2),
        "clinical_recall": round(float(cr) * 100.0, 2),
        "clinical_f1": round(float(cf1) * 100.0, 2),
        "pred_words": len(pr_clean.split()),
        "gt_words": len(gt_clean.split()),
    }

SHORT_LABELS: dict[str, str] = {
    "No Finding": "No Finding",
    "Enlarged Cardiomediastinum": "Enl. Cardiomed.",
    "Cardiomegaly": "Cardiomegaly",
    "Edema": "Edema",
    "Lung Opacity": "Lung Opacity",
    "Consolidation": "Consolidation",
    "Pneumonia": "Pneumonia",
    "Atelectasis": "Atelectasis",
    "Lung Lesion": "Lung Lesion",
    "Pleural Effusion": "Pleural Effusion",
    "Pneumothorax": "Pneumothorax",
    "Pleural Other": "Pleural Other",
    "Fracture": "Fracture",
    "Support Devices": "Support Devices",
}


def format_display_study_id(study_id: str, max_len: int = 18) -> str:
    """Shortens long UUID filenames cleanly so subplot titles never collide."""
    s = str(study_id or "vaka").strip()
    if len(s) <= max_len:
        return s
    return f"{s[:8]}…{s[-6:]}"


def circular_layout(names: list[str] | None = None) -> dict[str, np.ndarray]:
    nodes = names or DEFAULT_DISEASE_NODES
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(nodes), endpoint=False)
    return {name: np.array([np.cos(a), np.sin(a)]) for name, a in zip(nodes, angles)}


def predict_disease_set(
    probs: np.ndarray | list[float],
    thresholds: Optional[dict[str, float]] = None,
) -> set[str]:
    """Hierarchical 14-class prediction: 'No Finding' gate vs active pathology nodes."""
    p = np.asarray(probs, dtype=float)
    thr_map = {n: 0.50 for n in DEFAULT_DISEASE_NODES}
    thr_map["No Finding"] = 0.35
    if thresholds:
        thr_map.update(thresholds)

    path_pred = {
        DEFAULT_DISEASE_NODES[j]
        for j in range(1, len(DEFAULT_DISEASE_NODES))
        if p[j] >= thr_map[DEFAULT_DISEASE_NODES[j]]
    }
    if p[0] >= thr_map["No Finding"] and not path_pred:
        return {"No Finding"}
    if not path_pred:
        return {"No Finding"}
    return path_pred


def _load_pil(image: Union[Image.Image, str, Path]) -> Image.Image:
    if isinstance(image, (str, Path)):
        return Image.open(str(resolve_image_path(image))).convert("RGB")
    return image.convert("RGB")


def draw_case_preview_placeholder(
    fig: Figure,
    image: Union[Image.Image, str, Path],
    study_id: str,
    gt_report: str = "",
) -> None:
    """Draws Panel 1 with the loaded X-Ray and clean instructions in Panels 2 & 3 before inference."""
    img_pil = _load_pil(image)
    short_sid = format_display_study_id(study_id)
    has_gt = bool(gt_report and gt_report.strip())
    gt_set = extract_clinical_disease_names(gt_report) if has_gt else set()

    fig.clear()
    fig.set_facecolor("#FFFFFF")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.48], "wspace": 0.16})
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.12, wspace=0.16)

    ax0 = axes[0]
    ax0.imshow(img_pil, cmap="gray", interpolation="lanczos")
    ax0.axis("off")
    ax0.set_title(f"Vaka {short_sid}", fontsize=10.5, fontweight="bold", color="#111827", pad=8)
    if has_gt:
        gt_str = textwrap.fill("GT: " + ", ".join(sorted(gt_set)), width=36)
        ax0.text(0.5, -0.04, gt_str, transform=ax0.transAxes, ha="center", va="top",
                 fontsize=8.2, color="#1b5e20", fontweight="bold")
    else:
        ax0.text(0.5, -0.04, "Röntgen yüklendi — analiz bekleniyor", transform=ax0.transAxes,
                 ha="center", va="top", fontsize=8.2, color="#475569", fontweight="bold")

    for ax, ttl, msg in [
        (axes[1], "Uzamsal Graf Dikkati (Isı Haritası)",
         "▶ 'Rapor Üret (Canlı)' butonuna basın.\n\nEn baskın hastalık düğümünün\nuzamsal graf dikkati burada görünecek."),
        (axes[2], "Aktif Bilgi Grafı (14 Hastalık)",
         "ViT-GHFE 14-hastalık olasılıkları,\naktif klinik kenarlar ve alt-graf\nburada anında çizilecektir."),
    ]:
        ax.set_facecolor("#F8FAFC")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")
        ax.set_title(ttl, fontsize=10.5, fontweight="bold", color="#334155", pad=8)
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes,
                fontsize=9.5, color="#475569")


def draw_case_activation_figure(
    fig: Figure,
    image: Union[Image.Image, str, Path],
    probs: Optional[Union[np.ndarray, list[float]]],
    attn_grid: Optional[np.ndarray],
    study_id: str,
    gt_report: str = "",
    thresholds: Optional[dict[str, float]] = None,
    adjacency: Optional[np.ndarray] = None,
    show_suptitle: bool = True,
    compact: bool = False,
    pred_report: str = "",
    case_metrics: Optional[dict[str, Any]] = None,
    metrics_label: str = "Nöral",
) -> dict[str, Any]:
    """
    Renders the 3-panel Knowledge Graph Case Activation figure onto a supplied Matplotlib `Figure`.
    Uses explicit `subplots_adjust` margins and middle-truncated IDs so titles never overlap.
    """
    img_pil = _load_pil(image)
    short_sid = format_display_study_id(study_id, max_len=16 if compact else 20)
    has_gt = bool(gt_report and gt_report.strip())
    gt_set: set[str] = extract_clinical_disease_names(gt_report) if has_gt else set()

    fig.clear()
    fig.set_facecolor("#FFFFFF")

    if probs is None or len(probs) != len(DEFAULT_DISEASE_NODES):
        axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.48], "wspace": 0.16})
        fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.12, wspace=0.16)
        axes[0].imshow(img_pil, cmap="gray", interpolation="lanczos")
        axes[0].axis("off")
        axes[0].set_title(f"Vaka {short_sid}", fontsize=10.5, fontweight="bold", color="#111827", pad=8)
        for ax, ttl in [(axes[1], "Uzamsal Graf Dikkati"), (axes[2], "Aktif Alt-Graf")]:
            ax.set_facecolor("#F8FAFC")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(ttl, fontsize=10.5, fontweight="bold", color="#334155", pad=8)
            ax.text(0.5, 0.5, "Bu checkpoint'te ViT-GHFE\nmodülü bulunmuyor.",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9.5, color="#64748B")
        return {"study_id": str(study_id), "gt": sorted(gt_set), "pred": []}

    p_arr = np.asarray(probs, dtype=float)
    pred_set = predict_disease_set(p_arr, thresholds=thresholds)
    if case_metrics is None and has_gt and pred_report and pred_report.strip():
        case_metrics = compute_single_case_metrics(gt_report, pred_report)

    # Pick dominant node for spatial attention map
    if has_gt:
        if "No Finding" in gt_set and gt_set == {"No Finding"}:
            top_idx = 0
        else:
            top_idx = max(range(1, len(DEFAULT_DISEASE_NODES)), key=lambda j: p_arr[j])
    else:
        if pred_set == {"No Finding"}:
            top_idx = 0
        else:
            top_idx = max(range(1, len(DEFAULT_DISEASE_NODES)), key=lambda j: p_arr[j])
    top_name = DEFAULT_DISEASE_NODES[top_idx]
    top_short = SHORT_LABELS.get(top_name, top_name)

    adj = adjacency if adjacency is not None else build_clinical_prior_adjacency(len(DEFAULT_DISEASE_NODES)).numpy()
    pos = circular_layout()
    cmap_n = matplotlib.colormaps["Reds"]

    t_fs = 10.2 if compact else 11.2
    c_fs = 7.8 if compact else 8.6
    n_sz = 580 if compact else 840
    n_fs = 6.9 if compact else 7.6
    l_fs = 7.4 if compact else 8.4

    has_banner = bool(case_metrics and not compact)
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.0, 1.0, 1.48], "wspace": 0.16})
    top_margin = 0.81 if (show_suptitle and has_banner) else (0.85 if show_suptitle else 0.91)
    fig.subplots_adjust(left=0.02, right=0.98, top=top_margin, bottom=0.16, wspace=0.16)

    if show_suptitle:
        fig.suptitle(
            "Vaka Bazlı Bilgi Grafı Aktivasyonu: Uzamsal Graf Dikkati ve Aktif Alt-Graf",
            fontsize=12.5 if compact else 14.5,
            fontweight="bold",
            y=0.975,
            color="#111827",
        )
    if has_banner and case_metrics is not None:
        m = case_metrics
        banner_txt = (
            f"Rapor Metrikleri ({metrics_label})  |  "
            f"BLEU-1: {m['bleu_1']:.2f}  ·  BLEU-2: {m['bleu_2']:.2f}  ·  "
            f"BLEU-3: {m['bleu_3']:.2f}  ·  BLEU-4: {m['bleu_4']:.2f}  ·  "
            f"ROUGE-L: {m['rouge_l']:.2f}  ·  METEOR: {m['meteor']:.2f}  ·  "
            f"Klinik-F1: {m['clinical_f1']:.2f}"
        )
        fig.text(
            0.5, 0.918, banner_txt,
            ha="center", va="center", fontsize=8.9, fontweight="bold", color="#1E3A8A",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE", "linewidth": 1.0},
        )

    # Panel 1: Original X-Ray + GT/Pred
    ax0 = axes[0]
    ax0.imshow(img_pil, cmap="gray", interpolation="lanczos")
    ax0.axis("off")
    if has_gt:
        kind = "Sağlıklı" if "No Finding" in gt_set else "Patolojik"
        ax0.set_title(f"Vaka {short_sid} ({kind})", fontsize=t_fs, fontweight="bold", color="#111827", pad=8)
        gt_str = textwrap.fill("GT: " + ", ".join(sorted(gt_set)), width=38)
        ax0.text(
            0.5, -0.035, gt_str,
            transform=ax0.transAxes, ha="center", va="top",
            fontsize=c_fs, color="#1b5e20", fontweight="bold",
        )
    else:
        ax0.set_title(f"Vaka {short_sid} (Canlı)", fontsize=t_fs, fontweight="bold", color="#111827", pad=8)
        pred_str = textwrap.fill("Tahmin: " + ", ".join(sorted(pred_set)), width=38)
        ax0.text(
            0.5, -0.035, pred_str,
            transform=ax0.transAxes, ha="center", va="top",
            fontsize=c_fs, color="#1e3a8a", fontweight="bold",
        )

    # Panel 2: Spatial Graph Attention Heatmap
    ax1 = axes[1]
    ax1.imshow(img_pil, cmap="gray", interpolation="lanczos")
    if attn_grid is not None and attn_grid.ndim == 3 and top_idx < attn_grid.shape[2]:
        a = attn_grid[:, :, top_idx].astype(np.float32)
        a_min, a_max = float(a.min()), float(a.max())
        a_norm = (a - a_min) / (a_max - a_min + 1e-8)
        a_img = (
            np.array(
                Image.fromarray((a_norm * 255).astype(np.uint8)).resize(
                    img_pil.size, Image.Resampling.BICUBIC
                )
            )
            / 255.0
        )
        ax1.imshow(a_img, cmap="jet", alpha=0.38, interpolation="bilinear")
    ax1.axis("off")
    ax1.set_title(
        f"Graf Dikkati → '{top_short}' (p={p_arr[top_idx]:.2f})",
        fontsize=t_fs,
        fontweight="bold",
        color="#111827",
        pad=8,
    )

    # Panel 3: Activated 14-Node Knowledge Subgraph
    ax2 = axes[2]
    for i in range(len(DEFAULT_DISEASE_NODES)):
        for j in range(i + 1, len(DEFAULT_DISEASE_NODES)):
            w = float(adj[i, j])
            if w <= 1e-4:
                continue
            u, v = DEFAULT_DISEASE_NODES[i], DEFAULT_DISEASE_NODES[j]
            active = (u in pred_set) and (v in pred_set)
            ax2.plot(
                [pos[u][0], pos[v][0]],
                [pos[u][1], pos[v][1]],
                color="#d62728" if active else "#cfcfcf",
                lw=(1.2 + 4.2 * w) if active else 0.9,
                alpha=0.92 if active else 0.55,
                zorder=1,
            )

    for j, name in enumerate(DEFAULT_DISEASE_NODES):
        prob = float(p_arr[j])
        is_gt = has_gt and (name in gt_set)
        is_pred = name in pred_set
        ec = "#1b5e20" if is_gt else "white"
        ax2.scatter(
            *pos[name],
            s=n_sz,
            color=cmap_n(0.08 + 0.92 * prob),
            edgecolor=ec,
            linewidths=3.0 if is_gt else 1.3,
            zorder=3,
        )
        ax2.text(
            pos[name][0], pos[name][1], f"{prob:.2f}",
            ha="center", va="center", fontsize=n_fs, fontweight="bold",
            color="white" if prob > 0.55 else "#222222", zorder=4,
        )
        off = pos[name] * 1.24
        ha = "left" if pos[name][0] > 0.15 else ("right" if pos[name][0] < -0.15 else "center")
        if has_gt:
            mark = " ✓" if (is_gt and is_pred) else (" ✗" if (is_pred != is_gt) else "")
        else:
            mark = " ✓" if is_pred else ""
        ax2.text(
            off[0], off[1], SHORT_LABELS.get(name, name) + mark,
            ha=ha, va="center", fontsize=l_fs,
            fontweight="bold" if is_pred else "normal",
            color="#d62728" if is_pred else "#4b5563",
        )

    ax2.set_xlim(-1.98, 1.98)
    ax2.set_ylim(-1.38, 1.38)
    ax2.set_aspect("equal")
    ax2.axis("off")

    prec = rec = f1 = None
    if has_gt:
        tp = len(gt_set & pred_set)
        prec = tp / max(1, len(pred_set))
        rec = tp / max(1, len(gt_set))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ax2.set_title(
            f"Aktif Alt-Graf  ·  P={prec:.2f}  R={rec:.2f}  F1={f1:.2f}",
            fontsize=t_fs,
            fontweight="bold",
            color="#111827",
            pad=8,
        )
    else:
        ax2.set_title(
            f"Aktif Alt-Graf (Tahmin Edilen Düğümler: {len(pred_set)})",
            fontsize=t_fs,
            fontweight="bold",
            color="#111827",
            pad=8,
        )

    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap_n(0.9), markersize=9 if compact else 11, label="Yüksek olasılık"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap_n(0.15), markersize=9 if compact else 11, label="Düşük olasılık"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#1b5e20", markeredgewidth=2.5, markersize=9 if compact else 11, label="GT pozitif (yeşil halka)"),
        Line2D([0], [0], color="#d62728", lw=2.5, label="Aktif klinik kenar (iki uç da tahmin edildi)"),
        Line2D([0], [0], color="#cfcfcf", lw=1.4, label="Pasif kenar"),
    ]
    fig.legend(
        handles=legend, loc="lower center", ncol=5, fontsize=8.0 if compact else 9.0,
        frameon=False, bbox_to_anchor=(0.5, 0.036 if compact else 0.038),
    )
    if not compact:
        fig.text(
            0.5, 0.008,
            "Düğüm içindeki değer: ViT-GHFE sigmoid olasılığı · Karar eşikleri doğrulama setiyle belirlenmiştir · ✓ doğru tahmin, ✗ hatalı (FP/FN)",
            ha="center", fontsize=8.3, color="#4b5563", style="italic",
        )

    return {
        "study_id": str(study_id),
        "gt": sorted(gt_set) if has_gt else [],
        "pred": sorted(pred_set),
        "attention_node": top_name,
        "attention_prob": round(float(p_arr[top_idx]), 4),
        "precision": round(float(prec), 4) if prec is not None else None,
        "recall": round(float(rec), 4) if rec is not None else None,
        "f1": round(float(f1), 4) if f1 is not None else None,
        "nlg_metrics": case_metrics,
        "probs": {DEFAULT_DISEASE_NODES[j]: round(float(p_arr[j]), 4) for j in range(len(DEFAULT_DISEASE_NODES))},
    }


def render_single_case_card(
    image: Union[Image.Image, str, Path],
    probs: Union[np.ndarray, list[float]],
    attn_grid: Optional[np.ndarray],
    out_path: Union[str, Path],
    study_id: str,
    gt_report: str = "",
    thresholds: Optional[dict[str, float]] = None,
    adjacency: Optional[np.ndarray] = None,
    dpi: int = 150,
    pred_report: str = "",
    case_metrics: Optional[dict[str, Any]] = None,
    metrics_label: str = "Nöral",
) -> dict[str, Any]:
    """
    Renders a crisp standalone 3-panel Knowledge Graph Activation card and writes atomically to `out_path`.
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(17.5, 6.4), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    meta = draw_case_activation_figure(
        fig=fig,
        image=image,
        probs=probs,
        attn_grid=attn_grid,
        study_id=study_id,
        gt_report=gt_report,
        thresholds=thresholds,
        adjacency=adjacency,
        show_suptitle=True,
        compact=False,
        pred_report=pred_report,
        case_metrics=case_metrics,
        metrics_label=metrics_label,
    )

    tmp_p = out_p.with_name(out_p.name + ".tmp")
    fig.savefig(tmp_p, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    os.replace(tmp_p, out_p)
    meta["card_path"] = str(out_p)
    return meta
