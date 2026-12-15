#!/usr/bin/env python3
"""
14-Label Multi-Label Classification Evaluation of the ViT-GHFE Semantic Branch.

Protocol (leakage-free):
  1. Ground-truth 14-dim label vectors are extracted from the reference reports with the
     negation-aware rule-based extractor (CheXpert 14-class taxonomy) in vlm_pipeline.vit_ghfe.
  2. Sigmoid probabilities of the ViT-GHFE classifier head are computed for val (2,000) and test (1,000).
  3. Per-class decision thresholds are selected on the VALIDATION set (max F1),
     then applied unchanged to the TEST set.
  4. Reports per-class AUROC / AUPRC / Precision / Recall / F1 / Support, micro & macro averages,
     example-based metrics (Hamming loss, subset accuracy, sample-F1) and 95% bootstrap CIs.

Outputs:
  outputs/v2/multilabel_probs.npz
  outputs/v2/MULTILABEL_CLASSIFICATION_RESULTS.json
  outputs/v2/MULTILABEL_CLASSIFICATION_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, hamming_loss, accuracy_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.report_generator import RadiologyReportGenerator, get_default_device  # noqa: E402
from vlm_pipeline.vit_ghfe import DEFAULT_DISEASE_NODES, extract_clinical_disease_vector  # noqa: E402


@torch.no_grad()
def predict_probs(gen: RadiologyReportGenerator, paths: list[str], bs: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        pv = gen.processor(images=imgs, return_tensors="pt")["pixel_values"].to(gen.device)
        vis = gen.model.vision_model(pixel_values=pv)[0]
        _, logits = gen.ghfe(vis, return_logits=True)
        out.append(torch.sigmoid(logits).float().cpu().numpy())
        print(f"    {min(i + bs, len(paths))}/{len(paths)}", end="\r")
    print()
    return np.vstack(out)


def labels_from_csv(df: pd.DataFrame) -> np.ndarray:
    return np.array([extract_clinical_disease_vector(str(r)) for r in df["target_report"]], dtype=np.int64)


def select_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    grid = np.round(np.arange(0.10, 0.901, 0.01), 2)
    thr = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        prev = float(y[:, j].mean())
        max_pos_rate = max(2.2 * prev, 0.25)
        best = -1.0
        for t in grid:
            pred = (p[:, j] >= t).astype(int)
            if pred.mean() <= max_pos_rate:
                f = f1_score(y[:, j], pred, zero_division=0)
                if f > best:
                    best, thr[j] = f, t
    return thr


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def bootstrap_ci(y, p, yhat, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    stats = {"micro_auroc": [], "macro_auroc": [], "micro_f1": [], "macro_f1": []}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yb, pb, hb = y[idx], p[idx], yhat[idx]
        valid = [j for j in range(y.shape[1]) if 0 < yb[:, j].sum() < n]
        stats["micro_auroc"].append(roc_auc_score(yb[:, valid], pb[:, valid], average="micro"))
        stats["macro_auroc"].append(np.mean([roc_auc_score(yb[:, j], pb[:, j]) for j in valid]))
        stats["micro_f1"].append(f1_score(yb, hb, average="micro", zero_division=0))
        stats["macro_f1"].append(f1_score(yb, hb, average="macro", zero_division=0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="checkpoints/blip_ramt_mimic_frontal_semisup/best_teacher")
    ap.add_argument("--val_csv", default="data/splits_mimic_frontal/val.csv")
    ap.add_argument("--test_csv", default="data/splits_mimic_frontal/test.csv")
    ap.add_argument("--reuse_probs", action="store_true", help="Reuse cached outputs/v2/multilabel_probs.npz")
    args = ap.parse_args()

    out_dir = BASE_DIR / "outputs" / "v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "multilabel_probs.npz"

    df_val = pd.read_csv(BASE_DIR / args.val_csv)
    df_test = pd.read_csv(BASE_DIR / args.test_csv)
    y_val, y_test = labels_from_csv(df_val), labels_from_csv(df_test)

    if args.reuse_probs and cache.exists():
        d = np.load(cache, allow_pickle=True)
        p_val, p_test = d["p_val"], d["p_test"]
    else:
        gen = RadiologyReportGenerator(args.model_path, device=get_default_device())
        gen.eval()
        print("[*] Validation probabilities...")
        p_val = predict_probs(gen, df_val["image_path"].tolist())
        print("[*] Test probabilities...")
        p_test = predict_probs(gen, df_test["image_path"].tolist())
        np.savez(cache, p_val=p_val, p_test=p_test, y_val=y_val, y_test=y_test,
                 test_study_ids=df_test["study_id"].values, classes=np.array(DEFAULT_DISEASE_NODES))

    thr = select_thresholds(y_val, p_val)
    yhat = (p_test >= thr).astype(int)
    yhat05 = (p_test >= 0.5).astype(int)

    per_class = []
    for j, name in enumerate(DEFAULT_DISEASE_NODES):
        yt, pt, ht = y_test[:, j], p_test[:, j], yhat[:, j]
        per_class.append({
            "class": name,
            "support_test": int(yt.sum()),
            "prevalence_test": round(float(yt.mean()) * 100, 2),
            "support_val": int(y_val[:, j].sum()),
            "threshold_val": float(thr[j]),
            "auroc": round(safe_auc(yt, pt), 4),
            "auprc": round(float(average_precision_score(yt, pt)), 4) if yt.sum() > 0 else None,
            "precision": round(float(precision_score(yt, ht, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, ht, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, ht, zero_division=0)), 4),
            "f1_at_0.5": round(float(f1_score(yt, yhat05[:, j], zero_division=0)), 4),
        })

    aurocs = [c["auroc"] for c in per_class]
    summary = {
        "micro_auroc": round(float(roc_auc_score(y_test, p_test, average="micro")), 4),
        "macro_auroc": round(float(np.nanmean(aurocs)), 4),
        "macro_auroc_13_pathologies": round(float(np.nanmean(aurocs[1:])), 4),
        "macro_auprc": round(float(np.mean([c["auprc"] for c in per_class])), 4),
        "micro_precision": round(float(precision_score(y_test, yhat, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y_test, yhat, average="micro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_test, yhat, average="micro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_test, yhat, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_test, yhat, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, yhat, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, yhat, average="weighted", zero_division=0)), 4),
        "sample_f1": round(float(f1_score(y_test, yhat, average="samples", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(y_test, yhat)), 4),
        "subset_accuracy": round(float(accuracy_score(y_test, yhat)), 4),
        "micro_f1_at_0.5": round(float(f1_score(y_test, yhat05, average="micro", zero_division=0)), 4),
        "macro_f1_at_0.5": round(float(f1_score(y_test, yhat05, average="macro", zero_division=0)), 4),
        "avg_labels_per_study_gt": round(float(y_test.sum(1).mean()), 3),
        "avg_labels_per_study_pred": round(float(yhat.sum(1).mean()), 3),
    }
    ci = bootstrap_ci(y_test, p_test, yhat)
    summary["ci95"] = {k: [round(a, 4), round(b, 4)] for k, (a, b) in ci.items()}

    # Second operating point: fixed default threshold 0.5 (no calibration)
    summary_05 = {
        "micro_precision": round(float(precision_score(y_test, yhat05, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y_test, yhat05, average="micro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_test, yhat05, average="micro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_test, yhat05, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_test, yhat05, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, yhat05, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, yhat05, average="weighted", zero_division=0)), 4),
        "sample_f1": round(float(f1_score(y_test, yhat05, average="samples", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(y_test, yhat05)), 4),
        "subset_accuracy": round(float(accuracy_score(y_test, yhat05)), 4),
        "avg_labels_per_study_pred": round(float(yhat05.sum(1).mean()), 3),
    }
    ci05 = bootstrap_ci(y_test, p_test, yhat05)
    summary_05["ci95_micro_f1"] = [round(ci05["micro_f1"][0], 4), round(ci05["micro_f1"][1], 4)]
    for j, c in enumerate(per_class):
        c["precision_at_0.5"] = round(float(precision_score(y_test[:, j], yhat05[:, j], zero_division=0)), 4)
        c["recall_at_0.5"] = round(float(recall_score(y_test[:, j], yhat05[:, j], zero_division=0)), 4)

    res = {
        "model_path": args.model_path,
        "n_val": int(len(y_val)), "n_test": int(len(y_test)),
        "threshold_protocol": "per-class F1-optimal threshold selected on validation set, applied to test set",
        "label_source": "negation-aware rule-based 14-class extractor (CheXpert taxonomy) applied to reference reports",
        "per_class": per_class, "summary": summary, "summary_at_0.5": summary_05,
    }
    (out_dir / "MULTILABEL_CLASSIFICATION_RESULTS.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    lines = ["# ViT-GHFE 14-Label Multi-Label Classification (MIMIC-CXR Test, N=1000)", "",
             "| Class | Support | Thr(val) | AUROC | AUPRC | P | R | F1 |", "|---|---|---|---|---|---|---|---|"]
    for c in per_class:
        lines.append(f"| {c['class']} | {c['support_test']} | {c['threshold_val']:.2f} | {c['auroc']:.4f} | "
                     f"{c['auprc']:.4f} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} |")
    lines += ["", "## Val-calibrated thresholds", "```", json.dumps(summary, indent=2), "```",
              "", "## Fixed threshold 0.5", "```", json.dumps(summary_05, indent=2), "```"]
    (out_dir / "MULTILABEL_CLASSIFICATION_REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
