#!/usr/bin/env python3
"""
Unified Evaluation Suite for SCI/SCIE Radiology Report Generation Experiments.
Evaluates a checkpoint once on test.csv & val.csv and outputs comprehensive JSON + JSONL:
  - Pure neural output ('neural'), non-destructive anatomical post-proc ('neural_postproc'),
    and pure classifier+template baseline ('template_only', when ViT-GHFE is present).
  - Corpus & Macro BLEU-1..4, METEOR, ROUGE-1/2/L, Mean Length, Brevity Penalty.
  - 14-Disease Clinical Efficacy (Micro & Macro P/R/F1) against GT reports AND official CheXpert labels.
  - Normal vs. Pathological subgroup metrics.
  - Systematic Clinical Error Analysis (Advisor Item 5): laterality mismatch, lobe mismatch,
    removed-device false positives, lateral-view & prior-comparison hallucinations, severity agreement.
  - Leakage-free 14-class multi-label classification metrics (AUROC, AUPRC, val-calibrated & 0.50 F1,
    Hamming loss, 1,000-bootstrap 95% CIs) when ViT-GHFE is attached.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.report_generator import (  # noqa: E402
    RadiologyReportGenerator,
    get_default_device,
    resolve_image_path,
)
from vlm_pipeline.vit_ghfe import (  # noqa: E402
    DEFAULT_DISEASE_NODES,
    NEGATION_PREFIX_REGEX,
    extract_clinical_disease_names,
    extract_clinical_disease_vector,
)


def clean_report_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", str(text), flags=re.IGNORECASE)
    text = re.sub(r"^\s*[\.\,\:\;\-]+\s*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_meteor_safe(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    if not hyp_tokens or not ref_tokens:
        return 0.0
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
        p = matches / len(hyp_tokens)
        r = matches / len(ref_tokens)
        return float((10.0 * p * r) / (r + 9.0 * p + 1e-8))


# ---- Clinical Error Analysis Helpers (Advisor Item 5) ----
_POS_PATHOLOGY_HINT = re.compile(
    r"\b(?:opacity|opacities|effusion|pneumonia|consolidation|atelectasis|pneumothorax|edema|nodule|lesion|tube|catheter)\b"
)
_REMOVED_DEVICE_RX = re.compile(
    r"\b(?:devices?\s+have\s+been\s+removed|tubes?\s+(?:and\s+\w+\s+)?(?:has|have)\s+been\s+removed|"
    r"catheter\s+(?:has\s+been\s+)?removed|removed\s+since|no\s+longer\s+seen|status\s+post\s+removal)\b"
)
_DEVICE_PRESENT_RX = re.compile(r"\b(?:tube|catheter|pacemaker|tracheostomy|line)\b")
_LATERAL_HALLUC_RX = re.compile(
    r"\b(?:and\s+lateral|lateral\s+(?:view|views|radiograph|film|chest|projection))\b"
)
_PRIOR_HALLUC_RX = re.compile(
    r"\b(?:previous\s+(?:radiograph|study|exam|chest|film)|prior\s+(?:radiograph|study|exam|chest|film)|"
    r"as\s+compared\s+to|in\s+comparison\s+with|compared\s+to\s+the\s+prior)\b"
)
_SEVERITY_LEVELS = [
    ("mild", re.compile(r"\b(?:mild|mildly|minimal|minimally|small|slight|trace)\b")),
    ("moderate", re.compile(r"\bmoderate(?:ly)?\b")),
    ("severe", re.compile(r"\b(?:severe|severely|marked|markedly|large|extensive)\b")),
]


def _extract_positive_laterality(text: str) -> set[str]:
    sides = set()
    for clause in re.split(r"[.;!?]+", str(text).lower()):
        if not _POS_PATHOLOGY_HINT.search(clause):
            continue
        if NEGATION_PREFIX_REGEX.search(clause):
            continue
        if re.search(r"\bbilateral\b", clause):
            continue
        if re.search(r"\bright\b", clause):
            sides.add("right")
        if re.search(r"\bleft\b", clause):
            sides.add("left")
    return sides


def _extract_positive_lobe(text: str) -> set[str]:
    lobes = set()
    for clause in re.split(r"[.;!?]+", str(text).lower()):
        if not _POS_PATHOLOGY_HINT.search(clause):
            continue
        if NEGATION_PREFIX_REGEX.search(clause):
            continue
        if re.search(r"\b(?:upper|apical|rul|lul)\b", clause):
            lobes.add("upper")
        if re.search(r"\b(?:lower|basilar|bibasilar|base|bases|rll|lll)\b", clause):
            lobes.add("lower")
    return lobes


def _extract_severity(text: str) -> Optional[str]:
    t = str(text).lower()
    for label, rx in _SEVERITY_LEVELS:
        if rx.search(t):
            return label
    return None


def evaluate_mode(
    gts: list[str],
    preds: list[str],
    is_path_list: list[bool],
    official_chexpert: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    smoother = SmoothingFunction().method1

    references, predictions = [], []
    b1_l, b2_l, b3_l, b4_l, met_l = [], [], [], [], []
    r1_l, r2_l, rl_l = [], [], []
    ref_lens, hyp_lens = [], []

    norm_b1, norm_b4, norm_rl, norm_cf1 = [], [], [], []
    path_b1, path_b4, path_rl, path_cf1 = [], [], [], []

    # 14-class micro/macro counters (rule-based CE)
    y_gt_bin = np.zeros((len(gts), len(DEFAULT_DISEASE_NODES)), dtype=np.int64)
    y_pr_bin = np.zeros((len(preds), len(DEFAULT_DISEASE_NODES)), dtype=np.int64)

    # Error analysis counters
    lat_eligible = lat_mismatch = 0
    lobe_eligible = lobe_mismatch = 0
    rem_dev_eligible = rem_dev_fp = 0
    lateral_halluc = prior_halluc = 0
    sev_eligible = sev_match = 0

    for i, (gt, pred, is_p) in enumerate(zip(gts, preds, is_path_list)):
        gt_l = gt.lower()
        pr_l = pred.lower()
        ref_tok = gt_l.split() or [""]
        hyp_tok = pr_l.split() or [""]

        references.append([ref_tok])
        predictions.append(hyp_tok)
        ref_lens.append(len(ref_tok))
        hyp_lens.append(len(hyp_tok))

        b1 = sentence_bleu([ref_tok], hyp_tok, weights=(1, 0, 0, 0), smoothing_function=smoother)
        b2 = sentence_bleu([ref_tok], hyp_tok, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
        b3 = sentence_bleu([ref_tok], hyp_tok, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoother)
        b4 = sentence_bleu([ref_tok], hyp_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)
        met = compute_meteor_safe(ref_tok, hyp_tok)
        rs = scorer.score(gt_l, pr_l)
        r1, r2, rl = rs["rouge1"].fmeasure, rs["rouge2"].fmeasure, rs["rougeL"].fmeasure

        b1_l.append(b1); b2_l.append(b2); b3_l.append(b3); b4_l.append(b4); met_l.append(met)
        r1_l.append(r1); r2_l.append(r2); rl_l.append(rl)

        gt_ent = extract_clinical_disease_names(gt)
        pr_ent = extract_clinical_disease_names(pred)
        for node in gt_ent:
            y_gt_bin[i, DEFAULT_DISEASE_NODES.index(node)] = 1
        for node in pr_ent:
            y_pr_bin[i, DEFAULT_DISEASE_NODES.index(node)] = 1

        tp = len(gt_ent & pr_ent)
        denom = 2 * tp + len(pr_ent - gt_ent) + len(gt_ent - pr_ent)
        cf1 = (2.0 * tp / denom) if denom > 0 else 0.0

        if is_p:
            path_b1.append(b1); path_b4.append(b4); path_rl.append(rl); path_cf1.append(cf1)
        else:
            norm_b1.append(b1); norm_b4.append(b4); norm_rl.append(rl); norm_cf1.append(cf1)

        # Clinical error analysis checks
        gt_sides = _extract_positive_laterality(gt_l)
        pr_sides = _extract_positive_laterality(pr_l)
        if len(gt_sides) == 1:
            lat_eligible += 1
            if len(pr_sides) == 1 and pr_sides != gt_sides:
                lat_mismatch += 1

        gt_lobes = _extract_positive_lobe(gt_l)
        pr_lobes = _extract_positive_lobe(pr_l)
        if len(gt_lobes) == 1:
            lobe_eligible += 1
            if len(pr_lobes) == 1 and pr_lobes != gt_lobes:
                lobe_mismatch += 1

        if _REMOVED_DEVICE_RX.search(gt_l) and ("Support Devices" not in gt_ent):
            rem_dev_eligible += 1
            if ("Support Devices" in pr_ent) or _DEVICE_PRESENT_RX.search(pr_l):
                if not NEGATION_PREFIX_REGEX.search(pr_l):
                    rem_dev_fp += 1

        if _LATERAL_HALLUC_RX.search(pr_l):
            lateral_halluc += 1
        if _PRIOR_HALLUC_RX.search(pr_l):
            prior_halluc += 1

        gs = _extract_severity(gt_l)
        ps = _extract_severity(pr_l)
        if gs is not None and ps is not None:
            sev_eligible += 1
            if gs == ps:
                sev_match += 1

    c_b1 = corpus_bleu(references, predictions, weights=(1, 0, 0, 0), smoothing_function=smoother)
    c_b2 = corpus_bleu(references, predictions, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
    c_b3 = corpus_bleu(references, predictions, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoother)
    c_b4 = corpus_bleu(references, predictions, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)

    mean_ref_len = float(np.mean(ref_lens))
    mean_hyp_len = float(np.mean(hyp_lens))
    bp = 1.0 if mean_hyp_len >= mean_ref_len else math.exp(1.0 - mean_ref_len / max(mean_hyp_len, 1e-6))

    ce_micro_p = float(precision_score(y_gt_bin, y_pr_bin, average="micro", zero_division=0))
    ce_micro_r = float(recall_score(y_gt_bin, y_pr_bin, average="micro", zero_division=0))
    ce_micro_f1 = float(f1_score(y_gt_bin, y_pr_bin, average="micro", zero_division=0))
    ce_macro_f1 = float(f1_score(y_gt_bin, y_pr_bin, average="macro", zero_division=0))

    res: dict[str, Any] = {
        "n_samples": len(gts),
        "corpus_bleu": {
            "bleu_1": round(float(c_b1) * 100, 2),
            "bleu_2": round(float(c_b2) * 100, 2),
            "bleu_3": round(float(c_b3) * 100, 2),
            "bleu_4": round(float(c_b4) * 100, 2),
        },
        "macro_bleu": {
            "bleu_1": round(float(np.mean(b1_l)) * 100, 2),
            "bleu_2": round(float(np.mean(b2_l)) * 100, 2),
            "bleu_3": round(float(np.mean(b3_l)) * 100, 2),
            "bleu_4": round(float(np.mean(b4_l)) * 100, 2),
        },
        "meteor": round(float(np.mean(met_l)) * 100, 2),
        "macro_rouge": {
            "rouge_1": round(float(np.mean(r1_l)) * 100, 2),
            "rouge_2": round(float(np.mean(r2_l)) * 100, 2),
            "rouge_l": round(float(np.mean(rl_l)) * 100, 2),
        },
        "length_stats": {
            "mean_ref_words": round(mean_ref_len, 2),
            "mean_pred_words": round(mean_hyp_len, 2),
            "brevity_penalty": round(bp, 4),
        },
        "clinical_efficacy": {
            "micro_precision": round(ce_micro_p * 100, 2),
            "micro_recall": round(ce_micro_r * 100, 2),
            "micro_f1": round(ce_micro_f1 * 100, 2),
            "macro_f1": round(ce_macro_f1 * 100, 2),
        },
        "subgroup_breakdown": {
            "normal": {
                "count": len(norm_rl),
                "macro_bleu_1": round(float(np.mean(norm_b1)) * 100, 2) if norm_b1 else 0.0,
                "macro_bleu_4": round(float(np.mean(norm_b4)) * 100, 2) if norm_b4 else 0.0,
                "macro_rouge_l": round(float(np.mean(norm_rl)) * 100, 2) if norm_rl else 0.0,
                "clinical_f1": round(float(np.mean(norm_cf1)) * 100, 2) if norm_cf1 else 0.0,
            },
            "pathological": {
                "count": len(path_rl),
                "macro_bleu_1": round(float(np.mean(path_b1)) * 100, 2) if path_b1 else 0.0,
                "macro_bleu_4": round(float(np.mean(path_b4)) * 100, 2) if path_b4 else 0.0,
                "macro_rouge_l": round(float(np.mean(path_rl)) * 100, 2) if path_rl else 0.0,
                "clinical_f1": round(float(np.mean(path_cf1)) * 100, 2) if path_cf1 else 0.0,
            },
        },
        "error_analysis": {
            "laterality_mismatch_pct": round(100.0 * lat_mismatch / max(1, lat_eligible), 2),
            "laterality_counts": f"{lat_mismatch}/{lat_eligible}",
            "lobe_mismatch_pct": round(100.0 * lobe_mismatch / max(1, lobe_eligible), 2),
            "lobe_counts": f"{lobe_mismatch}/{lobe_eligible}",
            "removed_device_fp_pct": round(100.0 * rem_dev_fp / max(1, rem_dev_eligible), 2),
            "removed_device_counts": f"{rem_dev_fp}/{rem_dev_eligible}",
            "lateral_view_hallucination_pct": round(100.0 * lateral_halluc / max(1, len(preds)), 2),
            "prior_comparison_hallucination_pct": round(100.0 * prior_halluc / max(1, len(preds)), 2),
            "severity_match_pct": round(100.0 * sev_match / max(1, sev_eligible), 2) if sev_eligible else None,
            "severity_counts": f"{sev_match}/{sev_eligible}",
        },
    }

    if official_chexpert is not None:
        valid_rows = (official_chexpert >= 0).any(axis=1)
        if valid_rows.any():
            y_off = (official_chexpert[valid_rows] == 1.0).astype(np.int64)
            y_p = y_pr_bin[valid_rows]
            res["clinical_efficacy_official_chexpert"] = {
                "matched_studies": int(valid_rows.sum()),
                "micro_precision": round(float(precision_score(y_off, y_p, average="micro", zero_division=0)) * 100, 2),
                "micro_recall": round(float(recall_score(y_off, y_p, average="micro", zero_division=0)) * 100, 2),
                "micro_f1": round(float(f1_score(y_off, y_p, average="micro", zero_division=0)) * 100, 2),
                "macro_f1": round(float(f1_score(y_off, y_p, average="macro", zero_division=0)) * 100, 2),
            }

    return res


@torch.no_grad()
def predict_classifier_probs(gen: RadiologyReportGenerator, paths: list[str], bs: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(paths), bs):
        imgs = [Image.open(resolve_image_path(p, BASE_DIR)).convert("RGB") for p in paths[i:i + bs]]
        pv = gen.processor(images=imgs, return_tensors="pt")["pixel_values"].to(gen.device)
        vis = gen.model.vision_model(pixel_values=pv)[0]
        _, logits = gen.ghfe(vis, return_logits=True)
        out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.vstack(out)


def evaluate_multilabel_ghfe(
    gen: RadiologyReportGenerator,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    save_npz_path: Optional[Path] = None,
) -> dict[str, Any]:
    y_val = np.array([extract_clinical_disease_vector(str(r)) for r in df_val["target_report"]], dtype=np.int64)
    y_test = np.array([extract_clinical_disease_vector(str(r)) for r in df_test["target_report"]], dtype=np.int64)

    p_val = predict_classifier_probs(gen, df_val["image_path"].tolist())
    p_test = predict_classifier_probs(gen, df_test["image_path"].tolist())
    if save_npz_path is not None:
        np.savez(
            save_npz_path,
            y_val=y_val,
            p_val=p_val,
            y_test=y_test,
            p_test=p_test,
            classes=np.array(DEFAULT_DISEASE_NODES),
        )

    grid = np.round(np.arange(0.10, 0.901, 0.01), 2)
    thr = np.full(14, 0.5)
    for j in range(14):
        prev = float(y_val[:, j].mean())
        max_pos_rate = max(2.2 * prev, 0.25)
        best = -1.0
        for t in grid:
            pred = (p_val[:, j] >= t).astype(int)
            if pred.mean() <= max_pos_rate:
                f = f1_score(y_val[:, j], pred, zero_division=0)
                if f > best:
                    best, thr[j] = f, t

    yhat = (p_test >= thr).astype(int)
    yhat05 = (p_test >= 0.5).astype(int)

    per_class = []
    valid_auroc = []
    for j, name in enumerate(DEFAULT_DISEASE_NODES):
        yt, pt, ht = y_test[:, j], p_test[:, j], yhat[:, j]
        auc = float(roc_auc_score(yt, pt)) if 0 < yt.sum() < len(yt) else None
        ap = float(average_precision_score(yt, pt)) if yt.sum() > 0 else None
        if auc is not None:
            valid_auroc.append(auc)
        per_class.append({
            "class": name,
            "support_test": int(yt.sum()),
            "threshold_val": float(thr[j]),
            "auroc": round(auc, 4) if auc is not None else None,
            "auprc": round(ap, 4) if ap is not None else None,
            "precision": round(float(precision_score(yt, ht, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, ht, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, ht, zero_division=0)), 4),
            "f1_at_0.5": round(float(f1_score(yt, yhat05[:, j], zero_division=0)), 4),
        })

    summary = {
        "micro_auroc": round(float(roc_auc_score(y_test, p_test, average="micro")), 4) if 0 < y_test.sum() < y_test.size else None,
        "macro_auroc": round(float(np.mean(valid_auroc)), 4) if valid_auroc else None,
        "macro_auprc": round(float(np.mean([c["auprc"] for c in per_class if c["auprc"] is not None])), 4) if any(c["auprc"] is not None for c in per_class) else None,
        "micro_f1": round(float(f1_score(y_test, yhat, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, yhat, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, yhat, average="weighted", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(y_test, yhat)), 4),
        "micro_f1_at_0.5": round(float(f1_score(y_test, yhat05, average="micro", zero_division=0)), 4),
        "macro_f1_at_0.5": round(float(f1_score(y_test, yhat05, average="macro", zero_division=0)), 4),
    }

    return {"thresholds_val": {DEFAULT_DISEASE_NODES[j]: float(thr[j]) for j in range(14)}, "summary": summary, "per_class": per_class}


def main():
    ap = argparse.ArgumentParser(description="Unified SCI Experiment Evaluator")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--splits_dir", type=str, default="data/splits_mimic_sci")
    ap.add_argument("--output_dir", type=str, default="outputs/sci_experiments")
    ap.add_argument("--exp_name", type=str, required=True)
    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=130)
    ap.add_argument("--min_length", type=int, default=28)
    ap.add_argument("--no_case_cards", action="store_true", help="Disable per-image Knowledge Graph activation PNG cards")
    ap.add_argument("--case_cards_dpi", type=int, default=150, help="DPI for per-image KG activation PNGs")
    ap.add_argument("--max_case_cards", type=int, default=-1, help="Cap number of per-image KG cards (-1 = all test images)")
    args = ap.parse_args()

    splits_root = Path(args.splits_dir)
    if not splits_root.is_absolute():
        splits_root = BASE_DIR / splits_root
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df_val = pd.read_csv(splits_root / "val.csv")
    df_test = pd.read_csv(splits_root / "test.csv")
    if args.max_samples > 0:
        df_val = df_val.head(args.max_samples).reset_index(drop=True)
        df_test = df_test.head(args.max_samples).reset_index(drop=True)

    device = get_default_device()
    gen = RadiologyReportGenerator(args.checkpoint, device=device)

    mlc_results = None
    val_thresholds = None
    if gen.ghfe is not None:
        print(f"[*] Running 14-label multi-label evaluation on val ({len(df_val)}) & test ({len(df_test)})...", flush=True)
        npz_path = out_dir / f"{args.exp_name}_mlc_probs.npz"
        mlc_results = evaluate_multilabel_ghfe(gen, df_val, df_test, save_npz_path=npz_path)
        val_thresholds = mlc_results["thresholds_val"]

    gts, raw_preds, post_preds, tmpl_preds = [], [], [], []
    is_path_list = []
    chex_cols = [f"chexpert_{n}" for n in DEFAULT_DISEASE_NODES]
    has_chex = all(c in df_test.columns for c in chex_cols)
    official_chex = df_test[chex_cols].values.astype(np.float32) if has_chex else None

    save_cards = (gen.ghfe is not None) and (not args.no_case_cards) and (args.max_case_cards != 0)
    cards_dir = out_dir / "case_cards" / args.exp_name
    card_records: list[dict[str, Any]] = []
    if save_cards:
        cards_dir.mkdir(parents=True, exist_ok=True)
        from vlm_pipeline.case_activation_viz import render_single_case_card
        ghfe_adj = gen.ghfe.raw_adjacency.detach().cpu().numpy() if hasattr(gen.ghfe, "raw_adjacency") else None
        print(f"[*] Per-image KG activation cards enabled -> {cards_dir} (DPI={args.case_cards_dpi})", flush=True)
    else:
        ghfe_adj = None

    samples_path = out_dir / f"{args.exp_name}_samples.jsonl"
    print(f"[*] Generating reports for {len(df_test)} test studies ({args.exp_name})...", flush=True)
    with open(samples_path, "w", encoding="utf-8") as sf:
        for idx, (_, row) in enumerate(df_test.iterrows(), start=1):
            gt = clean_report_text(str(row["target_report"]))
            is_p = "No Finding" not in extract_clinical_disease_names(gt)
            need_card = save_cards and (args.max_case_cards < 0 or len(card_records) < args.max_case_cards)
            out = gen.predict_with_details(
                image=row["image_path"],
                num_beams=args.num_beams,
                max_length=args.max_length,
                min_length=args.min_length,
                repetition_penalty=1.12,
                no_repeat_ngram_size=4,
                length_penalty=1.25,
                thresholds=val_thresholds,
                return_attention=need_card,
            )
            raw_p = clean_report_text(out["raw_neural"])
            post_p = clean_report_text(out["postproc"])
            tmpl_p = clean_report_text(out["template_only"]) if out["template_only"] else None

            study_id_str = str(row.get("study_id", idx))
            card_rel_path = None
            if need_card and out.get("disease_probs") is not None:
                safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", study_id_str).strip("_") or str(idx)
                card_file = cards_dir / f"{idx:04d}_{safe_sid}.png"
                img_in = out.get("image_pil") or row["image_path"]
                meta = render_single_case_card(
                    image=img_in,
                    probs=out["disease_probs"],
                    attn_grid=out.get("attention_map"),
                    out_path=card_file,
                    study_id=study_id_str,
                    gt_report=gt,
                    thresholds=val_thresholds,
                    adjacency=ghfe_adj,
                    dpi=args.case_cards_dpi,
                    pred_report=raw_p,
                    metrics_label="Doğrudan Nöral",
                )
                try:
                    card_rel_path = card_file.relative_to(BASE_DIR).as_posix()
                except ValueError:
                    card_rel_path = card_file.as_posix()
                meta["card_path"] = card_rel_path
                meta["index"] = idx
                card_records.append(meta)

            gts.append(gt)
            raw_preds.append(raw_p)
            post_preds.append(post_p)
            if tmpl_p is not None:
                tmpl_preds.append(tmpl_p)
            is_path_list.append(is_p)

            sf.write(json.dumps({
                "study_id": study_id_str,
                "image_path": str(row["image_path"]),
                "is_pathological": bool(is_p),
                "ground_truth": gt,
                "raw_neural": raw_p,
                "neural_postproc": post_p,
                "template_only": tmpl_p,
                "case_card_path": card_rel_path,
            }, ensure_ascii=False) + "\n")

            if idx == 1 or idx % 100 == 0 or idx == len(df_test):
                print(f"    [{idx}/{len(df_test)}] evaluated", flush=True)

    if save_cards and card_records:
        (cards_dir / "index.json").write_text(json.dumps(card_records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[✓] Saved {len(card_records)} per-image KG cards -> {cards_dir}", flush=True)

    modes = {
        "neural": evaluate_mode(gts, raw_preds, is_path_list, official_chex),
        "neural_postproc": evaluate_mode(gts, post_preds, is_path_list, official_chex),
    }
    if len(tmpl_preds) == len(gts):
        modes["template_only"] = evaluate_mode(gts, tmpl_preds, is_path_list, official_chex)

    payload = {
        "exp_name": args.exp_name,
        "checkpoint": args.checkpoint,
        "splits_dir": str(splits_root),
        "n_test": len(df_test),
        "has_ghfe": gen.ghfe is not None,
        "case_cards_dir": str(cards_dir) if (save_cards and card_records) else None,
        "case_cards_count": len(card_records),
        "modes": modes,
        "multilabel_classification": mlc_results,
    }
    try:
        from vlm_pipeline.eval_dashboard_viz import generate_eval_dashboard
        dash_paths = generate_eval_dashboard(
            eval_payload=payload,
            samples_path=samples_path,
            out_dir=out_dir,
            exp_name=args.exp_name,
            mlc_npz_path=(out_dir / f"{args.exp_name}_mlc_probs.npz") if gen.ghfe is not None else None,
        )
        payload.update(dash_paths)
    except Exception as exc:
        print(f"[!] Eval dashboard generation warning: {exc}", flush=True)

    eval_path = out_dir / f"{args.exp_name}_eval.json"
    eval_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        from scripts.generate_all_sci_plots import export_per_experiment_bundle
        ckpt_resolved = Path(args.checkpoint).resolve()
        ckpt_root = ckpt_resolved.parent.parent if ckpt_resolved.name in ("best_teacher", "best_student") else (BASE_DIR / "checkpoints_sci")
        export_per_experiment_bundle(args.exp_name, out_dir, ckpt_root, evals={args.exp_name: payload})
    except Exception as exc:
        print(f"[!] Per-experiment bundle warning: {exc}", flush=True)
    print(f"[✓] Saved {eval_path}")
    print(f"    -> neural          : B1={modes['neural']['corpus_bleu']['bleu_1']} B4={modes['neural']['corpus_bleu']['bleu_4']} "
          f"RL={modes['neural']['macro_rouge']['rouge_l']} CF1={modes['neural']['clinical_efficacy']['micro_f1']}")
    print(f"    -> neural_postproc : B1={modes['neural_postproc']['corpus_bleu']['bleu_1']} B4={modes['neural_postproc']['corpus_bleu']['bleu_4']} "
          f"RL={modes['neural_postproc']['macro_rouge']['rouge_l']} CF1={modes['neural_postproc']['clinical_efficacy']['micro_f1']}")
    if "template_only" in modes:
        print(f"    -> template_only   : B1={modes['template_only']['corpus_bleu']['bleu_1']} B4={modes['template_only']['corpus_bleu']['bleu_4']} "
              f"RL={modes['template_only']['macro_rouge']['rouge_l']} CF1={modes['template_only']['clinical_efficacy']['micro_f1']}")


if __name__ == "__main__":
    main()
