#!/usr/bin/env python3
"""
Evaluate Newly Trained Multi-View BLIP-RAMT + GHFE Model (checkpoints/blip_multiview_ghfe_ramt).
Tests on 10 Selected Dual-View Cases from data/splits_multiview/test.csv.
Evaluates Dual-View (Frontal + Lateral) vs Frontal-Only and compares against Ground Truth.
Saves all outputs to outputs/multiview_evaluation/
"""

import os
import sys
import json
import re
from pathlib import Path
import pandas as pd
from PIL import Image

import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.report_generator import RadiologyReportGenerator, get_default_device

TARGET_STUDIES = [
    {
        "study_id": "CXR1139",
        "category": "Pathological",
        "condition": "Cardiomegaly, increased interstitial opacities (Interstitial Edema)"
    },
    {
        "study_id": "CXR1233",
        "category": "Pathological",
        "condition": "Enlarged cardiomediastinal silhouette, low lung volumes, elevation of diaphragm"
    },
    {
        "study_id": "CXR1317",
        "category": "Pathological",
        "condition": "Minimal atelectasis in left lung base"
    },
    {
        "study_id": "CXR1076",
        "category": "Pathological",
        "condition": "Posterior lower chest opacity seen on lateral view (LL Consolidation / Pneumonia)"
    },
    {
        "study_id": "CXR1534",
        "category": "Pathological",
        "condition": "Aortic atherosclerosis, tortuous aorta, thoracic spine osteophytes"
    },
    {
        "study_id": "CXR1044",
        "category": "Pathological",
        "condition": "Clearing of left effusion, left base atelectasis"
    },
    {
        "study_id": "CXR1324",
        "category": "Pathological",
        "condition": "Dextroscoliosis of the thoracic spine"
    },
    {
        "study_id": "CXR1023",
        "category": "Normal",
        "condition": "Normal cardiac silhouette and mediastinum, clear lungs, no edema"
    },
    {
        "study_id": "CXR103",
        "category": "Normal",
        "condition": "Clear lungs without focal airspace disease, no effusion or pneumothorax"
    },
    {
        "study_id": "CXR1239",
        "category": "Normal",
        "condition": "No unusual findings, normal heart size, clear lungs"
    }
]

def clean_report_text(text: str) -> str:
    """Removes prompt prefix and normalizes punctuation/spacing."""
    if not text:
        return ""
    text = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[\.\,\:\;\-]+\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def compute_metrics(reference: str, hypothesis: str, scorer: rouge_scorer.RougeScorer):
    """Computes BLEU-1, BLEU-2, BLEU-4, and ROUGE-L."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not hyp_tokens or not ref_tokens:
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu4": 0.0, "rougeL": 0.0}

    smoother = SmoothingFunction().method1
    b1 = sentence_bleu([ref_tokens], hyp_tokens, weights=(1.0, 0, 0, 0), smoothing_function=smoother)
    b2 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
    b4 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)

    rouge_scores = scorer.score(reference.lower(), hypothesis.lower())
    rouge_l = rouge_scores["rougeL"].fmeasure

    return {
        "bleu1": round(b1 * 100, 2),
        "bleu2": round(b2 * 100, 2),
        "bleu4": round(b4 * 100, 2),
        "rougeL": round(rouge_l * 100, 2)
    }

def main():
    device = get_default_device()
    print(f"[*] Running Multi-View Evaluation on device: {device}")

    output_dir = BASE_DIR / "outputs" / "multiview_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    test_csv_path = BASE_DIR / "data" / "splits_multiview" / "test.csv"
    df = pd.read_csv(test_csv_path)

    student_dir = BASE_DIR / "checkpoints" / "blip_multiview_ghfe_ramt" / "best_student"
    teacher_dir = BASE_DIR / "checkpoints" / "blip_multiview_ghfe_ramt" / "best_teacher"

    print(f"[*] Loading Multi-View Teacher from: {teacher_dir}")
    teacher_gen = RadiologyReportGenerator(model_name_or_path=str(teacher_dir), device=device)

    print(f"[*] Loading Multi-View Student from: {student_dir}")
    student_gen = RadiologyReportGenerator(model_name_or_path=str(student_dir), device=device)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    results = []

    print("\n" + "="*80)
    print("STARTING MULTI-VIEW INFERENCE ON 10 DUAL-VIEW TEST STUDIES")
    print("="*80)

    for idx, case_meta in enumerate(TARGET_STUDIES, 1):
        study_id = case_meta["study_id"]
        row_match = df[df["study_id"] == study_id]
        if row_match.empty:
            print(f"[!] Study {study_id} not found in test.csv")
            continue

        row = row_match.iloc[0]
        f_path = Path(row["frontal_image_path"])
        l_path = Path(row["lateral_image_path"])
        ground_truth = str(row["target_report"]).strip()

        print(f"\n---> [{idx}/10] Testing Study {study_id} ({case_meta['category']})")
        print(f"     Condition: {case_meta['condition']}")
        print(f"     Frontal: {f_path.name} | Lateral: {l_path.name}")

        # 1. Dual-View Inference (Teacher)
        raw_dual_teacher = teacher_gen.generate_report(image=f_path, image_lateral=l_path, prompt="chest x-ray report:", max_length=120)
        clean_dual_teacher = clean_report_text(raw_dual_teacher)

        # 2. Dual-View Inference (Student)
        raw_dual_student = student_gen.generate_report(image=f_path, image_lateral=l_path, prompt="chest x-ray report:", max_length=120)
        clean_dual_student = clean_report_text(raw_dual_student)

        # 3. Frontal-Only Fallback Inference (Teacher)
        raw_single_teacher = teacher_gen.generate_report(image=f_path, image_lateral=None, prompt="chest x-ray report:", max_length=120)
        clean_single_teacher = clean_report_text(raw_single_teacher)

        # Metrics
        dual_t_metrics = compute_metrics(ground_truth, clean_dual_teacher, scorer)
        dual_s_metrics = compute_metrics(ground_truth, clean_dual_student, scorer)
        single_t_metrics = compute_metrics(ground_truth, clean_single_teacher, scorer)

        case_res = {
            "case_number": idx,
            "study_id": study_id,
            "category": case_meta["category"],
            "condition": case_meta["condition"],
            "ground_truth": ground_truth,
            "dual_view_teacher_report": clean_dual_teacher,
            "dual_view_teacher_metrics": dual_t_metrics,
            "dual_view_student_report": clean_dual_student,
            "dual_view_student_metrics": dual_s_metrics,
            "frontal_only_teacher_report": clean_single_teacher,
            "frontal_only_teacher_metrics": single_t_metrics,
            "frontal_image_path": str(f_path),
            "lateral_image_path": str(l_path)
        }
        results.append(case_res)

        print(f"     [GT]: {ground_truth[:80]}...")
        print(f"     [DUAL TEACHER]: {clean_dual_teacher[:80]}... (ROUGE-L: {dual_t_metrics['rougeL']}%)")
        print(f"     [SINGLE TEACHER]: {clean_single_teacher[:80]}... (ROUGE-L: {single_t_metrics['rougeL']}%)")

    # Save JSON
    json_path = output_dir / "predictions.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] Saved predictions JSON to {json_path}")

    # Save CSV
    csv_rows = []
    for r in results:
        csv_rows.append({
            "Case": r["case_number"],
            "Study ID": r["study_id"],
            "Category": r["category"],
            "Condition": r["condition"],
            "Ground Truth": r["ground_truth"],
            "Dual-View Report (Teacher)": r["dual_view_teacher_report"],
            "Dual-View ROUGE-L": r["dual_view_teacher_metrics"]["rougeL"],
            "Dual-View BLEU-1": r["dual_view_teacher_metrics"]["bleu1"],
            "Dual-View BLEU-4": r["dual_view_teacher_metrics"]["bleu4"],
            "Frontal-Only Report (Teacher)": r["frontal_only_teacher_report"],
            "Frontal-Only ROUGE-L": r["frontal_only_teacher_metrics"]["rougeL"]
        })
    csv_df = pd.DataFrame(csv_rows)
    csv_path = output_dir / "comparison_table.csv"
    csv_df.to_csv(csv_path, index=False)
    print(f"[✓] Saved comparison table to {csv_path}")

    # Calculate Macro Averages
    avg_dual_rl = sum(r["dual_view_teacher_metrics"]["rougeL"] for r in results) / len(results)
    avg_dual_b1 = sum(r["dual_view_teacher_metrics"]["bleu1"] for r in results) / len(results)
    avg_dual_b4 = sum(r["dual_view_teacher_metrics"]["bleu4"] for r in results) / len(results)

    avg_single_rl = sum(r["frontal_only_teacher_metrics"]["rougeL"] for r in results) / len(results)
    avg_single_b1 = sum(r["frontal_only_teacher_metrics"]["bleu1"] for r in results) / len(results)
    avg_single_b4 = sum(r["frontal_only_teacher_metrics"]["bleu4"] for r in results) / len(results)

    # Build Markdown Report
    md = []
    md.append("# Multi-View BLIP-RAMT + GHFE 10 Dual-View Test Değerlendirme Raporu")
    md.append("### Mimari: Çift Açılı (Frontal + Lateral) Cross-Attention + ViT-GHFE Bilgi Grafı")
    md.append(f"**Eğitilen Model:** `checkpoints/blip_multiview_ghfe_ramt` (Best Val Loss: 0.8632)\n")
    md.append("## 1. Genel Performans ve Çift Açı Karşılaştırması\n")
    md.append("| Metrik | Dual-View (Frontal + Lateral) | Frontal-Only (Sadece Ön Çekim) | Çift Açı Kazanımı |")
    md.append("|---|---|---|---|")
    md.append(f"| **ROUGE-L** | **%{avg_dual_rl:.2f}** | %{avg_single_rl:.2f} | {'+%' + str(round(avg_dual_rl - avg_single_rl, 2)) if avg_dual_rl >= avg_single_rl else '-%' + str(round(avg_single_rl - avg_dual_rl, 2))} |")
    md.append(f"| **BLEU-1** | **%{avg_dual_b1:.2f}** | %{avg_single_b1:.2f} | {'+%' + str(round(avg_dual_b1 - avg_single_b1, 2)) if avg_dual_b1 >= avg_single_b1 else '-%' + str(round(avg_single_b1 - avg_dual_b1, 2))} |")
    md.append(f"| **BLEU-4** | **%{avg_dual_b4:.2f}** | %{avg_single_b4:.2f} | - |\n")

    md.append("## 2. 10 Vaka Bazlı Yan Yana Karşılaştırma\n")

    for r in results:
        md.append(f"### Vaka {r['case_number']}: `{r['study_id']}` ({r['category']})")
        md.append(f"- **Klinik Durum:** {r['condition']}")
        md.append(f"- **Ground Truth (Referans Rapor):**\n  > \"{r['ground_truth']}\"")
        md.append(f"- **Multi-View Üretimi (Frontal + Lateral):**\n  > \"{r['dual_view_teacher_report']}\"\n  *(ROUGE-L: %{r['dual_view_teacher_metrics']['rougeL']}, BLEU-1: %{r['dual_view_teacher_metrics']['bleu1']}, BLEU-4: %{r['dual_view_teacher_metrics']['bleu4']})*")
        md.append(f"- **Frontal-Only Üretimi (Sadece Ön):**\n  > \"{r['frontal_only_teacher_report']}\"\n  *(ROUGE-L: %{r['frontal_only_teacher_metrics']['rougeL']})*\n")
        md.append("---\n")

    md_path = output_dir / "MULTIVIEW_EVALUATION_REPORT.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[✓] Saved markdown report to {md_path}")
    print("\n" + "="*80)
    print("EVALUATION FINISHED SUCCESSFULLY")
    print("="*80)

if __name__ == "__main__":
    main()
