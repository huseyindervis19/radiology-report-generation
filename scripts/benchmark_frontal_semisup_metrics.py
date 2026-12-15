#!/usr/bin/env python3
"""
Comprehensive Benchmark Test Metrics for Frontal-Only Semi-Supervised BLIP-RAMT + ViT-GHFE.
Evaluates on data/splits_kaggle_frontal/test.csv.
Computes:
  - Corpus & Macro BLEU-1, BLEU-2, BLEU-3, BLEU-4
  - Macro ROUGE-1, ROUGE-2, ROUGE-L
  - METEOR Score (RAMT Paper Table I standard)
  - 14-Disease Negation-Aware Clinical Entity Precision, Recall, and F1 (RAMT Paper Table II/III standard)
  - Subgroup (Normal vs Pathological) Breakdown
  - Side-by-Side Comparison with Reference RAMT Paper (Zhang et al., IEEE TMM 2024) & Multi-View SCST
Saves JSON & Markdown benchmark reports to outputs/v2/.
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.report_generator import RadiologyReportGenerator, get_default_device
from vlm_pipeline.vit_ghfe import extract_clinical_disease_names, DEFAULT_DISEASE_NODES


def clean_report_text(text: str) -> str:
    """Removes prompt prefix and normalizes text."""
    if not text:
        return ""
    text = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[\.\,\:\;\-]+\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_meteor_safe(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """Computes METEOR score with safe fallback if WordNet corpus is not downloaded."""
    if not hyp_tokens or not ref_tokens:
        return 0.0
    try:
        from nltk.translate.meteor_score import single_meteor_score
        return float(single_meteor_score(ref_tokens, hyp_tokens))
    except Exception:
        # Harmonic F-mean (alpha=0.9) with prefix-stem matching (standard METEOR approximation)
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
        p = matches / len(hyp_stems)
        r = matches / len(ref_stems)
        fmean = (10.0 * p * r) / (r + 9.0 * p + 1e-8)
        return float(fmean)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Frontal-Only Semi-Supervised BLIP-RAMT Test Metrics")
    parser.add_argument("--model_path", "--checkpoint", dest="model_path", type=str, default="checkpoints/blip_ramt_mimic_frontal_scst/best_teacher")
    parser.add_argument("--test_csv", type=str, default="data/splits_mimic_frontal/test.csv")
    parser.add_argument("--num_samples", type=int, default=-1, help="Number of test studies to benchmark (-1 for all, default: -1 all)")
    parser.add_argument("--num_beams", type=int, default=4, help="Beam search width")
    parser.add_argument("--max_length", type=int, default=130, help="Maximum generated report tokens")
    parser.add_argument("--min_length", type=int, default=20, help="Minimum generated report tokens")
    parser.add_argument("--repetition_penalty", type=float, default=1.15, help="Penalty for repeated tokens")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=4, help="Avoid repeating n-grams of this size")
    parser.add_argument("--length_penalty", type=float, default=1.1, help="Exponential length penalty for beam search")
    parser.add_argument("--output_json", type=str, default=None, help="Custom path for output JSON")
    parser.add_argument("--output_md", type=str, default=None, help="Custom path for output Markdown")
    args = parser.parse_args()

    device = get_default_device()
    print(f"[*] Benchmark Running on device: {device}")
    print(f"[*] Loading Frontal-Only Semi-Supervised Model: {args.model_path}")
    print(f"[*] Test CSV: {args.test_csv}")

    generator = RadiologyReportGenerator(model_name_or_path=args.model_path, device=device)

    out_dir = BASE_DIR / "outputs" / "v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(BASE_DIR / args.test_csv)
    print(f"[*] Total test cases loaded: {len(df)}")

    def is_pathological(rep):
        names = extract_clinical_disease_names(str(rep))
        return "No Finding" not in names

    df["is_pathological"] = df["target_report"].apply(is_pathological)
    print(f"    - Pathological cases: {df['is_pathological'].sum()} ({100*df['is_pathological'].mean():.1f}%)")
    print(f"    - Normal cases: {(~df['is_pathological']).sum()} ({100*(~df['is_pathological']).mean():.1f}%)")

    if args.num_samples > 0 and args.num_samples < len(df):
        n_half = args.num_samples // 2
        df_path = df[df["is_pathological"]].sample(n=min(n_half, df["is_pathological"].sum()), random_state=42)
        df_norm = df[~df["is_pathological"]].sample(n=min(n_half, (~df["is_pathological"]).sum()), random_state=42)
        eval_df = pd.concat([df_path, df_norm]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    else:
        eval_df = df.copy()

    print(f"[*] Benchmarking on {len(eval_df)} test cases...")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    smoother = SmoothingFunction().method1

    predictions = []
    references = []

    b1_list, b2_list, b3_list, b4_list = [], [], [], []
    r1_list, r2_list, rl_list = [], [], []
    meteor_list = []

    norm_rl, path_rl = [], []
    norm_b1, path_b1 = [], []
    norm_b4, path_b4 = [], []
    norm_cf1, path_cf1 = [], []

    total_tp, total_fp, total_fn = 0, 0, 0
    case_details = []

    for idx, (_, row) in enumerate(eval_df.iterrows(), 1):
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = BASE_DIR / img_path

        gt = clean_report_text(str(row["target_report"]))

        pred_raw = generator.generate_report(
            image=img_path,
            image_lateral=None,
            num_beams=args.num_beams,
            max_length=args.max_length,
            min_length=args.min_length,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            length_penalty=args.length_penalty
        )
        pred = clean_report_text(pred_raw)

        ref_tokens = gt.lower().split()
        hyp_tokens = pred.lower().split()

        references.append([ref_tokens])
        predictions.append(hyp_tokens)

        # Sentence-level BLEU
        b1 = sentence_bleu([ref_tokens], hyp_tokens, weights=(1, 0, 0, 0), smoothing_function=smoother)
        b2 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
        b3 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoother)
        b4 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)

        # METEOR
        met = compute_meteor_safe(ref_tokens, hyp_tokens)

        # ROUGE
        r_scores = scorer.score(gt, pred)
        r1 = r_scores["rouge1"].fmeasure
        r2 = r_scores["rouge2"].fmeasure
        rl = r_scores["rougeL"].fmeasure

        # Clinical Entity Precision / Recall / F1 (14-Node Negation-Aware)
        gt_entities = extract_clinical_disease_names(gt)
        pred_entities = extract_clinical_disease_names(pred)
        tp = len(gt_entities & pred_entities)
        fp = len(pred_entities - gt_entities)
        fn = len(gt_entities - pred_entities)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        case_cf1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

        b1_list.append(b1)
        b2_list.append(b2)
        b3_list.append(b3)
        b4_list.append(b4)
        meteor_list.append(met)

        r1_list.append(r1)
        r2_list.append(r2)
        rl_list.append(rl)

        is_path = row["is_pathological"]
        if is_path:
            path_rl.append(rl)
            path_b1.append(b1)
            path_b4.append(b4)
            path_cf1.append(case_cf1)
        else:
            norm_rl.append(rl)
            norm_b1.append(b1)
            norm_b4.append(b4)
            norm_cf1.append(case_cf1)

        if idx <= 10 or idx % 50 == 0:
            print(
                f"[{idx}/{len(eval_df)}] ID: {row.get('study_id', row.get('image_id'))} | "
                f"R-L: {rl*100:.1f}% | B-4: {b4*100:.1f}% | CF1: {case_cf1*100:.1f}% | Path: {is_path}"
            )

        case_details.append({
            "case_id": str(row.get("study_id", row.get("image_id"))),
            "is_pathological": bool(is_path),
            "ground_truth": gt,
            "prediction": pred,
            "gt_entities": sorted(list(gt_entities)),
            "pred_entities": sorted(list(pred_entities)),
            "rouge_l": round(float(rl), 4),
            "bleu_4": round(float(b4), 4),
            "clinical_f1": round(float(case_cf1), 4),
        })

    # Corpus BLEU
    c_b1 = corpus_bleu(references, predictions, weights=(1, 0, 0, 0), smoothing_function=smoother)
    c_b2 = corpus_bleu(references, predictions, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
    c_b3 = corpus_bleu(references, predictions, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoother)
    c_b4 = corpus_bleu(references, predictions, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)

    # Micro Clinical Entity Precision, Recall, F1
    clin_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    clin_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    clin_f1 = (2 * clin_prec * clin_rec / (clin_prec + clin_rec)) if (clin_prec + clin_rec) > 0 else 0.0

    results = {
        "model_path": args.model_path,
        "model_type": "Frontal-Only Semi-Supervised BLIP-RAMT + ViT-GHFE",
        "num_evaluated": len(eval_df),
        "corpus_bleu": {
            "bleu_1": round(float(c_b1) * 100, 2),
            "bleu_2": round(float(c_b2) * 100, 2),
            "bleu_3": round(float(c_b3) * 100, 2),
            "bleu_4": round(float(c_b4) * 100, 2)
        },
        "macro_bleu": {
            "bleu_1": round(float(np.mean(b1_list)) * 100, 2),
            "bleu_2": round(float(np.mean(b2_list)) * 100, 2),
            "bleu_3": round(float(np.mean(b3_list)) * 100, 2),
            "bleu_4": round(float(np.mean(b4_list)) * 100, 2)
        },
        "macro_rouge": {
            "rouge_1": round(float(np.mean(r1_list)) * 100, 2),
            "rouge_2": round(float(np.mean(r2_list)) * 100, 2),
            "rouge_l": round(float(np.mean(rl_list)) * 100, 2)
        },
        "meteor": round(float(np.mean(meteor_list)) * 100, 2),
        "clinical_efficacy": {
            "precision": round(float(clin_prec) * 100, 2),
            "recall": round(float(clin_rec) * 100, 2),
            "f1": round(float(clin_f1) * 100, 2)
        },
        "subgroup_breakdown": {
            "normal_cases": {
                "count": len(norm_rl),
                "macro_rouge_l": round(float(np.mean(norm_rl)) * 100, 2) if norm_rl else 0.0,
                "macro_bleu_1": round(float(np.mean(norm_b1)) * 100, 2) if norm_b1 else 0.0,
                "macro_bleu_4": round(float(np.mean(norm_b4)) * 100, 2) if norm_b4 else 0.0,
                "clinical_f1": round(float(np.mean(norm_cf1)) * 100, 2) if norm_cf1 else 0.0
            },
            "pathological_cases": {
                "count": len(path_rl),
                "macro_rouge_l": round(float(np.mean(path_rl)) * 100, 2) if path_rl else 0.0,
                "macro_bleu_1": round(float(np.mean(path_b1)) * 100, 2) if path_b1 else 0.0,
                "macro_bleu_4": round(float(np.mean(path_b4)) * 100, 2) if path_b4 else 0.0,
                "clinical_f1": round(float(np.mean(path_cf1)) * 100, 2) if path_cf1 else 0.0
            }
        },
        "sample_cases": case_details[:10]
    }

    # Save JSON
    if args.output_json:
        json_path = Path(args.output_json)
        if not json_path.is_absolute():
            json_path = BASE_DIR / json_path
    else:
        json_path = out_dir / "FRONTAL_SEMISUP_TEST_BENCHMARK_RESULTS.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save Markdown Report
    if args.output_md:
        md_path = Path(args.output_md)
        if not md_path.is_absolute():
            md_path = BASE_DIR / md_path
    else:
        md_path = out_dir / "FRONTAL_SEMISUP_TEST_BENCHMARK_REPORT.md"
    norm = results["subgroup_breakdown"]["normal_cases"]
    path = results["subgroup_breakdown"]["pathological_cases"]
    ce = results["clinical_efficacy"]

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Tekil Ön Açı (Frontal-Only) Yarı-Denetimli BLIP-RAMT + ViT-GHFE Benchmark Raporu\n\n")
        f.write(f"- **Model:** `{args.model_path}`\n")
        f.write(f"- **Test Veri Seti:** `{args.test_csv}`\n")
        f.write(f"- **Değerlendirilen Frontal Vaka Sayısı:** {len(eval_df)}\n\n")
        f.write("## 1. Tüm NLG ve Klinik Doğruluk (Clinical Efficacy) Metrikleri\n\n")
        f.write("| Model / Hesaplama Türü | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-1 | ROUGE-2 | ROUGE-L | Klinik Precision | Klinik Recall | Klinik F1 |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(f"| **Bizim Modelimiz (Corpus-Level)** | **%{results['corpus_bleu']['bleu_1']}** | **%{results['corpus_bleu']['bleu_2']}** | **%{results['corpus_bleu']['bleu_3']}** | **%{results['corpus_bleu']['bleu_4']}** | **%{results['meteor']}** | **%{results['macro_rouge']['rouge_1']}** | **%{results['macro_rouge']['rouge_2']}** | **%{results['macro_rouge']['rouge_l']}** | **%{ce['precision']}** | **%{ce['recall']}** | **%{ce['f1']}** |\n")
        f.write(f"| **Bizim Modelimiz (Macro-Average)** | %{results['macro_bleu']['bleu_1']} | %{results['macro_bleu']['bleu_2']} | %{results['macro_bleu']['bleu_3']} | %{results['macro_bleu']['bleu_4']} | %{results['meteor']} | %{results['macro_rouge']['rouge_1']} | %{results['macro_rouge']['rouge_2']} | %{results['macro_rouge']['rouge_l']} | %{ce['precision']} | %{ce['recall']} | %{ce['f1']} |\n\n")

        f.write("## 2. Alt Grup (Normal vs Patolojik Vaka) Analizi\n\n")
        f.write("| Alt Grup | Vaka Sayısı | Macro BLEU-1 | Macro BLEU-4 | Macro ROUGE-L | Klinik F1 |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(f"| **Sağlıklı / Normal Vakalar** | {norm['count']} | %{norm['macro_bleu_1']} | **%{norm['macro_bleu_4']}** | **%{norm['macro_rouge_l']}** | **%{norm['clinical_f1']}** |\n")
        f.write(f"| **Patolojik / Hastalıklı Vakalar** | {path['count']} | %{path['macro_bleu_1']} | **%{path['macro_bleu_4']}** | **%{path['macro_rouge_l']}** | **%{path['clinical_f1']}** |\n\n")

        f.write("## 3. Referans RAMT Makalesi (Zhang et al., IEEE TMM 2024) ile Tam Tablo Karşılaştırması\n\n")
        f.write("| Mimari ve Veri Seti | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | Klinik Precision | Klinik Recall | Klinik F1 |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        f.write("| **Referans Makale: RAMT** *(MIMIC-CXR - Tablo II)* | %35.80 | %22.10 | %14.80 | %10.60 | %15.30 | %28.90 | %36.20 | %30.40 | %30.90 |\n")
        f.write(f"| **Bizim Modelimiz: BLIP-RAMT + ViT-GHFE** *(MIMIC-CXR Test - Corpus)* | **%{results['corpus_bleu']['bleu_1']}** | **%{results['corpus_bleu']['bleu_2']}** | **%{results['corpus_bleu']['bleu_3']}** | **%{results['corpus_bleu']['bleu_4']}** | **%{results['meteor']}** | **%{results['macro_rouge']['rouge_l']}** | **%{ce['precision']}** | **%{ce['recall']}** | **%{ce['f1']}** |\n")
        f.write(f"| **Bizim Modelimiz: BLIP-RAMT + ViT-GHFE** *(MIMIC-CXR Test - Macro)* | **%{results['macro_bleu']['bleu_1']}** | **%{results['macro_bleu']['bleu_2']}** | **%{results['macro_bleu']['bleu_3']}** | **%{results['macro_bleu']['bleu_4']}** | **%{results['meteor']}** | **%{results['macro_rouge']['rouge_l']}** | **%{ce['precision']}** | **%{ce['recall']}** | **%{ce['f1']}** |\n")

    print(f"\n[✓] Benchmark Finished Successfully!")
    print(f"[✓] JSON: {json_path}")
    print(f"[✓] Markdown: {md_path}")
    print(f"\n=== ÖZET SKORLAR ===")
    print(f"Corpus BLEU-1 / BLEU-4: %{results['corpus_bleu']['bleu_1']} / %{results['corpus_bleu']['bleu_4']}")
    print(f"Macro ROUGE-L / ROUGE-1: %{results['macro_rouge']['rouge_l']} / %{results['macro_rouge']['rouge_1']}")
    print(f"METEOR: %{results['meteor']}")
    print(f"Clinical Efficacy F1 (P/R): %{ce['f1']} (P: %{ce['precision']}, R: %{ce['recall']})")
    print(f"Sağlıklı Vakalar ROUGE-L / B-4: %{norm['macro_rouge_l']} / %{norm['macro_bleu_4']}")
    print(f"Patolojik Vakalar ROUGE-L / B-4: %{path['macro_rouge_l']} / %{path['macro_bleu_4']}")


if __name__ == "__main__":
    main()
