#!/usr/bin/env python3
"""
Benchmark Overall Test Metrics on Multi-View BLIP-RAMT + GHFE (Pathology-Focused).
Computes BLEU-1, BLEU-2, BLEU-3, BLEU-4, and ROUGE-L across the test dataset.
Provides macro breakdown for Normal vs Pathological studies.
Saves results to outputs/multiview_evaluation/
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

def clean_report_text(text: str) -> str:
    """Removes prompt prefix and normalizes text."""
    if not text:
        return ""
    text = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[\.\,\:\;\-]+\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    parser = argparse.ArgumentParser(description="Benchmark Overall Multi-View Test Metrics")
    parser.add_argument("--model_path", type=str, default="checkpoints/blip_multiview_pathology_focused/best_teacher")
    parser.add_argument("--test_csv", type=str, default="data/splits_multiview/test.csv")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of test studies to benchmark (or -1 for all)")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_beams", type=int, default=4, help="Beam search width")
    parser.add_argument("--max_length", type=int, default=130, help="Maximum generated report tokens")
    parser.add_argument("--min_length", type=int, default=20, help="Minimum generated report tokens")
    parser.add_argument("--repetition_penalty", type=float, default=1.2, help="Penalty for repeated tokens")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3, help="Avoid repeating n-grams of this size")
    parser.add_argument("--length_penalty", type=float, default=1.1, help="Exponential length penalty for beam search")
    parser.add_argument("--output_prefix", type=str, default=None, help="Prefix for output report files (e.g. FULL_TEST or VAL)")
    args = parser.parse_args()

    device = get_default_device()
    print(f"[*] Running Benchmark on device: {device}")
    print(f"[*] Loading model from: {args.model_path}")
    print(f"[*] Decoding Configuration:")
    print(f"    - num_beams: {args.num_beams}")
    print(f"    - max_length: {args.max_length} | min_length: {args.min_length}")
    print(f"    - no_repeat_ngram_size: {args.no_repeat_ngram_size}")
    print(f"    - repetition_penalty: {args.repetition_penalty}")
    print(f"    - length_penalty: {args.length_penalty}")

    generator = RadiologyReportGenerator(model_name_or_path=args.model_path, device=device)

    out_dir = BASE_DIR / "outputs" / "multiview_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(BASE_DIR / args.test_csv)
    print(f"[*] Total test studies available: {len(df)}")

    # Stratified selection if num_samples > 0
    pathology_terms = [
        'cardiomegaly', 'opacity', 'opacities', 'atelectasis', 'effusion',
        'edema', 'consolidation', 'pneumonia', 'infiltrate', 'scoliosis',
        'fracture', 'hernia', 'granuloma', 'mass', 'nodule', 'scarring',
        'enlarged heart', 'blunting', 'hyperinflation', 'tortuous aorta'
    ]

    def is_pathological(rep):
        rep = str(rep).lower()
        has_finding = False
        for p in pathology_terms:
            if p in rep:
                pattern = rf"(no|without|negative\s+for|free\s+of|normal)\s+[^.]*?\b{p}\b"
                if not re.search(pattern, rep):
                    has_finding = True
                    break
        return has_finding

    df['is_pathological'] = df['target_report'].apply(is_pathological)
    print(f"    - Pathological in test: {df['is_pathological'].sum()} ({100*df['is_pathological'].mean():.1f}%)")
    print(f"    - Normal in test: {(~df['is_pathological']).sum()} ({100*(~df['is_pathological']).mean():.1f}%)")

    if args.num_samples > 0 and args.num_samples < len(df):
        # Balanced sample: half path, half norm
        n_half = args.num_samples // 2
        df_path = df[df['is_pathological']].sample(n=min(n_half, df['is_pathological'].sum()), random_state=42)
        df_norm = df[~df['is_pathological']].sample(n=min(n_half, (~df['is_pathological']).sum()), random_state=42)
        eval_df = pd.concat([df_path, df_norm]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    else:
        eval_df = df.copy()

    print(f"[*] Benchmarking on {len(eval_df)} selected studies...")

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    smoother = SmoothingFunction().method1

    predictions = []
    references = []

    b1_list, b2_list, b3_list, b4_list = [], [], [], []
    r1_list, r2_list, rl_list = [], [], []

    norm_rl, path_rl = [], []
    norm_b1, path_b1 = [], []
    norm_b4, path_b4 = [], []

    print("\n" + "="*80)
    print("STARTING TEST EVALUATION LOOP (OPTIMIZED DECODING)")
    print("="*80)

    for i, (_, row) in enumerate(eval_df.iterrows(), 1):
        f_p = row['frontal_image_path']
        l_p = row['lateral_image_path'] if row['has_dual_view'] else None
        gt = clean_report_text(str(row['target_report']))

        pred_raw = generator.generate_report(
            image=f_p,
            image_lateral=l_p,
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

        if not hyp_tokens:
            hyp_tokens = ["no", "findings"]

        # Sentence BLEU
        b1 = sentence_bleu([ref_tokens], hyp_tokens, weights=(1.0, 0, 0, 0), smoothing_function=smoother) * 100
        b2 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother) * 100
        b3 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.333, 0.333, 0.333, 0), smoothing_function=smoother) * 100
        b4 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother) * 100

        # ROUGE
        r_scores = scorer.score(gt.lower(), pred.lower())
        r1 = r_scores['rouge1'].fmeasure * 100
        r2 = r_scores['rouge2'].fmeasure * 100
        rl = r_scores['rougeL'].fmeasure * 100

        b1_list.append(b1)
        b2_list.append(b2)
        b3_list.append(b3)
        b4_list.append(b4)
        r1_list.append(r1)
        r2_list.append(r2)
        rl_list.append(rl)

        is_path = row['is_pathological']
        if is_path:
            path_rl.append(rl)
            path_b1.append(b1)
            path_b4.append(b4)
        else:
            norm_rl.append(rl)
            norm_b1.append(b1)
            norm_b4.append(b4)

        predictions.append({
            "study_id": row["study_id"],
            "has_dual_view": bool(row["has_dual_view"]),
            "is_pathological": bool(is_path),
            "ground_truth": gt,
            "prediction": pred,
            "bleu1": round(b1, 2),
            "bleu2": round(b2, 2),
            "bleu3": round(b3, 2),
            "bleu4": round(b4, 2),
            "rougeL": round(rl, 2),
        })

        references.append([ref_tokens])

        if i % 10 == 0 or i == len(eval_df):
            print(f"[{i:3d}/{len(eval_df)}] Current Macro BLEU-1: {np.mean(b1_list):.2f}% | BLEU-4: {np.mean(b4_list):.2f}% | ROUGE-L: {np.mean(rl_list):.2f}%", flush=True)

    # Corpus BLEU
    hypotheses_tokens = [p["prediction"].lower().split() for p in predictions]
    corp_b1 = corpus_bleu(references, hypotheses_tokens, weights=(1.0, 0, 0, 0), smoothing_function=smoother) * 100
    corp_b2 = corpus_bleu(references, hypotheses_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother) * 100
    corp_b3 = corpus_bleu(references, hypotheses_tokens, weights=(0.333, 0.333, 0.333, 0), smoothing_function=smoother) * 100
    corp_b4 = corpus_bleu(references, hypotheses_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother) * 100

    results_summary = {
        "num_evaluated_studies": len(eval_df),
        "corpus_metrics": {
            "BLEU-1": round(corp_b1, 2),
            "BLEU-2": round(corp_b2, 2),
            "BLEU-3": round(corp_b3, 2),
            "BLEU-4": round(corp_b4, 2),
        },
        "macro_metrics": {
            "BLEU-1": round(np.mean(b1_list), 2),
            "BLEU-2": round(np.mean(b2_list), 2),
            "BLEU-3": round(np.mean(b3_list), 2),
            "BLEU-4": round(np.mean(b4_list), 2),
            "ROUGE-1": round(np.mean(r1_list), 2),
            "ROUGE-2": round(np.mean(r2_list), 2),
            "ROUGE-L": round(np.mean(rl_list), 2),
        },
        "subgroup_metrics": {
            "pathological_studies": {
                "count": len(path_rl),
                "ROUGE-L": round(np.mean(path_rl), 2) if path_rl else 0.0,
                "BLEU-1": round(np.mean(path_b1), 2) if path_b1 else 0.0,
                "BLEU-4": round(np.mean(path_b4), 2) if path_b4 else 0.0,
            },
            "normal_studies": {
                "count": len(norm_rl),
                "ROUGE-L": round(np.mean(norm_rl), 2) if norm_rl else 0.0,
                "BLEU-1": round(np.mean(norm_b1), 2) if norm_b1 else 0.0,
                "BLEU-4": round(np.mean(norm_b4), 2) if norm_b4 else 0.0,
            }
        }
    }

    prefix = args.output_prefix or ("VAL" if "val" in str(args.test_csv).lower() else "FULL_TEST")

    # Save JSON
    json_path = out_dir / f"{prefix}_BENCHMARK_RESULTS.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] Saved benchmark summary to {json_path}")

    # Save CSV
    pred_df = pd.DataFrame(predictions)
    csv_path = out_dir / f"{prefix.lower()}_benchmark_predictions.csv"
    pred_df.to_csv(csv_path, index=False)
    print(f"[✓] Saved predictions CSV to {csv_path}")

    # Markdown Report
    path_ratio = 100 * len(path_rl) / len(eval_df) if eval_df is not None and len(eval_df) > 0 else 0
    norm_ratio = 100 * len(norm_rl) / len(eval_df) if eval_df is not None and len(eval_df) > 0 else 0
    md = []
    md.append(f"# Multi-View BLIP-RAMT + GHFE {prefix} Benchmark Raporu")
    md.append(f"### Model: `{args.model_path}`")
    md.append(f"**Değerlendirilen Hasta Sayısı:** {len(eval_df)} Çalışma (%{path_ratio:.1f} Patolojik [{len(path_rl)}] / %{norm_ratio:.1f} Normal [{len(norm_rl)}])\n")
    md.append("## 1. Genel BLEU ve ROUGE Skorları Tablosu\n")
    md.append("| Metrik Türü | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |")
    md.append("|---|:---:|:---:|:---:|:---:|:---:|")
    md.append(f"| **Corpus Düzeyi (Akademik Standart)** | **%{corp_b1:.2f}** | **%{corp_b2:.2f}** | **%{corp_b3:.2f}** | **%{corp_b4:.2f}** | - |")
    md.append(f"| **Macro Ortalama (Cümle Düzeyi)** | %{np.mean(b1_list):.2f} | %{np.mean(b2_list):.2f} | %{np.mean(b3_list):.2f} | %{np.mean(b4_list):.2f} | **%{np.mean(rl_list):.2f}** |\n")

    md.append("## 2. Alt Grup Karşılaştırması (Patolojik vs Normal Vakalar)\n")
    md.append("| Alt Grup | Örnek Sayısı | ROUGE-L | BLEU-1 | BLEU-4 |")
    md.append("|---|:---:|:---:|:---:|:---:|")
    md.append(f"| **Patolojik Vakalar (Hastalık İçeren)** | {len(path_rl)} | %{np.mean(path_rl):.2f} | %{np.mean(path_b1):.2f} | %{np.mean(path_b4):.2f} |")
    md.append(f"| **Normal Vakalar (Temiz/Sağlıklı)** | {len(norm_rl)} | %{np.mean(norm_rl):.2f} | %{np.mean(norm_b1):.2f} | %{np.mean(norm_b4):.2f} |\n")

    md.append("## 3. Literatür Benchmark Kıyaslaması\n")
    md.append("| Model / Mimari | BLEU-1 | BLEU-4 | ROUGE-L |")
    md.append("|---|:---:|:---:|:---:|")
    md.append(f"| **Bizim Modelimiz (Multi-View + GHFE + Patoloji Ceza)** | **%{corp_b1:.2f}** | **%{corp_b4:.2f}** | **%{np.mean(rl_list):.2f}** |")
    md.append("| R2Gen (Chen et al., ACL 2020) | %47.0 | %16.5 | %37.1 |")
    md.append("| PPKED (Liu et al., CVPR 2021) | %48.3 | %16.8 | %37.6 |")
    md.append("| DGR (Zhao et al., ACM MM 2022) | %50.8 | %18.6 | %38.9 |")
    md.append("| Kaggle Tekil Görüntü (Önceki Modelimiz) | %27.9 | %8.4 | %31.0 |\n")

    md_path = out_dir / f"{prefix}_BENCHMARK_REPORT.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[✓] Saved markdown report to {md_path}")
    print("\n" + "="*80)
    print("BENCHMARK FINISHED SUCCESSFULLY!")
    print("="*80)

if __name__ == "__main__":
    main()
