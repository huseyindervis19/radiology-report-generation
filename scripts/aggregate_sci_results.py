#!/usr/bin/env python3
"""
Aggregates *_eval.json files from outputs/sci_experiments/ into publication-ready
Markdown tables (SCI_ALL_TABLES.md), CSVs, and LaTeX tables (.tex).

Implements strict Advisor Item 10 formatting:
  - Bold (**x** in Markdown / \\textbf{x} in LaTeX) ONLY on the best value per column.
  - Underline (<u>x</u> in Markdown / \\underline{x} in LaTeX) on the second-best value.
  - Correctly handles both "higher is better" metrics and "lower is better" error rates.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent


def _extract_row_metrics(ev: dict[str, Any], mode: str) -> Optional[dict[str, float]]:
    if not ev or mode not in ev.get("modes", {}):
        return None
    m = ev["modes"][mode]
    sub = m["subgroup_breakdown"]
    err = m["error_analysis"]
    mlc = (ev.get("multilabel_classification") or {}).get("summary") or {}
    return {
        "b1": m["corpus_bleu"]["bleu_1"],
        "b4": m["corpus_bleu"]["bleu_4"],
        "met": m["meteor"],
        "rl": m["macro_rouge"]["rouge_l"],
        "cp": m["clinical_efficacy"]["micro_precision"],
        "cr": m["clinical_efficacy"]["micro_recall"],
        "cf1": m["clinical_efficacy"]["micro_f1"],
        "pf1": sub["pathological"]["clinical_f1"],
        "nf1": sub["normal"]["clinical_f1"],
        "lat_err": err["laterality_mismatch_pct"],
        "lobe_err": err["lobe_mismatch_pct"],
        "rem_dev_fp": err["removed_device_fp_pct"],
        "lat_view_h": err["lateral_view_hallucination_pct"],
        "prior_h": err["prior_comparison_hallucination_pct"],
        "mlc_micro_auc": round(100.0 * mlc["micro_auroc"], 2) if mlc.get("micro_auroc") is not None else float("nan"),
        "mlc_macro_auc": round(100.0 * mlc["macro_auroc"], 2) if mlc.get("macro_auroc") is not None else float("nan"),
        "mlc_micro_f1": round(100.0 * mlc["micro_f1"], 2) if mlc.get("micro_f1") is not None else float("nan"),
    }


def _rank_column(vals: list[Optional[float]], higher_better: bool = True) -> tuple[Optional[float], Optional[float]]:
    clean = sorted({v for v in vals if v is not None and v == v}, reverse=higher_better)
    best = clean[0] if len(clean) >= 1 else None
    second = clean[1] if len(clean) >= 2 else None
    return best, second


def _fmt_md(val: Optional[float], best: Optional[float], second: Optional[float], suffix: str = "") -> str:
    if val is None or val != val:
        return "—"
    txt = f"{val:.2f}{suffix}"
    if best is not None and abs(val - best) < 1e-9:
        return f"**{txt}**"
    if second is not None and abs(val - second) < 1e-9:
        return f"<u>{txt}</u>"
    return txt


def _fmt_tex(val: Optional[float], best: Optional[float], second: Optional[float]) -> str:
    if val is None or val != val:
        return "--"
    txt = f"{val:.2f}"
    if best is not None and abs(val - best) < 1e-9:
        return f"\\textbf{{{txt}}}"
    if second is not None and abs(val - second) < 1e-9:
        return f"\\underline{{{txt}}}"
    return txt


def build_table_md_and_tex(
    title: str,
    rows: list[tuple[str, dict[str, float]]],
    columns: list[tuple[str, str, bool]],  # (key, header, higher_is_better)
    out_dir: Path,
    slug: str,
) -> str:
    if not rows:
        return f"### {title}\n\n*(Henüz tamamlanmış deney bulunamadı.)*\n\n"

    ranks = {}
    for key, _, hib in columns:
        ranks[key] = _rank_column([r[1].get(key) for r in rows], higher_better=hib)

    md = [f"### {title}", ""]
    headers = ["Model / Yapılandırma"] + [h for _, h, _ in columns]
    md.append("| " + " | ".join(headers) + " |")
    md.append("| :--- | " + " | ".join([":---:" for _ in columns]) + " |")
    for label, d in rows:
        cells = [_fmt_md(d.get(k), *ranks[k]) for k, _, _ in columns]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("*(Not: Her sütunda en iyi değer **kalın**, ikinci en iyi değer <u>altı çizili</u> gösterilmiştir.)*")
    md.append("")

    # Save CSV
    csv_path = out_dir / f"{slug}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(headers)
        for label, d in rows:
            w.writerow([label] + [d.get(k) for k, _, _ in columns])

    # Save LaTeX tabular
    tex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{title}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "c" * len(columns) + "}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for label, d in rows:
        cells = [_fmt_tex(d.get(k), *ranks[k]) for k, _, _ in columns]
        tex_lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    tex_lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (out_dir / f"{slug}.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description="Aggregate SCI Experiment Results into Tables")
    ap.add_argument("--input_dir", type=str, default="outputs/sci_experiments")
    ap.add_argument("--output_md", type=str, default="")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    if not in_dir.is_absolute():
        in_dir = BASE_DIR / in_dir
    in_dir.mkdir(parents=True, exist_ok=True)
    out_md = Path(args.output_md) if args.output_md else (in_dir / "SCI_ALL_TABLES.md")

    evals: dict[str, dict[str, Any]] = {}
    for p in sorted(in_dir.glob("*_eval.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        evals[data["exp_name"]] = data

    def _get(exp: str, mode: str = "neural") -> Optional[dict[str, float]]:
        return _extract_row_metrics(evals.get(exp), mode)

    cols_std = [
        ("b1", "BLEU-1", True), ("b4", "BLEU-4", True), ("met", "METEOR", True), ("rl", "ROUGE-L", True),
        ("cp", "CE P", True), ("cr", "CE R", True), ("cf1", "CE F1", True), ("pf1", "Patolojik F1", True),
    ]

    sections = ["# SCI/SCIE Deney Sonuçları Özet Tabloları (Otomatik Derleme)", ""]

    # Table A (Item 2): 6-row ablation
    abl_specs = [
        ("1. BLIP Temel Model", "abl1_blip_base", "neural"),
        ("2. BLIP + RAMT", "abl2_blip_ramt", "neural"),
        ("3. BLIP + ViT-GHFE", "abl3_blip_ghfe", "neural"),
        ("4. BLIP + RAMT + ViT-GHFE", "abl4_blip_ramt_ghfe", "neural"),
        ("5. + Patoloji Ağırlıklı Kayıp", "abl5_full_pathloss", "neural"),
        ("6. + Anatomik Düzenleme (Nihai)", "abl5_full_pathloss", "neural_postproc"),
    ]
    abl_rows = [(lbl, m) for lbl, exp, mode in abl_specs if (m := _get(exp, mode)) is not None]
    sections.append(build_table_md_and_tex("Tablo A (Madde 2): Genişletilmiş 6'lı Bileşen Ablasyon Analizi (%25 Etiketli — RAMT Protokolü)", abl_rows, cols_std, in_dir, "table_a_ablation"))

    # Table B (Item 3): Label fraction sweep (10%, 25%, 50%, 100%)
    frac25_semi_metrics = _get("abl5_full_pathloss", "neural") or _get("frac25_semi", "neural")
    frac_specs = [
        ("%10 Etiketli — Yalnızca Denetimli", _get("frac10_sup", "neural")),
        ("%10 Etiketli — Yarı-Denetimli (Önerilen)", _get("frac10_semi", "neural")),
        ("%25 Etiketli (RAMT Protokolü) — Yalnızca Denetimli", _get("frac25_sup", "neural")),
        ("%25 Etiketli (RAMT Protokolü) — Yarı-Denetimli (Önerilen)", frac25_semi_metrics),
        ("%50 Etiketli — Yalnızca Denetimli", _get("frac50_sup", "neural")),
        ("%50 Etiketli — Yarı-Denetimli (Önerilen)", _get("frac50_semi", "neural")),
        ("%100 Etiketli — Tam Denetimli BLIP (Grafsız)", _get("full100_blip_base", "neural")),
        ("%100 Etiketli — Tam Denetimli (BLIP + ViT-GHFE)", _get("frac100_sup", "neural")),
        ("%100 Etiketli — Mean-Teacher Tutarlılıklı", _get("frac100_semi", "neural")),
    ]
    frac_rows = [(lbl, m) for lbl, m in frac_specs if m is not None]
    sections.append(build_table_md_and_tex("Tablo B (Madde 3): Farklı Etiketli Veri Oranlarında Denetimli vs. Yarı-Denetimli Başarım (Nöral Çıktı)", frac_rows, cols_std, in_dir, "table_b_label_fractions"))

    # Table C (Item 8): 4-row Knowledge Graph ablation
    kg_specs = [
        ("1. Bilgi Grafı Olmadan (graph_mode=none)", "kg_none"),
        ("2. Yalnızca Klinik Öncül Grafı (prior)", "kg_prior"),
        ("3. Yalnızca Veri Temelli Eş-Oluşum Grafı (empirical)", "kg_empirical"),
        ("4. Önerilen Hibrit Bilgi Grafı (hybrid 0.6/0.4)", "abl5_full_pathloss"),
    ]
    cols_kg = cols_std + [("mlc_micro_auc", "MLC Micro AUROC", True), ("mlc_macro_auc", "MLC Macro AUROC", True)]
    kg_rows = [(lbl, m) for lbl, exp in kg_specs if (m := _get(exp, "neural")) is not None]
    sections.append(build_table_md_and_tex("Tablo C (Madde 8): Bilgi Grafı Yapılarının Karşılaştırmalı Analizi (%25 Etiketli — RAMT Protokolü)", kg_rows, cols_kg, in_dir, "table_c_knowledge_graph"))

    # Table D (Items 5 & 7): Direct BLIP vs Postproc vs Classifier+Template + Clinical Errors
    mode_specs = [
        ("Sınıflandırma + Şablon Baseline", "abl5_full_pathloss", "template_only"),
        ("Doğrudan Nöral BLIP (BLIP-RAMT + ViT-GHFE)", "abl5_full_pathloss", "neural"),
        ("Nihai Model (Nöral + Anatomik Düzenleme)", "abl5_full_pathloss", "neural_postproc"),
    ]
    cols_err = [
        ("b4", "BLEU-4", True), ("rl", "ROUGE-L", True), ("cf1", "CE F1", True),
        ("lat_err", "Yön Hata % (↓)", False), ("lobe_err", "Lob Hata % (↓)", False),
        ("rem_dev_fp", "Çıkarılmış Tüp FP % (↓)", False),
        ("lat_view_h", "Lateral Halüs. % (↓)", False), ("prior_h", "Önceki Film Halüs. % (↓)", False),
    ]
    mode_rows = [(lbl, m) for lbl, exp, mode in mode_specs if (m := _get(exp, mode)) is not None]
    sections.append(build_table_md_and_tex("Tablo D (Madde 5 & 7): Doğrudan BLIP vs. Anatomik Düzenleme vs. Şablon Baseline ve Klinik Hata Oranları", mode_rows, cols_err, in_dir, "table_d_modes_and_errors"))

    # Table E: 14-class Multi-Label Classification breakdown (prefer full model, else any available)
    mlc_source = None
    for cand in ["abl5_full_pathloss", "abl4_blip_ramt_ghfe", "frac25_semi"]:
        if cand in evals and evals[cand].get("multilabel_classification"):
            mlc_source = evals[cand]
            break
    if mlc_source is None:
        for ev in evals.values():
            if ev.get("multilabel_classification"):
                mlc_source = ev
                break
    if mlc_source is not None:
        mlc = mlc_source["multilabel_classification"]
        sections.append(f"### Tablo E: 14-Sınıf Çok-Etiketli Hastalık Sınıflandırması ({mlc_source['exp_name']})\n")
        sections.append("| Hastalık Etiketi | Test Destek | Val Eşiği | AUROC | AUPRC | Precision | Recall | F1 (Val) | F1 (0.5) |")
        sections.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for c in mlc["per_class"]:
            auc_s = f"{c['auroc']:.4f}" if c["auroc"] is not None else "—"
            ap_s = f"{c['auprc']:.4f}" if c["auprc"] is not None else "—"
            sections.append(
                f"| {c['class']} | {c['support_test']} | {c['threshold_val']:.2f} | {auc_s} | {ap_s} | "
                f"{c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['f1_at_0.5']:.4f} |"
            )
        s = mlc["summary"]
        sections.append(
            f"\n**Özet:** Micro AUROC={s['micro_auroc']} · Macro AUROC={s['macro_auroc']} · "
            f"Macro AUPRC={s['macro_auprc']} · Micro F1(val)={s['micro_f1']} · Macro F1(val)={s['macro_f1']} · "
            f"Weighted F1={s['weighted_f1']} · Micro F1(@0.5)={s['micro_f1_at_0.5']}\n"
        )

    out_md.write_text("\n".join(sections), encoding="utf-8")
    print(f"[✓] Aggregated SCI tables written to {out_md}")


if __name__ == "__main__":
    main()
