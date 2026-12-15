#!/usr/bin/env python3
"""
Portable Study-Grouped SCI Split Builder for IU X-Ray (100% Offline once downloaded).
Builds `data/splits_iu_sci/{train,val,test}.csv`, `empirical_disease_graph.pt`,
and `split_summary.json` matching the exact schema expected by:
  - `vlm_pipeline/train_blip_ramt.py`
  - `scripts/evaluate_experiment_suite.py`
  - `scripts/aggregate_sci_results.py`
  - `scripts/generate_all_sci_plots.py`

Key features:
  1. Auto-detects `data/kaggle_iu_xray` or `data/iu_xray` (Open-i download).
  2. Stores RELATIVE POSIX `image_path`, ensuring portability across Windows/Linux/macOS.
  3. Study-level stratified grouping (zero study leakage across train/val/test).
  4. Normalizes `frontal_clean_report` & builds clean negation-aware `empirical_disease_graph.pt`
     strictly from `train.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from scripts.prepare_sci_splits import clean_frontal_report  # noqa: E402
from vlm_pipeline.vit_ghfe import (  # noqa: E402
    DEFAULT_DISEASE_NODES,
    build_empirical_cooccurrence_adjacency,
    extract_clinical_disease_vector,
)


def split_findings_impression(text: str) -> tuple[str, str]:
    sentences = [s.strip() for s in str(text).split(".") if s.strip()]
    if len(sentences) > 1:
        return ". ".join(sentences[:-1]) + ".", sentences[-1] + "."
    return str(text).strip(), str(text).strip()


def resolve_iu_source(source: str, resolution: str) -> tuple[Path, Path, str]:
    candidates = []
    if source in ("auto", "kaggle"):
        candidates.append((BASE_DIR / "data" / "kaggle_iu_xray", "kaggle"))
    if source in ("auto", "openi"):
        candidates.append((BASE_DIR / "data" / "iu_xray", "openi"))

    for root, name in candidates:
        csv_p = root / "cleaned_dataset.csv"
        res_dir = root / "resized_images" / str(resolution)
        if not res_dir.exists() and (root / "resized_images").exists():
            # Fallback to any available resolution folder
            subdirs = sorted([d for d in (root / "resized_images").iterdir() if d.is_dir()])
            if subdirs:
                res_dir = subdirs[0]
        if csv_p.exists() and res_dir.exists():
            return csv_p, res_dir, name

    raise FileNotFoundError(
        "IU X-Ray verisi bulunamadı (data/kaggle_iu_xray veya data/iu_xray). "
        "Önce 'python scripts/download_iu_xray.py --source openi' çalıştırın veya Veri İndirme sekmesinden indirin."
    )


def assign_study_grouped_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    study_stats = df.groupby("study_id")["is_pathological"].max().reset_index()

    path_st = np.array(study_stats[study_stats["is_pathological"]]["study_id"].tolist(), dtype=object)
    norm_st = np.array(study_stats[~study_stats["is_pathological"]]["study_id"].tolist(), dtype=object)
    rng.shuffle(path_st)
    rng.shuffle(norm_st)

    def _slice(arr: np.ndarray):
        n = len(arr)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        return set(arr[:n_tr]), set(arr[n_tr:n_tr + n_va]), set(arr[n_tr + n_va:])

    p_tr, p_va, p_te = _slice(path_st)
    n_tr, n_va, n_te = _slice(norm_st)

    tr_set = p_tr | n_tr
    va_set = p_va | n_va

    def _map_sp(sid: str) -> str:
        if sid in tr_set:
            return "train"
        if sid in va_set:
            return "val"
        return "test"

    out = df.copy()
    out["split"] = out["study_id"].map(_map_sp)
    return out


def main():
    parser = argparse.ArgumentParser(description="Portable Study-Grouped SCI Split Builder for IU X-Ray")
    parser.add_argument("--source", choices=["auto", "kaggle", "openi"], default="auto")
    parser.add_argument("--resolution", type=str, default="256", choices=["256", "299", "320", "512"])
    parser.add_argument("--view_mode", choices=["frontal", "all"], default="frontal")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="data/splits_iu_sci")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path, images_dir, resolved_src = resolve_iu_source(args.source, args.resolution)
    print(f"[*] Kaynak: {resolved_src} | CSV: {csv_path} | Görseller: {images_dir}", flush=True)

    df = pd.read_csv(csv_path)
    if args.view_mode == "frontal" and "projection" in df.columns:
        df = df[df["projection"].astype(str).str.lower() == "frontal"].copy()
    print(f"[*] Görünüm modu='{args.view_mode}' sonrası kayıt sayısı: {len(df)}", flush=True)

    if "study_id" not in df.columns:
        df["study_id"] = df["image_id"].apply(lambda x: str(x).split("_")[0])

    df["image_path"] = df["image_id"].apply(
        lambda img_name: (images_dir / str(img_name)).relative_to(BASE_DIR).as_posix()
    )
    df = df[df["image_path"].apply(lambda rel: (BASE_DIR / rel).exists())].copy()
    print(f"[✓] Disk üzerinde doğrulanan görsel sayısı: {len(df)}", flush=True)
    if df.empty:
        raise RuntimeError(f"{images_dir} içinde CSV ile eşleşen görsel bulunamadı.")

    df["target_report"] = df["org_caption"].astype(str).str.strip()
    df = df[df["target_report"].str.split().str.len() >= 3].copy()
    df["frontal_clean_report"] = df["target_report"].apply(clean_frontal_report)
    df["processed_target_report"] = df["target_report"]

    if "findings" not in df.columns or "impression" not in df.columns:
        fi = df["target_report"].apply(split_findings_impression)
        df["findings"] = [t[0] for t in fi]
        df["impression"] = [t[1] for t in fi]

    df["subject_id"] = df["study_id"].astype(str)
    df["is_pathological"] = df["target_report"].apply(
        lambda r: any(v > 0.5 for v in extract_clinical_disease_vector(r)[1:])
    )

    df = assign_study_grouped_splits(df, args.train_ratio, args.val_ratio, args.seed)

    tr_s = set(df[df["split"] == "train"]["study_id"].unique())
    va_s = set(df[df["split"] == "val"]["study_id"].unique())
    te_s = set(df[df["split"] == "test"]["study_id"].unique())
    overlap = len(tr_s & va_s) + len(tr_s & te_s) + len(va_s & te_s)
    print(f"[*] Benzersiz vaka (study) — Train: {len(tr_s)}, Val: {len(va_s)}, Test: {len(te_s)} | Çakışma: {overlap}", flush=True)

    summary = {
        "dataset": "iu_xray",
        "source": resolved_src,
        "view_mode": args.view_mode,
        "resolution": images_dir.name,
        "seed": args.seed,
        "study_overlap": overlap,
        "splits": {},
    }

    train_reports: list[str] = []
    for sp_name, fname in [("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        part = df[df["split"] == sp_name].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        out_csv = out_dir / fname
        cols_keep = [
            "image_id", "study_id", "subject_id", "projection", "image_path",
            "target_report", "frontal_clean_report", "processed_target_report",
            "findings", "impression",
        ]
        part_out = part[[c for c in cols_keep if c in part.columns]].copy()
        part_out.to_csv(out_csv, index=False)

        if sp_name == "train":
            train_reports = part_out["target_report"].tolist()

        n_path = int(part["is_pathological"].sum())
        summary["splits"][sp_name] = {
            "studies": len(part_out),
            "unique_patients": int(part_out["study_id"].nunique()) if len(part_out) else 0,
            "pathological": n_path,
            "normal": int(len(part_out) - n_path),
            "pathological_pct": round(100.0 * n_path / max(1, len(part_out)), 2),
        }
        print(f"[✓] Kaydedildi {out_csv}: {len(part_out)} kayıt ({n_path} patolojik)", flush=True)

    emp_adj = build_empirical_cooccurrence_adjacency(train_reports)
    emp_path = out_dir / "empirical_disease_graph.pt"
    torch.save({
        "node_names": DEFAULT_DISEASE_NODES,
        "adjacency": emp_adj,
        "num_train_reports": len(train_reports),
        "note": "Clean negation-aware Ochiai empirical co-occurrence graph built strictly from IU X-Ray train.csv",
    }, emp_path)
    print(f"[✓] Temiz empirik bilgi grafı kaydedildi: {emp_path} (No Finding off-diag={float(emp_adj[0, 1:].sum()):.4f})", flush=True)

    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[✓] Kaydedildi {summary_path}", flush=True)
    print("[PROGRESS] 100/100 (100.0%)", flush=True)


if __name__ == "__main__":
    main()
