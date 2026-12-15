#!/usr/bin/env python3
"""
Step 1 (Portable & Patient-Grouped Split Builder — 100% Offline):
Builds `data/splits_mimic_sci/{train,val,test}.csv` + `empirical_disease_graph.pt`
from local images in `data/mimic/resized_images/256/` and MIMIC-CXR metadata/reports.

Key improvements for SCI/SCIE rigor & cross-machine portability:
  1. Stores RELATIVE `image_path` (`data/mimic/resized_images/256/<dicom_id>.jpg`),
     so splits run unmodified on Windows / Linux CUDA servers / macOS.
  2. Default `--split_mode patient`: groups strictly by `subject_id` (zero patient
     leakage across train/val/test) with pathology stratification (70/20/10).
  3. Optional `--split_mode official`: uses PhysioNet's `mimic-cxr-2.0.0-split.csv.gz`
     split assignments for all locally present frontal images.
  4. Attaches official 14 CheXpert columns (`chexpert_<Label>`) when available.
  5. Creates `frontal_clean_report` stripping lateral/prior comparison artifacts for
     single-view consistency while keeping every clinical finding, side, lobe, and negation.
  6. Builds a clean negation-aware `empirical_disease_graph.pt` ONLY from `train.csv`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.vit_ghfe import (  # noqa: E402
    DEFAULT_DISEASE_NODES,
    build_empirical_cooccurrence_adjacency,
    extract_clinical_disease_vector,
)

MIMIC_DIR = BASE_DIR / "data" / "mimic"
RESIZED_DIR = MIMIC_DIR / "resized_images" / "256"


def extract_findings_and_impression(raw_text: str) -> tuple[str, str, str]:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    findings_match = re.search(
        r"(?:FINDINGS|CHEST|PORTABLE\s+CHEST|PA\s+AND\s+LATERAL)\s*:\s*(.*?)(?=\n\s*[A-Z][A-Z0-9\s/&-]{2,25}:|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    impression_match = re.search(
        r"(?:IMPRESSION|CONCLUSION|SUMMARY|INTERPRETATION)\s*:\s*(.*?)(?=\n\s*[A-Z][A-Z0-9\s/&-]{2,25}:|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    findings = findings_match.group(1).strip() if findings_match else ""
    impression = impression_match.group(1).strip() if impression_match else ""

    def _clean(s: str) -> str:
        s = re.sub(r"_{2,}", "", s)
        s = re.sub(r"\s+", " ", s).strip().lower()
        return s

    findings_c = _clean(findings)
    impression_c = _clean(impression)
    combined = f"{findings_c} {impression_c}".strip()

    if len(combined.split()) < 5:
        body = re.sub(r"^\s*FINAL\s+REPORT\s*", "", text, flags=re.IGNORECASE)
        body = re.sub(
            r"^\s*(?:EXAMINATION|INDICATION|HISTORY|CLINICAL\s+HISTORY|TECHNIQUE|COMPARISON|WET\s+READ)\s*:.*$",
            "",
            body,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        combined = _clean(body)
        findings_c = combined

    return findings_c, impression_c, combined


def clean_frontal_report(text: str) -> str:
    """
    Normalizes single-view-inconsistent longitudinal and lateral phrasing
    while strictly preserving all clinical findings, sides, lobes, severity, and negations.
    """
    orig = re.sub(r"\s+", " ", str(text or "").strip().lower())
    if not orig:
        return ""

    s = orig
    # Replace combined PA/AP + lateral intro view phrases with frontal view
    s = re.sub(
        r"\b(?:pa|ap|frontal|upright)\s+and\s+lateral\s+(?:views?|radiographs?)\s+of\s+the\s+chest(?:\s+(?:were\s+obtained|are\s+provided|provided|demonstrate))?\b",
        "frontal view of the chest",
        s,
    )
    s = re.sub(r"\btwo\s+(?:ap\s+upright\s+|frontal\s+)?views\s+of\s+the\s+chest\b", "frontal view of the chest", s)
    s = re.sub(r"\b(?:pa|ap|frontal)\s+and\s+lateral\b", "frontal", s)

    # Strip longitudinal comparison lead-ins referencing prior studies
    s = re.sub(
        r"(?:as\s+compared\s+to|in\s+comparison\s+with|compared\s+(?:to|with))\s+"
        r"(?:the\s+)?(?:prior|previous|earlier)?\s*(?:chest\s+)?(?:radiographs?|studies|study|exams?|films?|x-?rays?)"
        r"(?:\s+(?:from|obtained|dated|of)[^,.;]*)?(?:\s*,|\s+there\s+(?:is|are|has\s+been)|\s*;)?\s*",
        "",
        s,
    )
    s = re.sub(r"\bsince\s+(?:the\s+)?(?:prior|previous)\s+(?:radiograph|study|exam|chest\s+x-?ray)[^,.;]*[,.]?\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    if len(s.split()) < 4:
        return orig
    return s


def parse_reports_zip(zip_path: Path, target_study_ids: set[int]) -> dict[int, dict]:
    print(f"[*] Matching downloaded images with reports in {zip_path.name} ...")
    reports = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        namelist = [n for n in zf.namelist() if n.endswith(".txt")]
        for name in tqdm(namelist, desc="Reading reports.zip"):
            stem = Path(name).stem
            if not stem.startswith("s"):
                continue
            try:
                sid = int(stem[1:])
            except ValueError:
                continue
            if sid not in target_study_ids:
                continue
            raw_txt = zf.read(name).decode("utf-8", errors="ignore")
            f_txt, i_txt, comb_txt = extract_findings_and_impression(raw_txt)
            if len(comb_txt.split()) >= 1:
                reports[sid] = {
                    "findings": f_txt,
                    "impression": i_txt,
                    "target_report": comb_txt,
                    "frontal_clean_report": clean_frontal_report(comb_txt),
                }
    return reports


def assign_patient_grouped_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Groups strictly by subject_id with pathology stratification (zero patient overlap)."""
    rng = np.random.RandomState(seed)
    subj_stats = df.groupby("subject_id")["is_pathological"].max().reset_index()

    path_subj = subj_stats[subj_stats["is_pathological"]]["subject_id"].values.copy()
    norm_subj = subj_stats[~subj_stats["is_pathological"]]["subject_id"].values.copy()
    rng.shuffle(path_subj)
    rng.shuffle(norm_subj)

    def _split_arr(arr: np.ndarray):
        n = len(arr)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        return set(arr[:n_tr]), set(arr[n_tr:n_tr + n_va]), set(arr[n_tr + n_va:])

    p_tr, p_va, p_te = _split_arr(path_subj)
    n_tr, n_va, n_te = _split_arr(norm_subj)

    tr_subj = p_tr | n_tr
    va_subj = p_va | n_va
    te_subj = p_te | n_te

    def _map_split(sid):
        if sid in tr_subj:
            return "train"
        if sid in va_subj:
            return "val"
        return "test"

    df = df.copy()
    df["split"] = df["subject_id"].map(_map_split)
    return df


def main():
    parser = argparse.ArgumentParser(description="Portable Patient-Grouped & Official MIMIC-CXR Split Builder")
    parser.add_argument("--split_mode", choices=["patient", "official"], default="patient")
    parser.add_argument("--output_dir", type=str, default=str(BASE_DIR / "data" / "splits_mimic_sci"))
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.20)
    parser.add_argument("--test_ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded_dicoms = {
        p.stem: p
        for p in RESIZED_DIR.glob("*.jpg")
        if p.stat().st_size > 500
    }
    print(f"[*] Found {len(downloaded_dicoms)} local 256x256 JPG images in {RESIZED_DIR}")
    if not downloaded_dicoms:
        raise RuntimeError(f"No JPG images found in {RESIZED_DIR}")

    meta_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-metadata.csv.gz")
    split_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-split.csv.gz")
    chex_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-chexpert.csv.gz")

    sub_meta = meta_df[meta_df["dicom_id"].astype(str).isin(downloaded_dicoms.keys())].copy()
    # Prefer frontal PA/AP view if multiple images share a study_id
    sub_meta["view_rank"] = sub_meta["ViewPosition"].map({"PA": 0, "AP": 1}).fillna(2)
    sub_meta = sub_meta.sort_values(["study_id", "view_rank"]).drop_duplicates(subset=["study_id"]).copy()

    sub_meta = sub_meta.merge(split_df[["dicom_id", "split"]].rename(columns={"split": "official_split"}), on="dicom_id", how="left")
    sub_meta = sub_meta.merge(chex_df, on=["subject_id", "study_id"], how="left")

    reports_map = parse_reports_zip(
        MIMIC_DIR / "mimic-cxr-reports.zip",
        set(sub_meta["study_id"].astype(int).tolist()),
    )
    sub_meta = sub_meta[sub_meta["study_id"].astype(int).isin(reports_map.keys())].copy()
    print(f"[✓] Matched {len(sub_meta)} local frontal studies with valid reports.")

    sub_meta["is_pathological"] = sub_meta["study_id"].astype(int).map(
        lambda sid: any(v > 0.5 for v in extract_clinical_disease_vector(reports_map[sid]["target_report"])[1:])
    )

    if args.split_mode == "official":
        sub_meta["split"] = sub_meta["official_split"].replace({"validate": "val"})
        sub_meta = sub_meta[sub_meta["split"].isin(["train", "val", "test"])].copy()
    else:
        sub_meta = assign_patient_grouped_splits(sub_meta, args.train_ratio, args.val_ratio, args.seed)

    # Verify zero patient leakage
    tr_p = set(sub_meta[sub_meta["split"] == "train"]["subject_id"].unique())
    va_p = set(sub_meta[sub_meta["split"] == "val"]["subject_id"].unique())
    te_p = set(sub_meta[sub_meta["split"] == "test"]["subject_id"].unique())
    overlap = len(tr_p & va_p) + len(tr_p & te_p) + len(va_p & te_p)
    print(f"[*] Unique patients — Train: {len(tr_p)}, Val: {len(va_p)}, Test: {len(te_p)} | Cross-split overlap: {overlap}")

    summary = {"split_mode": args.split_mode, "seed": args.seed, "patient_overlap": overlap, "splits": {}}
    train_reports = []

    for sp_name, fname in [("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        part = sub_meta[sub_meta["split"] == sp_name].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        rows = []
        for _, row in part.iterrows():
            sid = int(row["study_id"])
            dicom_id = str(row["dicom_id"])
            rep_info = reports_map[sid]
            rel_img_path = f"data/mimic/resized_images/256/{dicom_id}.jpg"
            rec = {
                "image_id": f"{dicom_id}.jpg",
                "dicom_id": dicom_id,
                "subject_id": int(row["subject_id"]),
                "study_id": f"s{sid}",
                "ViewPosition": str(row.get("ViewPosition", "Frontal")),
                "projection": "Frontal",
                "official_split": str(row.get("official_split", "")),
                "image_path": rel_img_path,
                "target_report": rep_info["target_report"],
                "frontal_clean_report": rep_info["frontal_clean_report"],
                "processed_target_report": rep_info["target_report"],
                "findings": rep_info["findings"],
                "impression": rep_info["impression"],
            }
            for node in DEFAULT_DISEASE_NODES:
                val = row.get(node, np.nan)
                rec[f"chexpert_{node}"] = float(val) if pd.notna(val) else -1.0
            rows.append(rec)
            if sp_name == "train":
                train_reports.append(rep_info["target_report"])

        out_csv = out_dir / fname
        out_df = pd.DataFrame(rows)
        out_df.to_csv(out_csv, index=False)
        n_path = int(part["is_pathological"].sum())
        summary["splits"][sp_name] = {
            "studies": len(out_df),
            "unique_patients": int(out_df["subject_id"].nunique()) if len(out_df) else 0,
            "pathological": n_path,
            "normal": int(len(out_df) - n_path),
            "pathological_pct": round(100.0 * n_path / max(1, len(out_df)), 2),
        }
        print(f"[✓] Saved {out_csv}: {len(out_df)} studies ({n_path} pathological)")

    if args.split_mode == "official" and (summary["splits"]["val"]["studies"] < 100 or summary["splits"]["test"]["studies"] < 100):
        print("[!] WARNING: Official val/test splits have <100 local images. Run scripts/download_official_mimic_val_test.py first or use --split_mode patient.")

    # Build clean negation-aware empirical disease co-occurrence graph from TRAIN split only
    emp_adj = build_empirical_cooccurrence_adjacency(train_reports)
    emp_path = out_dir / "empirical_disease_graph.pt"
    torch.save({
        "node_names": DEFAULT_DISEASE_NODES,
        "adjacency": emp_adj,
        "num_train_reports": len(train_reports),
        "note": "Clean negation-aware Ochiai empirical co-occurrence graph built strictly from train.csv",
    }, emp_path)
    print(f"[✓] Saved clean empirical graph: {emp_path} (No Finding off-diag sum={float(emp_adj[0, 1:].sum()):.4f})")

    summary_path = out_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[✓] Saved {summary_path}")


if __name__ == "__main__":
    main()
