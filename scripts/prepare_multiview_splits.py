#!/usr/bin/env python3
"""
Prepare Patient-Level Leak-Free Multi-View (Frontal + Lateral) Dataset Splits.
Pairs Frontal and Lateral Chest X-Rays for each patient study from Kaggle IU-Xray.
Saves to data/splits_multiview/train.csv, val.csv, test.csv
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

def prepare_multiview_splits(
    cleaned_csv_path: str = "data/kaggle_iu_xray/cleaned_dataset.csv",
    images_dir: str = "data/kaggle_iu_xray/resized_images/256",
    output_dir: str = "data/splits_multiview",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    np.random.seed(seed)
    out_path = BASE_DIR / output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    csv_file = BASE_DIR / cleaned_csv_path
    img_base = BASE_DIR / images_dir

    print(f"[*] Reading cleaned dataset from {csv_file}")
    df = pd.read_csv(csv_file)

    # Extract study_id (e.g. CXR1900_IM-0584-1001.png -> CXR1900)
    df["study_id"] = df["image_id"].apply(lambda x: str(x).split("_")[0])

    # Group by study
    grouped = df.groupby("study_id")

    records = []
    print(f"[*] Total unique studies found: {len(grouped)}")

    for study_id, group in grouped:
        frontals = group[group["projection"] == "Frontal"]
        laterals = group[group["projection"] == "Lateral"]

        # Prefer studies that have at least one frontal image
        if len(frontals) > 0:
            frontal_row = frontals.iloc[0]
            frontal_img_name = frontal_row["image_id"]
            frontal_img_path = img_base / frontal_img_name
            caption = str(frontal_row["org_caption"]).strip()

            if not frontal_img_path.exists():
                continue

            if len(laterals) > 0:
                lateral_row = laterals.iloc[0]
                lateral_img_name = lateral_row["image_id"]
                lateral_img_path = img_base / lateral_img_name
                has_dual_view = lateral_img_path.exists()
            else:
                lateral_img_name = frontal_img_name
                lateral_img_path = frontal_img_path
                has_dual_view = False

            records.append({
                "study_id": study_id,
                "frontal_image_id": frontal_img_name,
                "frontal_image_path": str(frontal_img_path),
                "lateral_image_id": lateral_img_name if has_dual_view else frontal_img_name,
                "lateral_image_path": str(lateral_img_path if has_dual_view else frontal_img_path),
                "has_dual_view": has_dual_view,
                "target_report": caption
            })

    multiview_df = pd.DataFrame(records)
    print(f"[*] Valid Frontal-anchored studies: {len(multiview_df)}")
    print(f"    - True Dual-View (Frontal + Lateral): {multiview_df['has_dual_view'].sum()} ({100*multiview_df['has_dual_view'].mean():.1f}%)")
    print(f"    - Single-View Fallback (Frontal-only): {(~multiview_df['has_dual_view']).sum()} ({100*(~multiview_df['has_dual_view']).mean():.1f}%)")

    # Patient-level shuffle for leak-free splits
    unique_studies = multiview_df["study_id"].unique()
    np.random.shuffle(unique_studies)

    n_total = len(unique_studies)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_studies = set(unique_studies[:n_train])
    val_studies = set(unique_studies[n_train:n_train + n_val])
    test_studies = set(unique_studies[n_train + n_val:])

    train_df = multiview_df[multiview_df["study_id"].isin(train_studies)].reset_index(drop=True)
    val_df = multiview_df[multiview_df["study_id"].isin(val_studies)].reset_index(drop=True)
    test_df = multiview_df[multiview_df["study_id"].isin(test_studies)].reset_index(drop=True)

    print(f"\n[*] Split Statistics (Leak-Free Patient-Level):")
    print(f"    - Train: {len(train_df)} studies (Dual-View: {train_df['has_dual_view'].sum()})")
    print(f"    - Val:   {len(val_df)} studies (Dual-View: {val_df['has_dual_view'].sum()})")
    print(f"    - Test:  {len(test_df)} studies (Dual-View: {test_df['has_dual_view'].sum()})")

    # Save to disk
    train_df.to_csv(out_path / "train.csv", index=False)
    val_df.to_csv(out_path / "val.csv", index=False)
    test_df.to_csv(out_path / "test.csv", index=False)
    print(f"[✓] Saved multi-view splits to {out_path}")

if __name__ == "__main__":
    prepare_multiview_splits()
