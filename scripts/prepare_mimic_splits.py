"""
Step 2 (Split Builder Only - 100% Offline):
Builds `data/splits_mimic_frontal/{train,val,test}.csv` from the downloaded images
in `data/mimic/resized_images/256/` and the reports in `data/mimic/mimic-cxr-reports.zip`.

Does NOT connect to PhysioNet or ask for a password. Run this after `scripts/download_mimic_10k_images.py`.
"""

import re
import zipfile
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
MIMIC_DIR = BASE_DIR / "data" / "mimic"
RESIZED_DIR = MIMIC_DIR / "resized_images" / "256"
OUTPUT_SPLIT_DIR = BASE_DIR / "data" / "splits_mimic_frontal"


def extract_findings_and_impression(raw_text: str) -> tuple[str, str, str]:
    """
    Extracts FINDINGS and IMPRESSION sections from a MIMIC-CXR free-text report.
    Includes fallback for MIMIC-CXR reports that use CONCLUSION/INTERPRETATION or unstructured paragraphs.
    """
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

    # Fallback for unstructured MIMIC reports without explicit FINDINGS:/IMPRESSION: headers
    if len(combined.split()) < 5:
        body = re.sub(r"^\s*FINAL\s+REPORT\s*", "", text, flags=re.IGNORECASE)
        body = re.sub(
            r"^\s*(?:EXAMINATION|INDICATION|HISTORY|CLINICAL\s+HISTORY|TECHNIQUE|COMPARISON| WET\s+READ)\s*:.*$",
            "",
            body,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        combined = _clean(body)
        findings_c = combined

    return findings_c, impression_c, combined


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
                }
    return reports


def main():
    parser = argparse.ArgumentParser(description="Step 2: Offline MIMIC-CXR Split Builder from Downloaded Images")
    parser.add_argument("--train_ratio", type=float, default=0.70, help="Train split ratio (default: 0.70)")
    parser.add_argument("--val_ratio", type=float, default=0.20, help="Validation split ratio (default: 0.20)")
    parser.add_argument("--test_ratio", type=float, default=0.10, help="Test split ratio (default: 0.10)")
    parser.add_argument("--max_cases", type=int, default=10000, help="Exact total matched cases to include (default: 10000)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    downloaded_dicoms = {
        p.stem: p
        for p in RESIZED_DIR.glob("*.jpg")
        if p.stat().st_size > 500
    }
    print(f"[*] Found {len(downloaded_dicoms)} downloaded 256x256 JPG images in {RESIZED_DIR}")
    if not downloaded_dicoms:
        raise RuntimeError(f"No downloaded images found in {RESIZED_DIR}. Run scripts/download_mimic_10k_images.py first.")

    meta_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-metadata.csv.gz")
    sub_meta = meta_df[meta_df["dicom_id"].astype(str).isin(downloaded_dicoms.keys())].drop_duplicates(subset=["study_id"]).copy()

    reports_map = parse_reports_zip(
        MIMIC_DIR / "mimic-cxr-reports.zip",
        set(sub_meta["study_id"].astype(int).tolist()),
    )
    sub_meta = sub_meta[sub_meta["study_id"].astype(int).isin(reports_map.keys())].copy()
    print(f"[✓] Matched {len(sub_meta)} downloaded images with valid clinical reports.")

    # Exact 70% train / 20% val / 10% test split (shuffled deterministically)
    sub_meta = sub_meta.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.max_cases and len(sub_meta) > args.max_cases:
        sub_meta = sub_meta.head(args.max_cases).reset_index(drop=True)
    total_cases = len(sub_meta)
    n_tr = int(round(total_cases * args.train_ratio))
    n_va = int(round(total_cases * args.val_ratio))

    splits = (
        ["train"] * n_tr
        + ["val"] * n_va
        + ["test"] * max(0, total_cases - n_tr - n_va)
    )
    sub_meta["split"] = splits[:total_cases]

    OUTPUT_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for sp_name, fname in [("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        part = sub_meta[sub_meta["split"] == sp_name]
        rows = []
        for _, row in part.iterrows():
            sid = int(row["study_id"])
            dicom_id = str(row["dicom_id"])
            img_path = downloaded_dicoms[dicom_id]
            rep_info = reports_map[sid]
            rows.append({
                "image_id": f"{dicom_id}.jpg",
                "projection": "Frontal",
                "org_caption": rep_info["target_report"],
                "study_id": f"s{sid}",
                "image_path": str(img_path),
                "target_report": rep_info["target_report"],
                "processed_target_report": rep_info["target_report"],
                "findings": rep_info["findings"],
                "impression": rep_info["impression"],
            })
        out_csv = OUTPUT_SPLIT_DIR / fname
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[✓] Saved {out_csv}: {len(rows)} cases")


if __name__ == "__main__":
    main()

