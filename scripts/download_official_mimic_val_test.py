#!/usr/bin/env python3
"""
Optional PhysioNet Downloader for Official MIMIC-CXR `validate` and `test` Frontal Splits
(Advisor Item 4: matching exact RAMT / MIMIC-CXR official split evaluation).

Downloads ONLY missing frontal (PA/AP) JPG images belonging to official `validate` and `test`
splits from PhysioNet and resizes them to 256x256 in `data/mimic/resized_images/256/`.
After completion, rebuild official splits via:
  python scripts/prepare_sci_splits.py --split_mode official --output_dir data/splits_mimic_official
"""

from __future__ import annotations

import argparse
import getpass
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth
from tqdm import tqdm
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent.parent
MIMIC_DIR = BASE_DIR / "data" / "mimic"
RESIZED_DIR = MIMIC_DIR / "resized_images" / "256"
JPG_BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0"
WGET_HEADERS = {
    "User-Agent": "Wget/1.21.4 (linux)",
    "Accept": "*/*",
    "Connection": "keep-alive",
}


def download_one(task: tuple[str, Path], session: requests.Session) -> bool:
    url, out_path = task
    if out_path.exists() and out_path.stat().st_size > 500:
        return True
    for attempt in range(4):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(0.8 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return False
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img = img.resize((256, 256), Image.Resampling.BILINEAR)
            tmp_path = out_path.with_suffix(".jpg.tmp")
            img.save(tmp_path, format="JPEG", quality=92)
            os.replace(tmp_path, out_path)
            return True
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser(description="Download Official MIMIC-CXR Frontal Val & Test Splits")
    ap.add_argument("--user", type=str, required=True, help="PhysioNet username")
    ap.add_argument("--password", type=str, default="", help="PhysioNet password (or PHYSIONET_PASSWORD env var)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_test", type=int, default=-1, help="Optional cap on test studies (-1 = all)")
    ap.add_argument("--max_val", type=int, default=-1, help="Optional cap on validate studies (-1 = all)")
    args = ap.parse_args()

    RESIZED_DIR.mkdir(parents=True, exist_ok=True)
    req_meta = [
        MIMIC_DIR / "mimic-cxr-2.0.0-metadata.csv.gz",
        MIMIC_DIR / "mimic-cxr-2.0.0-split.csv.gz",
    ]
    missing_meta = [p.name for p in req_meta if not p.exists() or p.stat().st_size < 1024]
    if missing_meta:
        print(f"[X] Eksik MIMIC metadata dosyalari: {', '.join(missing_meta)}", flush=True)
        print("    Once 'python scripts/download_mimic_metadata.py --user <KULLANICI>' calistirin.", flush=True)
        return

    meta_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-metadata.csv.gz")
    split_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-split.csv.gz")

    frontal = meta_df[meta_df["ViewPosition"].isin({"PA", "AP"})].copy()
    frontal["view_rank"] = frontal["ViewPosition"].map({"PA": 0, "AP": 1}).fillna(2)
    frontal = frontal.sort_values(["study_id", "view_rank"]).drop_duplicates(subset=["study_id"])
    frontal = frontal.merge(split_df[["dicom_id", "split"]], on="dicom_id", how="inner")

    val_df = frontal[frontal["split"] == "validate"].copy()
    test_df = frontal[frontal["split"] == "test"].copy()
    if args.max_val > 0:
        val_df = val_df.head(args.max_val)
    if args.max_test > 0:
        test_df = test_df.head(args.max_test)

    target_df = pd.concat([val_df, test_df], ignore_index=True)
    existing = {p.stem for p in RESIZED_DIR.glob("*.jpg") if p.stat().st_size > 500}

    pending = []
    for _, row in target_df.iterrows():
        dicom_id = str(row["dicom_id"])
        if dicom_id in existing:
            continue
        subj_str = f"p{int(row['subject_id'])}"
        pref_str = subj_str[:3]
        stud_str = f"s{int(row['study_id'])}"
        url = f"{JPG_BASE_URL}/files/{pref_str}/{subj_str}/{stud_str}/{dicom_id}.jpg"
        pending.append((url, RESIZED_DIR / f"{dicom_id}.jpg"))

    print(f"[*] Official frontal val={len(val_df)}, test={len(test_df)} | Already on disk={len(target_df)-len(pending)} | To download={len(pending)}")
    if not pending:
        print("[✓] All requested official val/test frontal images are already on disk!")
        return

    password = args.password or os.environ.get("PHYSIONET_PASSWORD") or getpass.getpass(
        f"Enter PhysioNet password for user '{args.user}': "
    )
    session = requests.Session()
    session.auth = HTTPBasicAuth(args.user, password)
    session.headers.update(WGET_HEADERS)
    adapter = HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504]),
                          pool_connections=args.workers + 8, pool_maxsize=args.workers + 8)
    session.mount("https://", adapter)

    ok = 0
    processed = 0
    total_pending = len(pending)
    print(f"[PROGRESS] 0/{total_pending} (0.0%)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, t, session) for t in pending]
        with tqdm(total=total_pending, unit="img", desc="Official Val/Test MIMIC-CXR") as pbar:
            for fut in as_completed(futures):
                if fut.result():
                    ok += 1
                processed += 1
                pbar.update(1)
                if processed % 25 == 0 or processed == total_pending:
                    print(f"[PROGRESS] {processed}/{total_pending} ({100.0 * processed / max(1, total_pending):.1f}%)", flush=True)
    print(f"[✓] Downloaded {ok}/{total_pending} images. Now run: python scripts/prepare_sci_splits.py --split_mode official --output_dir data/splits_mimic_official", flush=True)


if __name__ == "__main__":
    main()
