"""
Step 1 (Download Only): Fast 10,000 Frontal MIMIC-CXR-JPG Downloader.

What this script does:
  - Does NOT waste time scanning reports.zip or building CSV splits.
  - Preserves all images already downloaded in `data/mimic/resized_images/256/`.
  - Selects a pathology-balanced list of 10,000 Frontal (PA/AP) studies from `metadata.csv.gz` + `chexpert.csv.gz`.
  - Saves the target list to `data/mimic/target_10k_images.csv` so pausing and resuming is instant (0.5 sec startup).
  - Downloads and resizes to 256x256 in RAM using a 24-thread persistent HTTP keep-alive connection pool.
"""

import os
import io
import time
import getpass
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.auth import HTTPBasicAuth
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
MIMIC_DIR = BASE_DIR / "data" / "mimic"
RESIZED_DIR = MIMIC_DIR / "resized_images" / "256"
MANIFEST_CSV = MIMIC_DIR / "target_10k_images.csv"

JPG_BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0"
WGET_HEADERS = {
    "User-Agent": "Wget/1.21.4 (darwin)",
    "Accept": "*/*",
    "Connection": "keep-alive",
}


def build_or_load_10k_manifest(target_count: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Builds or loads a fixed 10,000 Frontal image manifest, keeping all already-downloaded images."""
    existing_dicoms = {p.stem for p in RESIZED_DIR.glob("*.jpg") if p.stat().st_size > 500}

    if MANIFEST_CSV.exists():
        df_man = pd.read_csv(MANIFEST_CSV)
        if len(df_man) == target_count:
            print(f"[✓] Loaded cached 10k target list: {MANIFEST_CSV.name} ({len(existing_dicoms)} already on disk)")
            return df_man

    print("[*] Selecting 10,000 pathology-balanced Frontal images (including already downloaded ones)...")
    meta_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-metadata.csv.gz")
    chex_df = pd.read_csv(MIMIC_DIR / "mimic-cxr-2.0.0-chexpert.csv.gz")

    frontal_df = meta_df[meta_df["ViewPosition"].isin({"PA", "AP"})].drop_duplicates(subset=["study_id"]).copy()
    frontal_df = frontal_df.merge(chex_df, on=["subject_id", "study_id"], how="left")

    pathology_cols = [
        c for c in chex_df.columns
        if c not in ("subject_id", "study_id", "No Finding")
    ]
    frontal_df["is_pathological"] = (frontal_df[pathology_cols] == 1.0).any(axis=1)
    frontal_df["already_on_disk"] = frontal_df["dicom_id"].astype(str).isin(existing_dicoms)

    on_disk_df = frontal_df[frontal_df["already_on_disk"]]
    rem_df = frontal_df[~frontal_df["already_on_disk"]]

    needed = max(0, target_count - len(on_disk_df))
    rng = np.random.RandomState(seed)

    if needed > 0:
        path_sub = rem_df[rem_df["is_pathological"]]
        norm_sub = rem_df[~rem_df["is_pathological"]]
        n_path = min(len(path_sub), int(needed * 0.65))
        n_norm = min(len(norm_sub), needed - n_path)
        chosen_p = path_sub.sample(n=n_path, random_state=rng)
        chosen_n = norm_sub.sample(n=n_norm, random_state=rng)
        selected_df = pd.concat([on_disk_df, chosen_p, chosen_n], ignore_index=True)
    else:
        selected_df = on_disk_df.head(target_count).copy()

    out_df = selected_df[["subject_id", "study_id", "dicom_id", "ViewPosition", "is_pathological"]].copy()
    out_df.to_csv(MANIFEST_CSV, index=False)
    print(f"[✓] Saved fixed 10,000 image manifest to {MANIFEST_CSV}")
    return out_df


def download_and_resize_one(task: tuple[str, Path], session: requests.Session) -> bool:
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
    parser = argparse.ArgumentParser(description="Step 1: Pure 10,000 Frontal MIMIC-CXR Image Downloader")
    parser.add_argument("--user", type=str, default=os.environ.get("PHYSIONET_USER", ""), help="PhysioNet username")
    parser.add_argument("--password", type=str, default="", help="PhysioNet password")
    parser.add_argument("--total_images", type=int, default=10000, help="Total Frontal images to have on disk")
    parser.add_argument("--workers", type=int, default=10, help="Parallel download threads (10 avoids PhysioNet 429 rate-limits)")
    args = parser.parse_args()

    if not args.user:
        print("[X] PhysioNet kullanici adi gerekli: --user <KULLANICI> veya PHYSIONET_USER env degiskeni verin.", flush=True)
        return

    MIMIC_DIR.mkdir(parents=True, exist_ok=True)
    RESIZED_DIR.mkdir(parents=True, exist_ok=True)

    req_meta = [
        MIMIC_DIR / "mimic-cxr-2.0.0-metadata.csv.gz",
        MIMIC_DIR / "mimic-cxr-2.0.0-chexpert.csv.gz",
    ]
    missing_meta = [p.name for p in req_meta if not p.exists() or p.stat().st_size < 1024]
    if missing_meta:
        print(f"[X] Eksik MIMIC metadata dosyalari: {', '.join(missing_meta)}", flush=True)
        print("    Once 'python scripts/download_mimic_metadata.py --user <KULLANICI>' calistirin veya GUI'den 'Metadata & Raporlari Indir' butonuna basin.", flush=True)
        return

    manifest_df = build_or_load_10k_manifest(target_count=args.total_images)

    existing_dicoms = {p.stem for p in RESIZED_DIR.glob("*.jpg") if p.stat().st_size > 500}
    if len(existing_dicoms) >= args.total_images:
        print(f"[✓] All {len(existing_dicoms)}/{args.total_images} images are already on disk! Run scripts/prepare_mimic_splits.py")
        return

    print(f"[*] Currently on disk: {len(existing_dicoms)}/{args.total_images} images. Missing: {args.total_images - len(existing_dicoms)}")
    password = args.password or os.environ.get("PHYSIONET_PASSWORD") or getpass.getpass(
        f"Enter PhysioNet password for user '{args.user}': "
    )
    session = requests.Session()
    session.auth = HTTPBasicAuth(args.user, password)
    session.headers.update(WGET_HEADERS)
    retry_strategy = Retry(
        total=5,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=args.workers + 8, pool_maxsize=args.workers + 8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    for pass_idx in range(1, 5):
        existing_dicoms = {p.stem for p in RESIZED_DIR.glob("*.jpg") if p.stat().st_size > 500}
        pending_tasks = []
        for _, row in manifest_df.iterrows():
            dicom_id = str(row["dicom_id"])
            if dicom_id in existing_dicoms:
                continue
            subj_str = f"p{int(row['subject_id'])}"
            pref_str = subj_str[:3]
            stud_str = f"s{int(row['study_id'])}"
            url = f"{JPG_BASE_URL}/files/{pref_str}/{subj_str}/{stud_str}/{dicom_id}.jpg"
            out_path = RESIZED_DIR / f"{dicom_id}.jpg"
            pending_tasks.append((url, out_path))

        if not pending_tasks:
            break

        already_done = args.total_images - len(pending_tasks)
        print(f"[*] Pass {pass_idx}: {already_done}/{args.total_images} on disk, downloading {len(pending_tasks)} remaining...")

        pool = ThreadPoolExecutor(max_workers=args.workers)
        try:
            futures = [pool.submit(download_and_resize_one, t, session) for t in pending_tasks]
            done_cnt = already_done
            since_emit = 0
            print(f"[PROGRESS] {done_cnt}/{args.total_images} ({100.0 * done_cnt / max(1, args.total_images):.1f}%)", flush=True)
            with tqdm(total=args.total_images, initial=already_done, unit="img", desc=f"Pass {pass_idx} (10k MIMIC-CXR)") as pbar:
                for fut in as_completed(futures):
                    if fut.result():
                        pbar.update(1)
                        done_cnt += 1
                        since_emit += 1
                        if since_emit >= 25 or done_cnt >= args.total_images:
                            print(
                                f"[PROGRESS] {done_cnt}/{args.total_images} ({100.0 * done_cnt / max(1, args.total_images):.1f}%)",
                                flush=True,
                            )
                            since_emit = 0
        except KeyboardInterrupt:
            print("\n[!] Paused by user (Ctrl+C). All downloaded images are safely saved!")
            pool.shutdown(wait=False, cancel_futures=True)
            return
        else:
            pool.shutdown(wait=True)

    total_now = len([p for p in RESIZED_DIR.glob("*.jpg") if p.stat().st_size > 500])
    print(f"\n[✓] Download Complete! Total 256x256 images in {RESIZED_DIR}: {total_now}")
    print("[✓] Whenever you are ready to build the CSV splits, run: .venv/bin/python scripts/prepare_mimic_splits.py")


if __name__ == "__main__":
    main()

