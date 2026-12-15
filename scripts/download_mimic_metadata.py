#!/usr/bin/env python3
"""
Step 0 (MIMIC-CXR Metadata & Reports Downloader):
Downloads the 4 required PhysioNet metadata & radiology report archives into `data/mimic/`:
  1. mimic-cxr-2.0.0-metadata.csv.gz
  2. mimic-cxr-2.0.0-chexpert.csv.gz
  3. mimic-cxr-2.0.0-split.csv.gz
  4. mimic-cxr-reports.zip

Skips files already present (> 1 KB) unless `--force` is passed.
Writes atomically via `.tmp` + `os.replace()` for Windows/Linux/macOS safety.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent.parent
MIMIC_DIR = BASE_DIR / "data" / "mimic"

FILES_TO_DOWNLOAD = [
    (
        "mimic-cxr-2.0.0-metadata.csv.gz",
        "https://physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-metadata.csv.gz",
    ),
    (
        "mimic-cxr-2.0.0-chexpert.csv.gz",
        "https://physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-chexpert.csv.gz",
    ),
    (
        "mimic-cxr-2.0.0-split.csv.gz",
        "https://physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-split.csv.gz",
    ),
    (
        "mimic-cxr-reports.zip",
        "https://physionet.org/files/mimic-cxr/2.0.0/mimic-cxr-reports.zip",
    ),
]

HEADERS = {
    "User-Agent": "Wget/1.21.4 (cross-platform)",
    "Accept": "*/*",
    "Connection": "keep-alive",
}


def download_stream(
    session: requests.Session,
    url: str,
    dest: Path,
    file_idx: int,
    total_files: int,
) -> bool:
    tmp_path = dest.with_name(dest.name + ".tmp")
    print(f"[*] [{file_idx}/{total_files}] İndiriliyor: {dest.name}", flush=True)
    try:
        with session.get(url, stream=True, timeout=60) as resp:
            if resp.status_code == 401 or resp.status_code == 403:
                print(
                    f"[X] PhysioNet yetki/şifre hatası (HTTP {resp.status_code}) -> {dest.name}. "
                    "Kullanıcı adı, şifre ve PhysioNet MIMIC-CXR DUA onayını kontrol edin.",
                    flush=True,
                )
                return False
            if resp.status_code != 200:
                print(f"[X] İndirme başarısız (HTTP {resp.status_code}): {dest.name}", flush=True)
                return False

            total_bytes = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            next_mb_mark = 5 * 1024 * 1024
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_mb_mark:
                        mb_done = downloaded / (1024 * 1024)
                        if total_bytes > 0:
                            mb_tot = total_bytes / (1024 * 1024)
                            print(
                                f"    -> {dest.name}: {mb_done:.1f} / {mb_tot:.1f} MB ({100.0 * downloaded / total_bytes:.1f}%)",
                                flush=True,
                            )
                        else:
                            print(f"    -> {dest.name}: {mb_done:.1f} MB indirildi", flush=True)
                        next_mb_mark += 5 * 1024 * 1024

        if tmp_path.stat().st_size < 1024:
            print(f"[X] İndirilen dosya çok küçük ({tmp_path.stat().st_size} B), iptal edildi: {dest.name}", flush=True)
            tmp_path.unlink(missing_ok=True)
            return False

        os.replace(tmp_path, dest)
        mb_final = dest.stat().st_size / (1024 * 1024)
        print(f"[✓] Tamamlandı: {dest.name} ({mb_final:.2f} MB)", flush=True)
        return True
    except Exception as exc:
        print(f"[X] İndirme hatası ({dest.name}): {exc}", flush=True)
        tmp_path.unlink(missing_ok=True)
        return False


def main():
    parser = argparse.ArgumentParser(description="MIMIC-CXR Official Metadata & Reports Downloader")
    parser.add_argument("--user", type=str, required=True, help="PhysioNet username")
    parser.add_argument("--password", type=str, default="", help="PhysioNet password (or PHYSIONET_PASSWORD env var)")
    parser.add_argument("--out_dir", type=str, default=str(MIMIC_DIR), help="Target directory (default: data/mimic)")
    parser.add_argument("--skip_reports", action="store_true", help="Skip mimic-cxr-reports.zip")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [item for item in FILES_TO_DOWNLOAD if not (args.skip_reports and item[0] == "mimic-cxr-reports.zip")]
    pending: list[tuple[str, str]] = []
    for fname, url in targets:
        dest = out_dir / fname
        if not args.force and dest.exists() and dest.stat().st_size > 1024:
            print(f"[✓] Zaten mevcut, atlanıyor: {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
        else:
            pending.append((fname, url))

    total_files = len(targets)
    already_ok = total_files - len(pending)
    print(f"[PROGRESS] {already_ok}/{total_files} ({100.0 * already_ok / max(1, total_files):.1f}%)", flush=True)

    if not pending:
        print("[✓] Tüm MIMIC-CXR metadata ve rapor dosyaları hazır!", flush=True)
        return

    password = args.password or os.environ.get("PHYSIONET_PASSWORD") or getpass.getpass(
        f"Enter PhysioNet password for user '{args.user}': "
    )

    session = requests.Session()
    session.auth = HTTPBasicAuth(args.user, password)
    session.headers.update(HEADERS)
    adapter = HTTPAdapter(
        max_retries=Retry(total=5, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504]),
        pool_connections=4,
        pool_maxsize=4,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    done_count = already_ok
    for idx, (fname, url) in enumerate(pending, start=1):
        ok = download_stream(session, url, out_dir / fname, already_ok + idx, total_files)
        if not ok:
            sys.exit(1)
        done_count += 1
        print(f"[PROGRESS] {done_count}/{total_files} ({100.0 * done_count / max(1, total_files):.1f}%)", flush=True)

    print("[✓] MIMIC-CXR metadata ve rapor indirmesi tamamlandı!", flush=True)


if __name__ == "__main__":
    main()
