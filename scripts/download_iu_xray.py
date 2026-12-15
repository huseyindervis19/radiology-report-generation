#!/usr/bin/env python3
"""
IU X-Ray (Indiana University Chest X-Ray) Downloader & Normalizer.

Supports 3 sources:
  1. openi (default, NO login / NO API key): downloads official NIH Open-i archives
     (`NLMCXR_reports.tgz` + `NLMCXR_png.tgz`), extracts safely, parses XML reports,
     resizes PNGs to 256/512, and creates `cleaned_dataset.csv`.
  2. local_zip: extracts a user-provided Kaggle/IU X-Ray `.zip` archive into `--out_dir`
     (default `data/kaggle_iu_xray`) and verifies CSV + image structure.
  3. kaggle: invokes Kaggle CLI (`kaggle datasets download -d <slug> --unzip`).

Windows, macOS, and Linux compatible; uses atomic `os.replace()` writes and emits
`[PROGRESS] done/total (pct%)` lines for live GUI progress tracking.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent.parent
OPENI_REPORTS_URL = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz"
OPENI_PNG_URL = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz"


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest_dir / m.name).resolve()
            if not str(target).startswith(str(dest_root)):
                raise RuntimeError(f"Unsafe tar member path blocked: {m.name}")
        tf.extractall(dest_dir)


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            target = (dest_dir / name).resolve()
            if not str(target).startswith(str(dest_root)):
                raise RuntimeError(f"Unsafe zip member path blocked: {name}")
        zf.extractall(dest_dir)


def download_file_stream(url: str, dest: Path, label: str) -> None:
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[✓] Zaten mevcut, atlanıyor: {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")
    print(f"[*] İndiriliyor ({label}): {url}", flush=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; IU-XRay-Downloader/1.0)"})
    adapter = HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504]))
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    with session.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total_bytes = int(resp.headers.get("content-length") or 0)
        downloaded = 0
        next_mark = 10 * 1024 * 1024
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_mark:
                    mb = downloaded / (1024 * 1024)
                    if total_bytes > 0:
                        pct = 100.0 * downloaded / total_bytes
                        print(f"    -> {dest.name}: {mb:.1f} / {total_bytes / (1024 * 1024):.1f} MB ({pct:.1f}%)", flush=True)
                        print(f"[PROGRESS] {int(pct)}/100 ({pct:.1f}%)", flush=True)
                    else:
                        print(f"    -> {dest.name}: {mb:.1f} MB", flush=True)
                    next_mark += 10 * 1024 * 1024

    os.replace(tmp_path, dest)
    print(f"[✓] İndirme tamamlandı: {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def parse_openi_xml_reports(reports_dir: Path) -> pd.DataFrame:
    xml_files = sorted(reports_dir.rglob("*.xml"))
    print(f"[*] {len(xml_files)} XML raporu ayrıştırılıyor...", flush=True)
    rows = []

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception:
            continue

        findings = ""
        impression = ""
        for elem in root.iter("AbstractText"):
            label = (elem.attrib.get("Label") or "").strip().upper()
            txt = "".join(elem.itertext()).strip()
            if label == "FINDINGS":
                findings = _clean_text(txt)
            elif label == "IMPRESSION":
                impression = _clean_text(txt)

        if not findings and not impression:
            continue
        if findings and impression:
            org_caption = f"{findings} {impression}".strip()
        else:
            org_caption = (findings or impression).strip()
        if len(org_caption.split()) < 3:
            continue

        study_stem = xml_path.stem
        study_id = f"CXR{study_stem}" if not study_stem.upper().startswith("CXR") else study_stem

        parent_imgs = list(root.findall(".//parentImage"))
        for idx, pimg in enumerate(parent_imgs):
            raw_id = (pimg.attrib.get("id") or "").strip()
            if not raw_id:
                continue
            img_fname = raw_id if raw_id.lower().endswith(".png") else f"{raw_id}.png"

            cap_txt = "".join(pimg.itertext()).strip().lower()
            fig_txt = (pimg.attrib.get("caption") or "").strip().lower()
            combined_meta = f"{cap_txt} {fig_txt}"
            if "lateral" in combined_meta or "side" in combined_meta or "-2001" in img_fname:
                proj = "Lateral"
            elif "frontal" in combined_meta or "pa" in combined_meta or "ap" in combined_meta or "-1001" in img_fname:
                proj = "Frontal"
            else:
                proj = "Frontal" if idx == 0 else "Lateral"

            rows.append({
                "image_id": img_fname,
                "projection": proj,
                "org_caption": org_caption,
                "findings": findings,
                "impression": impression,
                "study_id": study_id,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    print(f"[✓] Ayrıştırılan kayıt sayısı: {len(df)} (Frontal={int((df['projection']=='Frontal').sum()) if not df.empty else 0})", flush=True)
    return df


def resize_openi_pngs(png_dir: Path, df: pd.DataFrame, out_res_dir: Path, resolution: int, max_images: int = -1) -> pd.DataFrame:
    out_res_dir.mkdir(parents=True, exist_ok=True)
    png_map = {p.name: p for p in png_dir.rglob("*.png")}
    if not png_map:
        print(f"[!] Uyarı: {png_dir} içinde PNG bulunamadı.", flush=True)
        return df.iloc[0:0].copy()

    target_rows = df[df["image_id"].isin(png_map.keys())].copy().reset_index(drop=True)
    if max_images > 0:
        target_rows = target_rows.head(max_images).copy()

    total = len(target_rows)
    print(f"[*] {total} PNG görüntüsü {resolution}x{resolution} boyutuna dönüştürülüyor -> {out_res_dir}", flush=True)
    print(f"[PROGRESS] 0/{total} (0.0%)", flush=True)

    done = 0
    kept_mask = []
    for _, row in target_rows.iterrows():
        img_id = str(row["image_id"])
        dest = out_res_dir / img_id
        if dest.exists() and dest.stat().st_size > 500:
            kept_mask.append(True)
        else:
            src = png_map.get(img_id)
            if src is None:
                kept_mask.append(False)
                continue
            try:
                with Image.open(src) as im:
                    im_rgb = im.convert("RGB").resize((resolution, resolution), Image.Resampling.BILINEAR)
                    tmp = dest.with_name(dest.name + ".tmp")
                    im_rgb.save(tmp, format="PNG")
                    os.replace(tmp, dest)
                kept_mask.append(True)
            except Exception:
                kept_mask.append(False)

        done += 1
        if done % 100 == 0 or done == total:
            print(f"[PROGRESS] {done}/{total} ({100.0 * done / max(1, total):.1f}%)", flush=True)

    return target_rows[kept_mask].reset_index(drop=True)


def run_openi(out_dir: Path, resolution: int, reports_only: bool, max_images: int) -> None:
    raw_dir = out_dir / "raw"
    rep_tgz = raw_dir / "NLMCXR_reports.tgz"
    png_tgz = raw_dir / "NLMCXR_png.tgz"
    rep_dir = raw_dir / "reports"
    png_dir = raw_dir / "png"

    download_file_stream(OPENI_REPORTS_URL, rep_tgz, "NIH Open-i XML Raporları")
    if not any(rep_dir.rglob("*.xml")) if rep_dir.exists() else True:
        print(f"[*] Çıkarılıyor: {rep_tgz.name} -> {rep_dir}", flush=True)
        safe_extract_tar(rep_tgz, rep_dir)

    df = parse_openi_xml_reports(rep_dir)
    if df.empty:
        print("[X] HATA: XML raporlarından geçerli kayıt çıkarılamadı.", flush=True)
        sys.exit(1)

    if reports_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "cleaned_dataset.csv"
        df.to_csv(csv_path, index=False)
        print(f"[✓] Yalnız raporlar kaydedildi: {csv_path} ({len(df)} kayıt)", flush=True)
        print("[PROGRESS] 100/100 (100.0%)", flush=True)
        return

    download_file_stream(OPENI_PNG_URL, png_tgz, "NIH Open-i X-Ray PNG Arşivi (~1.5 GB)")
    if not any(png_dir.rglob("*.png")) if png_dir.exists() else True:
        print(f"[*] Çıkarılıyor: {png_tgz.name} -> {png_dir} (bu adım birkaç dakika sürebilir)", flush=True)
        safe_extract_tar(png_tgz, png_dir)

    res_dir = out_dir / "resized_images" / str(resolution)
    valid_df = resize_openi_pngs(png_dir, df, res_dir, resolution=resolution, max_images=max_images)
    csv_path = out_dir / "cleaned_dataset.csv"
    valid_df.to_csv(csv_path, index=False)
    print(f"[✓] IU X-Ray Open-i hazırlığı tamamlandı: {csv_path} ({len(valid_df)} geçerli görüntü)", flush=True)


def run_local_zip(zip_path_str: str, out_dir: Path) -> None:
    if not zip_path_str:
        print("[X] HATA: --source local_zip için --local_zip <dosya.zip> vermelisiniz.", flush=True)
        sys.exit(1)
    zp = Path(zip_path_str)
    if not zp.is_absolute():
        zp = BASE_DIR / zp
    if not zp.exists():
        print(f"[X] HATA: ZIP dosyası bulunamadı: {zp}", flush=True)
        sys.exit(1)

    print(f"[*] ZIP çıkarılıyor: {zp} -> {out_dir}", flush=True)
    safe_extract_zip(zp, out_dir)
    csvs = list(out_dir.rglob("cleaned_dataset.csv"))
    if csvs and csvs[0].parent != out_dir:
        src_root = csvs[0].parent
        shutil.copy2(csvs[0], out_dir / "cleaned_dataset.csv")
        img_sub = src_root / "resized_images"
        if img_sub.exists() and not (out_dir / "resized_images").exists():
            shutil.move(str(img_sub), str(out_dir / "resized_images"))
    print(f"[✓] Yerel ZIP içe aktarıldı -> {out_dir}", flush=True)
    print("[PROGRESS] 100/100 (100.0%)", flush=True)


def run_kaggle(dataset_slug: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("kaggle") is None:
        print(
            "[X] 'kaggle' CLI bulunamadı.\n"
            "    Seçenek 1 (Önerilen - Şifresiz): --source openi kullanın (NIH Open-i resmi sunucusu).\n"
            "    Seçenek 2: 'pip install kaggle' kurup ~/.kaggle/kaggle.json ekleyin.",
            flush=True,
        )
        sys.exit(1)

    cmd = ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(out_dir), "--unzip"]
    print(f"[*] Çalıştırılıyor: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(res.returncode)
    print(f"[✓] Kaggle IU X-Ray indirmesi tamamlandı -> {out_dir}", flush=True)
    print("[PROGRESS] 100/100 (100.0%)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="IU X-Ray Dataset Downloader (NIH Open-i / Local ZIP / Kaggle)")
    parser.add_argument("--source", choices=["openi", "local_zip", "kaggle"], default="openi")
    parser.add_argument("--out_dir", type=str, default="", help="Output folder (default: data/iu_xray for openi, data/kaggle_iu_xray otherwise)")
    parser.add_argument("--resolution", type=int, default=256, choices=[256, 299, 320, 512])
    parser.add_argument("--reports_only", action="store_true", help="Only download/parse Open-i XML reports")
    parser.add_argument("--local_zip", type=str, default="", help="Path to local zip archive (for --source local_zip)")
    parser.add_argument("--kaggle_dataset", type=str, default="raddar/chest-xrays-indiana-university")
    parser.add_argument("--max_images", type=int, default=-1, help="Optional limit on resized images (-1 = all)")
    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = BASE_DIR / out_dir
    else:
        out_dir = BASE_DIR / ("data/iu_xray" if args.source == "openi" else "data/kaggle_iu_xray")

    if args.source == "openi":
        run_openi(out_dir, resolution=args.resolution, reports_only=args.reports_only, max_images=args.max_images)
    elif args.source == "local_zip":
        run_local_zip(args.local_zip, out_dir)
    else:
        run_kaggle(args.kaggle_dataset, out_dir)


if __name__ == "__main__":
    main()
