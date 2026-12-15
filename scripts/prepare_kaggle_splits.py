#!/usr/bin/env python3
"""
Prepare Kaggle Cleaned IU X-Ray Dataset for Training
=====================================================
Bu betik, Kaggle'dan indirilen 'iu-chest-x-rays-cleaned' veri setini
(rapor/images/archive/cleaned_dataset.csv ve resized_images/ klasörlerini)
BLIP-RAMT model eğitimine uygun train/val/test splitlerine dönüştürür.

Kullanım:
    python scripts/prepare_kaggle_splits.py
    python scripts/prepare_kaggle_splits.py --resolution 512
    python scripts/prepare_kaggle_splits.py --resolution 256 --frontal_only
"""

import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def parse_args():
    parser = argparse.ArgumentParser(description="Kaggle IU X-Ray Cleaned Verisini Eğitime Hazırlama")
    parser.add_argument(
        "--csv_path",
        type=str,
        default="data/kaggle_iu_xray/cleaned_dataset.csv",
        help="Kaggle cleaned_dataset.csv dosya yolu"
    )
    parser.add_argument(
        "--images_base",
        type=str,
        default="data/kaggle_iu_xray/resized_images",
        help="Boyutlandırılmış görsellerin bulunduğu ana klasör"
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="512",
        choices=["256", "299", "320", "512"],
        help="Kullanılacak görüntü çözünürlüğü (varsayılan: 512)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/splits_kaggle",
        help="Çıktı split dosyalarının kaydedileceği klasör"
    )
    parser.add_argument(
        "--frontal_only",
        action="store_true",
        help="Yalnızca Frontal (ön) görüntüleri kullan (Lateral'leri hariç tut)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Rastgele bölme tohumu (seed)"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    csv_path = PROJECT_ROOT / args.csv_path
    images_dir = PROJECT_ROOT / args.images_base / args.resolution
    out_dir = PROJECT_ROOT / args.output_dir

    print("=" * 65)
    print("🩺  KAGGLE IU X-RAY VERİ SETİ EĞİTİME HAZIRLANIYOR")
    print("=" * 65)
    print(f"📄 Kaynak CSV          : {csv_path}")
    print(f"🖼️ Görüntü Klasörü     : {images_dir} ({args.resolution}x{args.resolution})")
    print(f"📁 Çıktı Dizini        : {out_dir}")
    print(f"🔍 Yalnızca Frontal    : {args.frontal_only}")
    print("=" * 65)

    if not csv_path.exists():
        print(f"[X] HATA: CSV dosyası bulunamadı: {csv_path}")
        sys.exit(1)

    if not images_dir.exists():
        print(f"[X] HATA: Görüntü klasörü bulunamadı: {images_dir}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"[*] Toplam ham kayıt sayısı: {len(df)}")

    # Filtreleme (opsiyonel Frontal)
    if args.frontal_only:
        df = df[df["projection"].str.lower() == "frontal"].copy()
        print(f"[*] Frontal filtrelemesi sonrası kayıt sayısı: {len(df)}")

    # Study ID çıkarımı (örn. CXR3468_IM-1684-0001-0001.png -> CXR3468)
    df["study_id"] = df["image_id"].apply(lambda x: str(x).split("_")[0])

    # Görüntü dosya yollarını ve varlığını doğrula
    df["image_path"] = df["image_id"].apply(lambda img_name: str(images_dir / img_name))
    valid_mask = df["image_path"].apply(lambda p: Path(p).exists())
    df = df[valid_mask].copy()
    print(f"[*] Disk üzerinde doğrulanan geçerli görsel sayısı: {len(df)}")

    # Metin alanlarını standartlaştır
    df["target_report"] = df["org_caption"].astype(str).str.strip()
    df["processed_target_report"] = df["target_report"]

    # Findings ve Impression ayrımı (metin son cümlesini impression kabul et)
    def split_findings_impression(text):
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        if len(sentences) > 1:
            findings = ". ".join(sentences[:-1]) + "."
            impression = sentences[-1] + "."
        else:
            findings = text
            impression = text
        return findings, impression

    fi_tuples = df["target_report"].apply(split_findings_impression)
    df["findings"] = [t[0] for t in fi_tuples]
    df["impression"] = [t[1] for t in fi_tuples]

    # Hasta bazında (Study-Level) sızıntısız bölme (Train: %70, Val: %15, Test: %15)
    unique_studies = df["study_id"].unique()
    np.random.seed(args.seed)
    shuffled_studies = np.random.permutation(unique_studies)

    n_train = int(len(shuffled_studies) * 0.70)
    n_val = int(len(shuffled_studies) * 0.15)

    train_studies = set(shuffled_studies[:n_train])
    val_studies = set(shuffled_studies[n_train:n_train + n_val])
    test_studies = set(shuffled_studies[n_train + n_val:])

    train_df = df[df["study_id"].isin(train_studies)].reset_index(drop=True)
    val_df = df[df["study_id"].isin(val_studies)].reset_index(drop=True)
    test_df = df[df["study_id"].isin(test_studies)].reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    print("\n" + "=" * 65)
    print("✅  BÖLME İŞLEMİ BAŞARIYLA TAMAMLANDI!")
    print("=" * 65)
    print(f"🏋️  Train      : {len(train_studies):5d} vaka (study) | {len(train_df):5d} görüntü -> {out_dir / 'train.csv'}")
    print(f"⚖️  Validation : {len(val_studies):5d} vaka (study) | {len(val_df):5d} görüntü -> {out_dir / 'val.csv'}")
    print(f"🧪  Test       : {len(test_studies):5d} vaka (study) | {len(test_df):5d} görüntü -> {out_dir / 'test.csv'}")
    print("=" * 65)
    print("\n📌 Eğitim Komutları:")
    print("1. BLIP-RAMT + GHFE Şampiyon Model Eğitimi:")
    print(f"   python vlm_pipeline/train_blip_ramt.py --splits_dir {args.output_dir} --use_ghfe --output_dir checkpoints/blip_ghfe_ramt_kaggle --epochs 10 --batch_size 4")
    print("\n2. Standalone BLIP Eğitimi:")
    print(f"   python vlm_pipeline/train_blip.py --splits_dir {args.output_dir} --output_dir checkpoints/blip_kaggle --epochs 10 --batch_size 4")
    print("=" * 65)

if __name__ == "__main__":
    main()
