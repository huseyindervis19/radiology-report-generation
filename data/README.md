# Veri Setleri ve Hazırlama Rehberi (`data/`)

PhysioNet **MIMIC-CXR** veri kullanım sözleşmesi (Data Use Agreement) ve yüksek dosya boyutu nedeniyle ham radyografi görüntüleri, rapor metinleri ve CSV split dosyaları GitHub deposuna **dahil edilmez** (`.gitignore` ile hariç tutulmuştur).

Bu proje sistemde **iki göğüs radyografisi veri setini** desteklemektedir:
1. **MIMIC-CXR-JPG (v2.1.0) + CheXpert 14-Etiket Şeması** *(Ana deney veri seti — PhysioNet hesabı gerektirir)*
2. **IU X-Ray (Indiana University Chest X-Ray)** *(Ek deney / hızlı test veri seti — şifresiz NIH Open-i veya Kaggle üzerinden)*

> **Not — CheXpert Nedir?**  
> Bu projedeki **"CheXpert"** ayrı bir görsel veri seti değildir; **14 torasik hastalık/gözlem etiket standardıdır** (`mimic-cxr-2.0.0-chexpert.csv.gz` içindeki resmi etiketler ve `ViT-GHFE` 14-düğümlü bilgi grafı şeması).

---

## Beklenen Yerel Klasör Yapısı

```text
data/
├── README.md
├── mimic/
│   ├── mimic-cxr-2.0.0-metadata.csv.gz
│   ├── mimic-cxr-2.0.0-chexpert.csv.gz     # Resmi 14 CheXpert etiketi
│   ├── mimic-cxr-2.0.0-split.csv.gz
│   ├── mimic-cxr-reports.zip
│   └── resized_images/256/*.jpg            # 256x256 ön-açı (AP/PA) görseller
├── splits_mimic_sci/
│   ├── train.csv / val.csv / test.csv      # 7.091 / 1.986 / 1.004 (0 hasta sızıntısı)
│   ├── split_summary.json
│   └── empirical_disease_graph.pt          # Eğitim raporlarından empirik KG
├── iu_xray/                                # Open-i indirme klasörü (isteğe bağlı)
├── kaggle_iu_xray/                         # Kaggle / yerel ZIP IU X-Ray klasörü
└── splits_iu_sci/
    ├── train.csv / val.csv / test.csv      # 2.312 / 500 / 486 (0 çalışma sızıntısı)
    ├── split_summary.json
    └── empirical_disease_graph.pt
```

---

## Yöntem 1 — Grafik Arayüz Üzerinden Kurulum (Önerilen)

```bash
python launch_gui.py
```

Açılan **1) Veri Setleri & İndirme** sekmesinden:
- **Sol Panel (MIMIC-CXR):** PhysioNet kullanıcı adı ve şifrenizi girip sırasıyla **Metadata & Raporları İndir** → **10K Frontal Görseli İndir** → **Sızıntısız Split & Bilgi Grafı Hazırla** butonlarına basın. *(İsterseniz resmi MIMIC doğrulama/test ayrımı için "Resmi Val/Test İndir" seçeneğini de kullanabilirsiniz.)*
- **Sağ Panel (IU X-Ray):** Kaynak seçip (**NIH Open-i Şifresiz**, **Kaggle CLI** veya **Yerel ZIP**) tek tıkla indirin ve **IU X-Ray Split & Graf Hazırla** butonuna basın.

---

## Yöntem 2 — Komut Satırı (CLI) ile Kurulum

### 1. MIMIC-CXR-JPG (v2.1.0) + CheXpert Etiketleri
```bash
export PHYSIONET_USER="<kullanici_adiniz>"
export PHYSIONET_PASSWORD="<sifreniz>"

# 1) Metadata, CheXpert etiketleri, resmi split ve rapor zip'ini indir
python scripts/download_mimic_metadata.py --user "$PHYSIONET_USER"

# 2) 10.000 ön-açı (AP/PA) görüntüyü 256x256 olarak indir
python scripts/download_mimic_10k_images.py --user "$PHYSIONET_USER" --total_images 10000 --workers 10

# (İsteğe bağlı) Resmi MIMIC val/test görüntülerini de indir
python scripts/download_official_mimic_val_test.py --user "$PHYSIONET_USER" --workers 12

# 3) Hasta bazlı sıfır-sızıntılı (patient-grouped) split ve empirik bilgi grafını oluştur
python scripts/prepare_sci_splits.py --output_dir data/splits_mimic_sci --split_mode patient
```

### 2. IU X-Ray (Indiana University Chest X-Ray)
Şifresiz **NIH Open-i**, **Kaggle CLI** veya **yerel `.zip`** seçeneklerinden birini kullanabilirsiniz:

```bash
# Seçenek A — NIH Open-i (Şifre / hesap gerektirmez, varsayılan)
python scripts/download_iu_xray.py --source openi --resolution 256

# Seçenek B — Kaggle CLI (raddar/chest-xrays-indiana-university)
python scripts/download_iu_xray.py --source kaggle

# Seçenek C — İndirilmiş yerel ZIP arşivinden çıkar
python scripts/download_iu_xray.py --source local_zip --local_zip /path/to/archive.zip

# Split ve empirik bilgi grafını oluştur (data/iu_xray veya data/kaggle_iu_xray otomatik algılanır)
python scripts/prepare_iu_sci_splits.py --output_dir data/splits_iu_sci
```
