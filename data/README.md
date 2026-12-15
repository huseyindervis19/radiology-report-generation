# Veri Setleri ve Hazırlama Rehberi (`data/`)

PhysioNet **MIMIC-CXR** veri kullanım sözleşmesi (Data Use Agreement) ve yüksek dosya boyutu nedeniyle ham görüntüler, radyoloji raporları ve CSV split dosyaları GitHub deposuna **dahil edilmez** (`.gitignore` ile hariç tutulmuştur).

---

## Beklenen Yerel Klasör Yapısı

```text
data/
├── mimic/
│   ├── mimic-cxr-2.0.0-metadata.csv.gz
│   ├── mimic-cxr-2.0.0-chexpert.csv.gz
│   ├── mimic-cxr-2.0.0-split.csv.gz
│   ├── mimic-cxr-reports.zip
│   └── resized_images/256/*.jpg
├── splits_mimic_sci/
│   ├── train.csv / val.csv / test.csv
│   ├── split_summary.json
│   └── empirical_disease_graph.pt
├── kaggle_iu_xray/                  # (İsteğe bağlı) IU X-Ray
└── splits_iu_sci/                   # (İsteğe bağlı) IU X-Ray splitleri
```

---

## Kurulum Sonrası Veri İndirme ve Hazırlama

### Yöntem 1 — Grafik Arayüz (Önerilen)
```bash
python launch_gui.py
```
1. **1) Veri Setleri & İndirme** sekmesini açın.
2. PhysioNet kullanıcı adı ve şifrenizle **Metadata & Raporları İndir** → **10K Frontal Görseli İndir** butonlarını çalıştırın.
3. **Sızıntısız Split & Bilgi Grafı Hazırla** butonuna tıklayarak `data/splits_mimic_sci/` dosyalarını ve empirik grafı (`empirical_disease_graph.pt`) üretin.

### Yöntem 2 — Komut Satırı (CLI)
```bash
export PHYSIONET_USER="<kullanici_adiniz>"
export PHYSIONET_PASSWORD="<sifreniz>"

python scripts/download_mimic_metadata.py --user "$PHYSIONET_USER"
python scripts/download_mimic_10k_images.py --user "$PHYSIONET_USER" --total_images 10000 --workers 10
python scripts/prepare_sci_splits.py --output_dir data/splits_mimic_sci
```

> *(İsteğe bağlı)* IU X-Ray için PhysioNet hesabı gerekmez:
> ```bash
> python scripts/download_iu_xray.py
> python scripts/prepare_iu_sci_splits.py --output_dir data/splits_iu_sci
> ```
