# 🫁 RAMT: AI-Powered Radiology Report Generation

Radyolojik görüntülerden (özellikle Göğüs Röntgeni / Chest X-Ray) derin öğrenme ve Multimodal Vision-Language modelleri kullanarak otomatik tıbbi rapor (**Findings** ve **Impression**) üreten yapay zeka sistemi.

---

## 📌 Özellikler ve Mimari

- **Veri Seti:** Indiana University Chest X-Ray Collection (**IU X-Ray / Open-i**)
  - 7,470 göğüs röntgeni (PA / AP / Lateral)
  - 3,955 klinik vaka raporu (Indication, Findings, Impression, Comparison)
- **Model:** Multimodal Vision-Language Mimarisi (Vision Transformer + Causal Language Decoder / BLIP)
- **Donanım Hızlandırma:** Apple Silicon Metal Performance Shaders (**MPS**) ve NVIDIA CUDA otomatik algılama ve destekleme.
- **Değerlendirme:** Tıbbi metin üretiminde standart NLG metrikleri (**BLEU-1..4**, **ROUGE-1/2/L**).
- **Arayüz:** Yeni gelen röntgenler üzerinde anında rapor üreten modern **Gradio Web Arayüzü**.

---

## 📂 Proje Dizin Yapısı

```
ramt-medical-report-generation/
├── data/
│   ├── raw/                      # İndirilen tgz arşivleri ve ham görüntüler/raporlar
│   │   ├── reports/ecgen-radiology/*.xml
│   │   └── images/*.png
│   └── processed/                # Ayrıştırılmış ve temizlenmiş eğitim tabloları
│       ├── dataset_all.csv
│       ├── train.csv             # %70 eğitim seti (hasta bazlı bölünmüş)
│       ├── val.csv               # %10 doğrulama seti
│       ├── test.csv              # %20 test seti
│       └── summary.json
├── src/
│   ├── data/
│   │   ├── download_iu_xray.py   # NIH sunucularından veri setini indiren script
│   │   ├── preprocess.py         # XML ayrıştırma ve veri seti bölme pipeline'ı
│   │   └── dataset.py            # PyTorch Dataset ve DataLoader
│   ├── models/
│   │   └── report_generator.py   # Vision-Language model sarmalayıcısı
│   ├── training/
│   │   ├── metrics.py            # BLEU ve ROUGE değerlendirme metrikleri
│   │   └── train.py              # MPS/GPU destekli model eğitim scripti
│   ├── inference/
│   │   └── predict.py            # Tek bir röntgenden terminalde rapor üreten script
│   └── app.py                    # İnteraktif Web UI (Gradio)
├── checkpoints/                  # Eğitilen model ağırlıkları
├── requirements.txt
└── README.md
```

---

## 🚀 Hızlı Başlangıç

### 1. Kurulum ve Ortam Hazırlığı

Python 3.12 ile sanal ortamı oluşturun ve bağımlılıkları yükleyin:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Veri Setini İndirme ve Hazırlama

NIH Open-i sunucularından IU X-Ray verilerini indirip otomatik ayıklayın:

```bash
python src/data/download_iu_xray.py
```

XML raporları parse edip temiz eğitim tablolarına (`train.csv`, `val.csv`, `test.csv`) dönüştürün:

```bash
python src/data/preprocess.py
```

### 3. Model Eğitimi (Training)

Apple M2 Pro (MPS) veya GPU üzerinde modeli eğitmek için:

```bash
python src/training/train.py \
  --epochs 5 \
  --batch_size 8 \
  --lr 5e-5 \
  --target_column full_report \
  --save_dir checkpoints/best_model
```

### 4. Tek Bir Görüntü Üzerinde Rapor Üretimi (Inference)

Herhangi bir yeni göğüs röntgeni verildiğinde terminal üzerinden anında rapor üretmek için:

```bash
python src/inference/predict.py --image path/to/sample_xray.png
```

### 5. Web Arayüzünü Başlatma (Gradio UI)

Doktorlar ve araştırmacılar için sürükle-bırak destekli görsel web arayüzünü çalıştırmak için:

```bash
python src/app.py
```

Tarayıcınızda `http://127.0.0.1:7860` adresine giderek istediğiniz röntgeni yükleyip tek tıkla otomatik rapor oluşturabilirsiniz.

---

## 📊 Metrikler ve Değerlendirme

Model eğitimi sırasında ve test aşamasında standart doğal dil üretimi (NLG) metrikleri hesaplanır:
- **BLEU-1, BLEU-2, BLEU-3, BLEU-4:** N-gram eşleşme doğruluğu
- **ROUGE-L:** En uzun ortak alt dizi (özet ve çıkarım kalitesi)

---

## 📜 Lisans & Kaynakça

- IU X-Ray Veri Seti: National Library of Medicine (NLM / NIH Open-I).
- Bu proje açık kaynaklı araştırma ve eğitim amaçlı geliştirilmiştir.
