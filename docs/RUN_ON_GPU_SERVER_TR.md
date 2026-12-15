# GPU Sunucusunda / Hocanın Bilgisayarında Çalıştırma Rehberi (SCI/SCIE Deney Paketi)

Bu rehber, danışmanın istediği **tüm ablasyon, etiket oranı (%10 / %25 / %50 / %100), bilgi grafı yapısı ve klinik hata analizi deneylerini** güçlü bir CUDA GPU makinesinde tek komutla ve sıfır hata ile çalıştırman için hazırlanmıştır.

---

## 1. Hangi Klasörleri Kopyalamalıyım? (Hızlı Transfer ~400 MB)

Projedeki eski ağırlık klasörlerini (`checkpoints/` ~15 GB) ve Mac sanal ortamını (`.venv/`) **kopyalamana gerek yok**. Sadece şunları aktar:

* `vlm_pipeline/` *(Tüm güncellenmiş model & eğitim kodları)*
* `scripts/` *(Split, değerlendirme, tablo toplama ve toplu eğitim betikleri)*
* `gui/`, `launch_gui.py` ve `launch_gui.bat` *(PyQt6 Gerçek Zamanlı Kontrol Paneli — Windows'ta çift tıkla)*
* `data/mimic/` *(Yaklaşık 390 MB: 10.082 adet 256×256 JPG + metadata/split/chexpert/reports.zip)*
* `data/splits_mimic_sci/` *(Hasta sızıntısız, göreli yollu CSV'ler + temiz empirik graf)*
* *(Opsiyonel — İkinci Veri Seti için)* `data/kaggle_iu_xray/` ve `data/splits_iu_sci/` *(veya doğrudan GUI Tab 1'den NIH Open-i üzerinden şifresiz indirin)*
* `requirements_sci.txt`

Örnek arşivleme komutu (Mac'te proje kök klasöründen çalıştır):
```bash
tar --exclude='.venv' --exclude='checkpoints' --exclude='checkpoints_*' --exclude='outputs/sci_experiments*' -czvf ramt_sci_pack.tar.gz vlm_pipeline scripts gui launch_gui.py launch_gui.bat data/mimic data/splits_mimic_sci requirements_sci.txt docs/RUN_ON_GPU_SERVER_TR.md
```

---

## 2. Hocanın Bilgisayarında Ortam Kurulumu

### Linux / CUDA GPU Sunucusu (veya WSL2)
```bash
tar -xzvf ramt_sci_pack.tar.gz
cd ramt-medical-report-generation

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Önce sistemdeki CUDA sürümüne uygun PyTorch (ör. CUDA 12.1 / 12.4) kur:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements_sci.txt

# GPU kontrolü:
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

### Windows (PowerShell / CMD + NVIDIA CUDA GPU)
```powershell
tar -xzvf ramt_sci_pack.tar.gz
cd ramt-medical-report-generation

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Windows'ta CUDA destekli PyTorch kurulumu şarttır:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements_sci.txt

# GPU doğrulama:
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# Paneli başlat (veya dosya gezgininden launch_gui.bat dosyasına çift tıklayın):
python launch_gui.py
```

> **HuggingFace İndirme Notu:** İlk eğitim başlarken `Salesforce/blip-image-captioning-base` (~990 MB) otomatik indirilir. İnternet erişimi varsa ek işlem gerekmez.

---

## 3. Her İki Veri Setini İndirme & Hazırlama (MIMIC-CXR ve IU X-Ray)

Yeni kontrol merkezinin **Sekme 1 (`1. Veri İndirme & Hazırlama`)** ekranından her iki veri setini tek tuşla indirebilir, sızıntısız split ve temiz empirik bilgi grafı üretebilirsiniz; dilerseniz komut satırından da çalıştırabilirsiniz:

### A. MIMIC-CXR-JPG (PhysioNet v2.1.0)
* **Metadata & Raporlar:** `python scripts/download_mimic_metadata.py --user KULLANICI_ADIN` *(PhysioNet kimliği ister; GUI'de şifre maskeli alanından güvenli ENV ile aktarılır)*
* **10.000 Frontal Görsel:** `python scripts/download_mimic_10k_images.py --user KULLANICI_ADIN --total_images 10000`
* **(Opsiyonel — RAMT Madde 4) Resmi `validate` + `test`:** `python scripts/download_official_mimic_val_test.py --user KULLANICI_ADIN`
* **Hasta Bazlı Split & Graf Oluşturma:**
  ```bash
  python scripts/prepare_sci_splits.py --split_mode patient --output_dir data/splits_mimic_sci
  # veya resmi split:
  python scripts/prepare_sci_splits.py --split_mode official --output_dir data/splits_mimic_official
  ```

### B. IU X-Ray (Indiana University Chest X-Ray)
* **Şifresiz Resmi İndirme (NIH Open-i — API anahtarı gerekmez):**
  ```bash
  python scripts/download_iu_xray.py --source openi --resolution 256
  ```
* *(Alternatif: elinizde Kaggle arşivi varsa `python scripts/download_iu_xray.py --source local_zip --local_zip dosya.zip` veya `data/kaggle_iu_xray/` doğrudan kullanılır)*
* **Vaka Bazlı (`study_id`) Sızıntısız Split & Empirik Graf Oluşturma:**
  ```bash
  python scripts/prepare_iu_sci_splits.py --source auto --resolution 256 --view_mode frontal --output_dir data/splits_iu_sci
  ```
  *Not:* GUI'de **"✓ Aktif Veri Seti Yap (IU X-Ray)"** butonuna bastığınızda eğitim/test/grafik çıktıları otomatik olarak `checkpoints_sci_iu/` ve `outputs/sci_experiments_iu/` klasörlerine ayrılır (MIMIC çıktılarıyla karışmaz).

---

## 4. Adım Adım Deneyleri Çalıştırma

### Seçenek 0 — PyQt6 Gerçek Zamanlı Masaüstü Paneli ile Yönetme (Önerilen)
Hocanın bilgisayarında ekran (masaüstü) varsa her şeyi tek pencereden canlı takip edebilirsin (Windows'ta `launch_gui.bat`'a çift tıklayabilir veya terminalde şunu çalıştırabilirsin):
```bash
python launch_gui.py
```
* **Sekme 1 (Veri İndirme & Hazırlama):** MIMIC-CXR (PhysioNet metadata/görüntü/resmi val-test) ve IU X-Ray (NIH Open-i şifresiz indirme, yerel Kaggle veya ZIP) indirme, canlı durum takibi, sızıntısız split + empirik bilgi grafı üretimi ve aktif veri seti seçimi.
* **Sekme 2 (Deney Kuyruğu & Eğitim):** Veri setini seç (`MIMIC-CXR` / `IU X-Ray`), **Etiket Oranı (%)** ayarını ister toplu (`Ablasyon & Bilgi Grafı` / `Tüm 16 Deney`), ister tablodaki **Etiket** sütunundan her satır için ayrı ayrı değiştir (`%5`–`%100`), 16 deneyin tamamını veya grup hazır seçimlerini (`Sadece Pilot`, `Madde 2 Ablasyon`, `Madde 3 Etiket Oranları`, `Madde 8 Bilgi Grafı`) işaretleyip başlat.
* **Sekme 3 (Gerçek Zamanlı İzleme):** Anlık GPU/VRAM kullanımı, canlı adım/epoch kayıp ve doğrulama eğrileri, canlı terminal akışı.
* **Sekme 4 (Tablolar & 8 Grafik):** Tüm Markdown tabloları, 300 DPI özet makale grafikleri ve her test görüntüsü için üretilen **Vaka Graf Kartları (`case_cards/<deney>/`)** tek galeriden incelenir.
* **Sekme 5 (Canlı Röntgen Çıkarım):** Test setinden veya diskten röntgen seçip 14-hastalık olasılıkları + 3 rapor modunu canlı üret, **"💾 Vaka Graf Kartı Kaydet (PNG)"** ile tek tuşta 3 panelli kartı diske kaydet.

### Adım A — 2 Dakikalık Sistem Kontrolü (Smoke Test)
Her şeyin GPU'da sorunsuz çalıştığını 2 dakikada doğrula:
```bash
chmod +x scripts/run_sci_experiments.sh
bash scripts/run_sci_experiments.sh --smoke_test
rm -rf checkpoints_sci_smoke outputs/sci_smoke
```

### Adım B — Önce Pilot Modeli Doğrula (Tavsiye Edilen)
Ana modelin (`abl5_full_pathloss`) şablonsuz saf nöral çıktılarının düzgün çalıştığını tüm deneyleri beklemeden gör:
```bash
bash scripts/run_sci_experiments.sh --only_pilot --epochs 6
# Resmi MIMIC-CXR split indirdiysen sonuna: --splits_dir data/splits_mimic_official ekle!
```
Bittiğinde `outputs/sci_experiments/abl5_full_pathloss_eval.json` ve `abl5_full_pathloss_samples.jsonl` içine bakabilirsin.

### Adım C — Tüm 16 Eşsiz Deneyi Tek Komutla Çalıştır (Kaldığı Yerden Devam Eder!)
Betik **resume-safe**'tir: yarıda kesilse bile aynı komutu tekrar çalıştırdığında bitmiş deneyleri `[SKIP]` ile atlar, kalan yerden devam eder (`abl5_full_pathloss` pilotunu yaptıysan onu tekrar eğitmez; ayrıca `%25` yarı-denetimli ana model olduğu için hem Madde 2, hem Madde 3, hem Madde 8'de ortak kullanılır).

```bash
# Arka planda (bağlantı kopsa bile durmaz):
nohup bash scripts/run_sci_experiments.sh --epochs 6 > sci_master.log 2>&1 &

# Resmi split kullandıysan:
nohup bash scripts/run_sci_experiments.sh --splits_dir data/splits_mimic_official --epochs 6 > sci_master.log 2>&1 &

# Canlı takip:
tail -f sci_master.log
```

*(Tek bir RTX 3090 / 4090 / A100 üzerinde 16 eşsiz deneyin tamamı + test değerlendirmesi ortalama **2.5 – 5 saat** içinde biter.)*

---

## 5. Otomatik Kaydedilen Dosyalar ve Bittiğinde Geri Alacağın Çıktılar

Eğitim ve değerlendirme sırasında **her şey otomatik olarak yerel diske kaydedilir**:
* **Model Ağırlıkları & Eğitim Logları:** Her deney kendi klasöründe (`checkpoints_sci/<deney>/best_teacher/` ve `best_student/`, `history.csv`, `steps.csv`, `run_config.json`, `ghfe_config.json`) ve canlı terminal logları (`logs_sci/<deney>_train.log`, `<deney>_eval.log`) olarak saklanır. Yarıda kesilse bile kaldığı deneyden devam eder.
* **Sayısal Sonuçlar ve Vaka Çıktıları (`outputs/sci_experiments/`):**
  * **`SCI_ALL_TABLES.md`, `*.csv`, `*.tex`:** Tüm 5 tablonun (Madde 2, 3, 5, 7, 8 ve 14-sınıf sınıflandırma) Markdown, CSV ve LaTeX özetleri (her sütunda en iyi **kalın**, ikinci <u>altı çizili</u>).
  * **`*_eval.json`, `*_samples.jsonl`, `*_mlc_probs.npz`:** Ayrıntılı metrikler, vaka bazlı raporlar, klinik hata oranları ve ham 14-sınıf olasılıkları.
* **Otomatik Üretilen 300 DPI Makale Grafikleri (`outputs/sci_experiments/plots/`):** Tüm deneyler biter bitmez otomatik oluşturulur:
  1. `01_training_convergence.png` — Eğitim/doğrulama kayıp ve metrik eğrileri
  2. `02_ablation_comparison.png` — 6'lı bileşen ablasyonu grafiği (Madde 2)
  3. `03_label_fraction_curve.png` — %10 / %25 / %50 / %100 denetimli vs. yarı-denetimli eğrileri (Madde 3)
  4. `04_knowledge_graph_ablation.png` — 4'lü bilgi grafı yapısı karşılaştırması (Madde 8)
  5. `05_generation_modes_and_errors.png` — Şablon / Doğrudan Nöral / Anatomik Düzenleme ve klinik hata oranları (Madde 5 & 7)
  6. `06_multilabel_classification_sci.png` — 14-sınıf ROC, Precision–Recall, ısı haritası ve uzun-kuyruk analizi
  7. `07_knowledge_graph_structure_sci.png` — 14-düğümlü klinik ontoloji grafı ve temiz hibrit komşuluk matrisi
  8. `08_qualitative_cases_sci.png` — Test vakalarında GT vs. Doğrudan BLIP vs. Düzenlenmiş çıktı karşılaştırması
* **Her Test Görüntüsü İçin Otomatik Bireysel Graf Kartı (`outputs/sci_experiments/case_cards/<deney>/`):**
  * ViT-GHFE içeren her deney değerlendirilirken **her test röntgeni için ayrı PNG** (`0001_<study_id>.png` vb. — Orijinal Röntgen + Uzamsal Graf Dikkati Isı Haritası + Aktif Alt-Graf + P/R/F1) ve `index.json` otomatik kaydedilir (`*_samples.jsonl` içine `case_card_path` eklenir).
  * Komut satırı bayrakları: `--case_cards_dpi 150` *(veya 300)*, `--max_case_cards <N>` *(sınırlamak için)*, `--no_case_cards` *(devre dışı bırakmak için)*.
* **Her Model İçin Otomatik 6 Panelli Eval Panosu (`eval_dashboards/`):**
  * Her değerlendirme bitiminde `<çıkış_klasörü>/eval_dashboards/<ad>_eval_dashboard.png` (3 mod karşılaştırması, alt grup başarımı, klinik hata oranları, 14-sınıf AUROC/F1, ROC eğrileri, uzunluk dağılımı) ve `<ad>_eval_summary.md` (en iyi / en zorlu 3'er vaka özeti dahil) otomatik oluşturulur ve **Sekme 4 (`Tablolar & Grafikler`)** içinden seçilip incelenebilir.
* İstersen sadece en iyi nihai checkpoint'i (`checkpoints_sci/abl5_full_pathloss/best_teacher/`) de saklayabilirsin.

---

## 6. Tüm 16 Eşsiz Kombinasyon İçin Tekil Kopyala-Yapıştır Komutları

Toplu betik (`run_sci_experiments.sh`) yerine belirli bir modeli tek başına çalıştırmak veya GPU'lara paylaştırmak istersen aşağıdaki komutları doğrudan kullanabilirsin *(16–24 GB VRAM için `--batch_size 16 --grad_accum 1 --amp`, 11–12 GB için `--batch_size 8 --grad_accum 2 --amp` yaz)*.

### Özet Kombinasyon Matrisi (16 Eşsiz Eğitim — RAMT %25/%75 Protokolü)

| No | Deney Adı | Graf (`ViT-GHFE`) | Öğrenme Tipi (`RAMT`) | Etiket Oranı | Patoloji Kaybı | Karşıladığı Madde |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `abl1_blip_base` | ❌ Grafsız | Tam Denetimli | %25 | 1.0x | Madde 2 |
| 2 | `abl2_blip_ramt` | ❌ Grafsız | Yarı-Denetimli | %25 | 1.0x | Madde 2 |
| 3 | `abl3_blip_ghfe` | ✅ Hibrit Graf | Tam Denetimli | %25 | 1.0x | Madde 2 |
| 4 | `abl4_blip_ramt_ghfe` | ✅ Hibrit Graf | Yarı-Denetimli | %25 | 1.0x | Madde 2 |
| 5 | `abl5_full_pathloss` | ✅ Hibrit Graf | Yarı-Denetimli | **%25** | **2.0x** | **Ana Model** *(Madde 2, 3 [%25 Yarı-Denetimli], 5, 7, 8 [Hibrit KG])* |
| 6 | `frac10_sup` | ✅ Hibrit Graf | Yalnızca Denetimli | %10 | 2.0x | Madde 3 |
| 7 | `frac10_semi` | ✅ Hibrit Graf | Yarı-Denetimli | %10 | 2.0x | Madde 3 |
| 8 | `frac25_sup` | ✅ Hibrit Graf | Yalnızca Denetimli | %25 | 2.0x | Madde 3 & 4 |
| 9 | `frac50_sup` | ✅ Hibrit Graf | Yalnızca Denetimli | %50 | 2.0x | Madde 3 |
| 10 | `frac50_semi` | ✅ Hibrit Graf | Yarı-Denetimli | %50 | 2.0x | Madde 3 |
| 11 | `full100_blip_base` | ❌ Grafsız | Tam Denetimli | %100 | 1.0x | Tam Denetimli Grafsız Üst Sınır |
| 12 | `frac100_sup` | ✅ Hibrit Graf | Tam Denetimli | %100 | 2.0x | Madde 3 |
| 13 | `frac100_semi` | ✅ Hibrit Graf | Mean-Teacher | %100 | 2.0x | Madde 3 |
| 14 | `kg_none` | ❌ Yalnız Semantik | Yarı-Denetimli | %25 | 2.0x | Madde 8 |
| 15 | `kg_prior` | Yalnız Klinik Öncül | Yarı-Denetimli | %25 | 2.0x | Madde 8 |
| 16 | `kg_empirical` | Yalnız Empirik Graf | Yarı-Denetimli | %25 | 2.0x | Madde 8 |

### A. Bileşen Ablasyonu (Madde 2 — %25 Etiketli RAMT Protokolü)

```bash
# 1) BLIP Temel Model (Grafsız, Yalnızca Denetimli %25)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/abl1_blip_base --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 0.25 --consistency_weight 0.0 --mlc_weight 0.0 --pathology_token_boost 1.0

# 2) BLIP + RAMT (Grafsız, Yarı-Denetimli %25/%75)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/abl2_blip_ramt --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.25 --consistency_weight 1.0 --mlc_weight 0.0 --pathology_token_boost 1.0

# 3) BLIP + ViT-GHFE (Hibrit Graflı, Yalnızca Denetimli %25)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/abl3_blip_ghfe --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 1.0

# 4) BLIP + RAMT + ViT-GHFE (Hibrit Graflı, Yarı-Denetimli %25/%75)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/abl4_blip_ramt_ghfe --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 1.0

# 5) BLIP + RAMT + ViT-GHFE + Patoloji Ağırlıklı Kayıp (Ana Önerilen Model — %25 Etiketli, 2.0x Boost)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/abl5_full_pathloss --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
```

### B. Etiketli Veri Oranları & Tam Denetimli vs. Yarı-Denetimli (Madde 3)

```bash
# %10 Etiketli (Denetimli vs Yarı-Denetimli)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac10_sup  --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 0.10 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac10_semi --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.10 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

# %25 Etiketli — RAMT Makalesi Protokolü (Denetimli burada eğitilir; Yarı-Denetimli ise yukarıdaki abl5_full_pathloss modelidir)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac25_sup  --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0

# %50 Etiketli (Denetimli vs Yarı-Denetimli)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac50_sup  --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 0.50 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac50_semi --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.50 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

# %100 Etiketli (Grafsız Tam Denetimli BLIP + Graflı Tam Denetimli + Mean-Teacher)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/full100_blip_base --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 1.00 --consistency_weight 0.0 --mlc_weight 0.0 --pathology_token_boost 1.0
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac100_sup       --epochs 6 --batch_size 8 --grad_accum 2 --amp --supervised_only --labeled_fraction 1.00 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/frac100_semi      --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 1.00 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
```

### C. Bilgi Grafı Yapıları Ablasyonu (Madde 8 — %25 Etiketli RAMT Protokolü)

```bash
# 1) Bilgi Grafı Olmadan (Yalnızca 14-Sınıf Anlamsal Dal)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/kg_none --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.25 --use_ghfe --graph_mode none --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

# 2) Yalnızca Klinik Öncül Grafı (21 Kenar)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/kg_prior --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.25 --use_ghfe --graph_mode prior --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

# 3) Yalnızca Veri Temelli Eş-Oluşum Grafı (Negation-Free Empirik Graf)
python -u vlm_pipeline/train_blip_ramt.py --splits_dir data/splits_mimic_sci --output_dir checkpoints_sci/kg_empirical --epochs 6 --batch_size 8 --grad_accum 2 --amp --labeled_fraction 0.25 --use_ghfe --graph_mode empirical --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

# 4) Hibrit Bilgi Grafı (0.6 Klinik + 0.4 Empirik) -> Yukarıdaki abl5_full_pathloss ile aynıdır
```

### D. Test Değerlendirmesi (3 Çıktı Modu + Klinik Hata Analizi + 14-Sınıf Sınıflandırma) ve Tablo Derleme

```bash
# Herhangi bir modeli değerlendirmek için (<EXP> yerine deney adını yaz; tek geçişte neural, neural_postproc ve template_only sonuçlarını çıkarır):
python -u scripts/evaluate_experiment_suite.py --checkpoint checkpoints_sci/<EXP>/best_teacher --splits_dir data/splits_mimic_sci --output_dir outputs/sci_experiments --exp_name <EXP>

# Tüm biten deneyleri tek seferde Markdown + CSV + LaTeX tablosuna dönüştürmek için:
python scripts/aggregate_sci_results.py --input_dir outputs/sci_experiments
```
