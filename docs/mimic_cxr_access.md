# MIMIC-CXR Access and Setup

Bu belge, MIMIC-CXR verisini daha sonra projeye eklemek için izlenecek adımları
saklar. MIMIC-CXR credentialed bir PhysioNet kaynağıdır. Dataset dosyalarını Git'e
eklemeyin, başka kişilerle paylaşmayın ve PhysioNet hesabının parolasını scriptlere
yazmayın.

## 1. PhysioNet Hesabı

1. <https://physionet.org/register/> adresinden hesap oluşturun.
2. PhysioNet profilindeki kimlik, kurum, araştırma amacı ve referans alanlarını
   tamamlayın.
3. Mümkünse kurumsal e-posta veya kuruma bağlı ORCID kullanın.

## 2. CITI Eğitimi

Resmi talimat: <https://physionet.org/about/citi-course/>

1. CITI Program hesabı oluşturun.
2. Affiliation olarak `Massachusetts Institute of Technology Affiliates` seçin.
3. `Data or Specimens Only Research` eğitimini tamamlayın.
4. İstenirse `Conflicts of Interest` modülünü de tamamlayın.
5. CITI hesabındaki `Records` bölümünden ayrıntılı Completion/Training Report
   dosyasını indirin. Yalnız completion certificate yüklemeyin.
6. Training Report dosyasını PhysioNet credentialing başvurusuna yükleyin.

PhysioNet FAQ'ya göre onay birkaç iş günü ile yaklaşık bir hafta sürebilir:
<https://physionet.org/about/faqs/>

## 3. Dataset Erişimleri

Bu proje iki ayrı kaynağı kullanır:

- JPG görüntüler, metadata ve resmi split:
  <https://physionet.org/content/mimic-cxr-jpg/2.1.0/>
- Serbest metin radyoloji raporları:
  <https://physionet.org/content/mimic-cxr/2.1.0/>

Her iki sayfada oturum açın, erişim isteyin ve Data Use Agreement'ı kabul edin.
DUA: <https://physionet.org/content/mimic-cxr-jpg/view-dua/2.1.0/>

## 4. Gerekli Dosyalar

MIMIC-CXR-JPG `Files` bölümünden en az şunları indirin:

```text
IMAGE_FILENAMES
mimic-cxr-2.0.0-metadata.csv.gz
mimic-cxr-2.0.0-split.csv.gz
```

MIMIC-CXR `Files` bölümünden rapor arşivini indirin. İlk aşamada DICOM görüntüler
gerekmez; model JPG görüntüleri kullanır.

Beklenen metadata konumları:

```text
data/raw/mimic-cxr-2.0.0-metadata.csv.gz
data/raw/mimic-cxr-2.0.0-split.csv.gz
```

Beklenen görüntü ve rapor yapısı:

```text
data/raw/mimic-cxr-jpg/files/p10/p10000032/s50414267/<dicom_id>.jpg
data/raw/mimic-cxr/files/p10/p10000032/s50414267.txt
```

## 5. Küçük Görüntü Subset'i İndirme

İlk M2 testi için full dataset indirmek yerine küçük subset kullanın. Aşağıdaki
komutları repository kökünden çalıştırın:

Önce indirdiğiniz resmi split dosyasından her split için aynı study subsetini
seçen indirme listesini üretin:

```bash
python scripts/select_mimic_subset.py --studies-per-split 16
```

Ardından listelenen JPG görüntülerini indirin:

```bash
cd data/raw

wget -r -N -c -np -nH --cut-dirs=1 \
  --user PHYSIONET_KULLANICI_ADIN \
  --ask-password \
  -i ../mimic_cxr/subset_image_paths.txt \
  --base=https://physionet.org/files/mimic-cxr-jpg/2.1.0/

cd ../..
```

Parolayı komut satırına düz metin olarak eklemeyin. `--ask-password` kullanın.

Not: Seçilen görüntülere ait raporların rapor arşivinden çıkarılmış olması gerekir.
`prepare_mimic_cxr.py`, eksik görüntü veya rapor bulursa açık hata verir.

## 6. Dataset Hazırlama

Her resmi splitten en fazla 16 study ile ilk kontrol:

```bash
source .venv/bin/activate
python scripts/prepare_mimic_cxr.py --max-studies-per-split 16
```

Script:

- PhysioNet'in resmi `train`, `validate`, `test` atamalarını kullanır.
- `validate` splitini projede `val.csv` olarak yazar.
- Subject ve study overlap kontrolü yapar.
- Aynı study içinde AP/PA görüntüyü lateral görüntüye tercih eder.
- `FINDINGS` ve `IMPRESSION` bölümlerini hedef rapor olarak hazırlar.
- Vocabulary'yi yalnız train raporlarından oluşturur.

Beklenen çıktılar:

```text
data/mimic_cxr/splits/train.csv
data/mimic_cxr/splits/val.csv
data/mimic_cxr/splits/test.csv
data/mimic_cxr/vocab.json
data/mimic_cxr/leakage_audit.json
```

## 7. M2 Smoke Test

Gerçek küçük subset hazırlandıktan sonra:

```bash
python scripts/smoke_test_mimic_cxr.py
```

Bu komut DataLoader, model forward, generation ve NLG evaluation adımlarını
çalıştırır. Beklenen metric çıktısı:

```text
outputs/metrics/mimic_cxr_smoke.json
```

Gerçek dataset olmadan yalnız kod sözleşmesini test etmek için:

```bash
python scripts/smoke_test_mimic_cxr.py --synthetic
```

Sentetik smoke metrikleri bilimsel sonuç değildir.

## 8. MIMIC Disease Graph

```bash
python scripts/build_disease_graph.py \
  --train-csv data/mimic_cxr/splits/train.csv \
  --graphml-path data/mimic_cxr/disease_graph.graphml \
  --tensor-path data/mimic_cxr/disease_graph.pt \
  --png-path outputs/visualizations/mimic_cxr_disease_graph.png
```

## 9. CUDA Sunucusunda Full RAMT

Full MIMIC-CXR eğitimi MacBook Pro M2 üzerinde çalıştırılmamalıdır. CUDA
sunucusunda önce data ve graph yollarını kontrol edin, ardından:

```bash
python scripts/train_ramt.py --config configs/ramt_cuda.yaml
python scripts/evaluate_ramt.py --config configs/ramt_cuda.yaml
```

CUDA çalıştırmadan önce `configs/ramt_cuda.yaml` içindeki batch size,
`num_workers`, epoch ve output yollarını sunucunun kaynaklarına göre ayarlayın.

## 10. Kontrol Listesi

```text
[ ] PhysioNet hesabı açıldı
[ ] CITI Data or Specimens Only Research tamamlandı
[ ] Training Report PhysioNet'e yüklendi
[ ] Credentialing onaylandı
[ ] MIMIC-CXR-JPG DUA kabul edildi
[ ] MIMIC-CXR DUA kabul edildi
[ ] Metadata ve official split indirildi
[ ] select_mimic_subset.py indirme listesi oluşturdu
[ ] JPG subset indirildi
[ ] Report arşivi çıkarıldı
[ ] prepare_mimic_cxr.py başarılı
[ ] leakage_audit.json subject/study overlap = 0
[ ] smoke_test_mimic_cxr.py başarılı
[ ] MIMIC disease graph oluşturuldu
[ ] Full eğitim yalnız CUDA sunucusunda başlatıldı
```
