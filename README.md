# RAMT Medical Report Generation

IU X-Ray üzerinde DenseNet121 + Transformer baseline, GHFE fusion ve RAMT Mean Teacher ile yarı-denetimli medical report generation araştırma projesi. FAZ 0-23 tamamlanmıştır; MIMIC-CXR full eğitimi yerel M2 yerine CUDA sunucusu için yapılandırılmıştır.

> [!WARNING]
> Bu repository yalnız araştırma ve eğitim amaçlı bir prototiptir. Klinik tanı,
> tedavi veya hasta yönetimi amacıyla kullanılmamalıdır.

Çalışmanın sınıflandırma ve segmentasyondan farkı, görüntüden hangi özellikleri
çıkardığı, attention haritasının anlamı ve uçtan uca model akışı için
`docs/proje_ne_yapiyor_tr.md` belgesine bakın.

Makale yönteminin ayrıntılı incelemesi, yerel uygulama, eğitim eğrileri,
qualitative örnekler, makale-sonuç karşılaştırması ve metodolojik sınırlamalar
için `docs/RAMT_MAKALE_PROJE_KAPSAMLI_INCELEME_RAPORU_TR.md` belgesine bakın.

## Environment

Python 3.11 hedeflenir.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## MPS Kontrolü

Device seçimi `CUDA > MPS > CPU` sırasıyla yapılır. Apple Silicon üzerinde beklenen device `mps` değeridir; MPS yoksa CPU fallback açıkça loglanır.

```bash
python scripts/smoke_test_device.py
```

Beklenen çıktı:

```text
Device: mps
Tensor device: mps
```

## Klasör Yapısı

```text
configs/                 Başlangıç YAML config dosyaları
data/raw/images/         IU X-Ray image dosyaları
data/raw/reports/        IU X-Ray XML report dosyaları
data/processed/          Hazırlanmış CSV çıktıları
data/splits/             Train/val/test split dosyaları
src/utils/               Device, seed ve logging yardımcıları
scripts/                 Çalıştırılabilir faz scriptleri
tests/                   Smoke ve unit testler
checkpoints/             Model checkpoint çıktıları
outputs/                 Metric, generation ve visual çıktı klasörleri
```

## Faz Durumu

FAZ 0-23 uygulanmıştır: IU X-Ray hattına ek olarak MIMIC-CXR resmi split parserı, leakage denetimi, küçük-subset smoke hattı ve CUDA RAMT configi mevcuttur.

## IU X-Ray Veri Hazırlama

OpenI/IU X-Ray dosyaları `data/raw/images` ve `data/raw/reports` altına yerleştirilir. Rapor arşivi küçük, PNG görüntü arşivi birkaç GB boyutundadır.

```bash
python scripts/download_iu_xray.py
python scripts/prepare_iu_xray.py
```

Yalnız XML raporlarını indirmek için:

```bash
python scripts/download_iu_xray.py --reports-only
```

Hazırlama çıktısı:

```text
data/processed/reports.csv
```

## Split ve Tokenizer

Study-level train/validation/test split ve word-level vocabulary üretmek için:

```bash
python scripts/create_splits.py
```

Çıktılar:

```text
data/splits/train.csv
data/splits/val.csv
data/splits/test.csv
data/processed/vocab.json
```

Vocabulary yalnızca train split içindeki `processed_target_report` metinlerinden oluşturulur.

## Dataset ve DataLoader Smoke Test

IU X-Ray split CSV ve vocabulary ile PyTorch Dataset/DataLoader kontrolü:

```bash
python scripts/smoke_test_dataloader.py
```

İlk macOS testlerinde `num_workers=0` kullanılır. Batch çıktıları `image`, `input_ids`, `target_ids`, `attention_mask`, `raw_report`, `study_id` ve `image_id` alanlarını içerir.

## Visual Encoder Smoke Test

DenseNet121 encoder kontrolü:

```bash
python scripts/smoke_test_visual_encoder.py
```

Encoder `torchvision` DenseNet121 ImageNet weights kullanır, classifier head çıkarılmıştır ve çıktı spatial feature map olarak kalır: `[B, 1024, H, W]`.

## Baseline Forward Smoke Test

DenseNet121 + Transformer decoder baseline kontrolü:

```bash
python scripts/smoke_test_baseline.py
```

Bu aşamada eğitim yapılmaz. Script teacher forcing forward için `[B, L, vocab_size]` logits üretir ve kısa bir greedy decoding çıktısı loglar.

## Baseline Training

1 epoch smoke training:

```bash
python scripts/train_baseline.py --epochs 1 --batch-size 1 --accumulation-steps 1 --max-train-batches 2 --max-val-batches 1 --generation-max-length 12
```

Çıktılar:

```text
checkpoints/baseline/last.pt
checkpoints/baseline/best.pt
outputs/generated_reports/baseline_epoch_001.txt
runs/baseline/
```

## NLG Evaluation

Baseline checkpoint üzerinde test split değerlendirmesi:

```bash
python scripts/evaluate.py --checkpoint checkpoints/baseline/best.pt
```

Kısa smoke evaluation için:

```bash
python scripts/evaluate.py --checkpoint checkpoints/baseline/best.pt --max-batches 2 --generation-max-length 12
```

Çıktılar:

```text
outputs/metrics/baseline_nlg.json
outputs/metrics/baseline_nlg.csv
outputs/generated_reports/baseline_test_pairs.csv
```

## Clinical Evaluation

Clinical evaluation pipeline:

```bash
python scripts/evaluate_clinical.py
```

Varsayılan çalıştırma resmi clinical labeler olmadığı için sahte label üretmez; `outputs/metrics/baseline_clinical.json` içinde açık TODO yazar. Önceden üretilmiş CheXpert-style label JSON dosyası varsa:

```bash
python scripts/evaluate_clinical.py --labels-json path/to/clinical_labels.json
```

Desteklenen 14 observation sınıfı `src/metrics/clinical.py` içinde tanımlıdır.

## Semantic Embedding Smoke Test

GHFE Semantic Embedding branch kontrolü:

```bash
python scripts/smoke_test_semantic_embedding.py
```

Bu fazda yalnız Semantic Embedding uygulanır. Input `Vf` shape'i `[B, 1024, H, W]`, output `Vs` shape'i `[B, 1024, H, W]` olarak korunur. MVP medical term space, 14 CheXpert-style observation sınıfıdır.

## Disease Knowledge Graph

Train split tabanlı MVP disease co-occurrence graph üretimi:

```bash
python scripts/build_disease_graph.py
```

Çıktılar:

```text
data/processed/disease_graph.graphml
data/processed/disease_graph.pt
outputs/visualizations/disease_graph.png
```

Bu graph yalnız train split içindeki report term mention co-occurrence bilgisinden oluşturulur. İki gözlem için kenar ağırlığı `w_ij = c_ij / U` olarak hesaplanır; `c_ij` iki gözlemin birlikte geçtiği train raporu sayısı, `U` ise en az bir gözlem içeren train raporu sayısıdır. Matris simetriktir ve self-loop değerleri `A_ii = 1` olarak tutulur. Makaledeki preconstructed disease graph'ın birebir reproduction'ı değildir ve clinical evaluation labeler olarak kullanılmaz.

Graph üretimi, edge threshold, adjacency normalizasyonu, iki katmanlı GCN ve graph-attention formüllerinin ayrıntılı açıklaması için `RAMT_PHASES_TECHNICAL_EXPLANATION.md` içindeki **Faz 10 — Disease Graph** ve **Faz 11 — Graph Embedding** bölümlerine bakın.

## Graph Embedding Smoke Test

GHFE Graph Embedding branch kontrolü:

```bash
python scripts/smoke_test_graph_embedding.py
```

Bu fazda yalnız Graph Embedding uygulanır. Input `Vf` shape’i `[B, 1024, H, W]`, output `Vg` shape’i `[B, 1024, H, W]` olarak korunur. MVP GCN, FAZ 10’da üretilen `data/processed/disease_graph.pt` adjacency tensorunu kullanır ve PyTorch Geometric bağımlılığı gerektirmez.

## GHFE Smoke Test and Training

GHFE forward varyantlarını kontrol etmek için:

```bash
python scripts/smoke_test_ghfe.py
```

Kısa GHFE training smoke için:

```bash
python scripts/train_ghfe.py --epochs 1 --batch-size 1 --accumulation-steps 1 --max-train-batches 1 --max-val-batches 1 --generation-max-length 8
```

FAZ 12 GHFE modeli `V`, `V+SE`, `V+GE` ve `V+GE+SE` varyantlarını forward seviyesinde destekler. Decoder artık GHFE kullanımında `Vhybrid` projection channel sayısına göre kurulur; baseline modeli mevcut davranışını korur.

## GHFE Ablation

Küçük M2-friendly GHFE ablation koşusu için:

```bash
python scripts/run_ghfe_ablation.py
```

Script aynı split, seed ve training budget ile `V`, `V+GE`, `V+SE`, `V+GE+SE` varyantlarını çalıştırır. Ana özet `outputs/metrics/ghfe_ablation.csv` içine, koşu ayarları `outputs/metrics/ghfe_ablation_config.json` içine, generated/reference çiftleri `outputs/generated_reports/ghfe_ablation/` altına yazılır. Resmi clinical labeler veya `--labels-json` verilmezse Precision/Recall/F1 sahte hesaplanmaz; CSV içinde `clinical_status=labeler_unavailable` olarak bırakılır.

## Mean Teacher + EMA Smoke Test

RAMT Student/Teacher ve EMA mekanizmasını kontrol etmek için:

```bash
python scripts/smoke_test_mean_teacher.py
```

FAZ 14 sadece Mean Teacher iskeletini kurar: teacher başlangıçta student ağırlıklarının kopyasıdır, `requires_grad=False` durumunda tutulur, optimizer taşımaz ve forward/generate çağrıları `torch.no_grad()` altında çalışır. EMA update formülü `theta_t = alpha * theta_t + (1 - alpha) * theta_s` olarak uygulanır; `alpha` değeri `configs/ramt_m2.yaml` içindeki `ramt.ema_alpha` ayarından gelir.

## RAMT Semi-Supervised Batch Smoke Test

25% labeled + 75% unlabeled batch ve dual augmentation altyapısını kontrol etmek için:

```bash
python scripts/smoke_test_ramt_batch.py
```

FAZ 15 yalnız veri tarafını kurar: train split içinde seed kontrollü labeled/unlabeled ayrımı yapılır, M2 için varsayılan fiziksel batch `4 = 1 labeled + 3 unlabeled` olarak oluşturulur, her image için ayrı `student_image` ve `teacher_image` view üretilir. Val/test splitleri deterministic kalır. Henüz report consistency, feature consistency veya full RAMT training yoktur.

## Report Consistency Loss Smoke Test

RAMT report consistency loss `Lr` kontrolü için:

```bash
python scripts/smoke_test_report_consistency.py
```

FAZ 16 yalnız `Lr` kaybını kurar. Student/Teacher logits shape’i `[B, L, vocab_size]` olmalıdır; PAD pozisyonları `attention_mask` ile maskelenir, teacher dağılımı loss içinde detach edilir ve backward yalnız student tarafına gider. Henüz feature consistency veya full RAMT training loop yoktur.

## Feature Consistency Loss Smoke Test

RAMT feature consistency loss `Li` kontrolü için:

```bash
python scripts/smoke_test_feature_consistency.py
python scripts/smoke_test_feature_consistency.py --mode correlation
```

FAZ 17 yalnız `Li` kaybını kurar. MVP mod `mse`, paper-like mod `correlation` olarak desteklenir. Teacher feature tensoru loss içinde detach edilir; backward yalnız student tarafına gider. Varsayılan mod `configs/ramt_m2.yaml` içindeki `consistency.feature_mode` ayarından gelir.

## Full RAMT Training

M2-friendly 1 epoch smoke training:

```bash
python scripts/train_ramt.py --epochs 1 --accumulation-steps 1 --max-train-batches 1 --max-val-batches 1 --pretrained false
```

FAZ 18 loss'u `L = Ls + lambda * (Lr + beta * Li)` olarak uygular. `Ls` yalnız labeled örneklere, `Lr` ve `Li` tüm student/teacher batch'ine uygulanır. Lambda `exp(-5*(1-t/T)^2)` ile yükselir. Optimizer yalnız student parametrelerini günceller; her optimizer adımından hemen sonra teacher EMA güncellemesi yapılır. `checkpoints/ramt/last.pt` ve `best.pt`, hem student hem teacher ağırlıklarını içerir.

Her başarılı RAMT eğitiminin sonunda epoch geçmişi
`outputs/metrics/training/ramt_history.csv` ve `ramt_history.json` olarak
kaydedilir. Train/validation loss, consistency ve optimizer/EMA takip
grafikleri `outputs/visualizations/training/` altında otomatik oluşturulur.
History yeni checkpoint'lerin içinde saklandığı için resume sonrasında devam
eder. Eski, history alanı bulunmayan checkpoint'lerde grafik yalnız resume
sonrasındaki epoch'ları içerir.

MPS out-of-memory durumunda fiziksel batch'i `4`ten `2`ye ve oranı `1 labeled + 1 unlabeled`a düşürün. Yetmezse sırasıyla image size `224 -> 192`, `ghfe.projection_dim` ve `decoder.d_model` değerlerini `256 -> 128` yapın; effective batch'i korumak için `accumulation_steps` değerini artırın ve encoder'ı frozen tutun.

## RAMT Evaluation

EMA teacher varsayılanıyla M2-friendly evaluation smoke:

```bash
python scripts/evaluate_ramt.py --max-batches 2 --generation-max-length 16
```

Değerlendirilecek ağı `configs/ramt_m2.yaml` içindeki `evaluation.model` (`student` veya `teacher`) belirler. CLI override için `--model-source student` veya `--model-source teacher` kullanılabilir. Script test split'te generation yapar; BLEU-1..4, METEOR ve ROUGE-L hesaplar; sonuçları `outputs/metrics/ramt_results.json`, çiftleri `outputs/generated_reports/ramt_test_pairs.csv` ve Baseline/GHFE/RAMT tablosunu `outputs/metrics/model_comparison.csv` içine yazar. Precision/Recall/F1 yalnız resmi olarak üretilmiş precomputed etiketler `--labels-json` ile verildiğinde hesaplanır; aksi durumda klinik durum açıkça `labeler_unavailable` kalır.

Evaluation sonunda NLG metrikleri, clinical durum, boş/dolu üretim sayıları ve
mevcut model karşılaştırması `outputs/visualizations/evaluation/` altında ayrı
PNG dosyaları olarak otomatik oluşturulur. Train ve evaluate için özel klasör
`--visualization-dir` ile verilebilir; yalnız gerektiğinde
`--no-visualizations` ile otomatik grafik üretimi kapatılabilir.

## RAMT Beta Sensitivity

M2 üzerinde aynı seed, split ve küçük training/evaluation bütçesiyle beta sensitivity çalıştırmak için:

```bash
python scripts/run_beta_sensitivity.py
```

Varsayılan grid `0.05, 0.2, 1, 5, 20` değerlerini kullanır. Ortak bütçe `configs/ramt_m2.yaml` içindeki `sensitivity` bloğunda tutulur. Her deney ayrı config snapshot, student/teacher checkpoint, TensorBoard logu ve generated/reference CSV üretir. Özet `outputs/metrics/beta_sensitivity.csv`, bağımsız figürler `outputs/visualizations/beta_vs_rouge_l.png` ve `outputs/visualizations/beta_vs_f1.png` olarak yazılır. Resmi labeler yoksa Precision/Recall/F1 boş bırakılır ve F1 figüründe bu durum açıkça gösterilir.

## Qualitative Analysis

En az beş test örneği için X-ray, Ground Truth, Baseline, GHFE, RAMT teacher, graph-attention heatmap ve aktif disease subgraph karşılaştırması üretmek için:

```bash
python scripts/run_qualitative_analysis.py
```

Figürler `outputs/visualizations/qualitative/successful/` ve `failed/` altında, yapılandırılmış kayıtlar aynı dizindeki `manifest.json` ve `manifest.csv` içinde tutulur. Successful/failed ayrımı seçilen subset içindeki RAMT ROUGE-L sıralamasına göredir. Hallucination ve missed abnormality alanları yalnız MVP observation-term matcher tabanlı lexical candidate işaretleridir; klinik etiket değildir ve negation çözümlemez. Görselleştirme kodu model/training kodundan bağımsız `src/visualization/qualitative.py` modülündedir.

## Temiz Clone Kurulumu

Komutları repository kökünde çalıştırın. Dataset, checkpoint ve generated output dosyaları Git'e eklenmez; yeni clone sonrasında tekrar hazırlanmalıdır.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python scripts/download_iu_xray.py
python scripts/prepare_iu_xray.py
python scripts/create_splits.py
python scripts/build_disease_graph.py
python scripts/verify_project.py
```

Ana eğitim hattı için önce baseline, sonra GHFE ve RAMT komutlarını çalıştırın. İnternetsiz kullanımda DenseNet pretrained ağırlıklarını daha önce cache'lemiş olmanız veya smoke komutlarına `--pretrained false` vermeniz gerekir.

## Faz Komutları

| Faz | Amaç | Komut |
| --- | --- | --- |
| 0 | Ortam ve device | `python scripts/smoke_test_device.py` |
| 1 | IU X-Ray indirme/hazırlama | `python scripts/download_iu_xray.py && python scripts/prepare_iu_xray.py` |
| 2 | Split ve tokenizer | `python scripts/create_splits.py` |
| 3 | Dataset/DataLoader | `python scripts/smoke_test_dataloader.py` |
| 4 | DenseNet121 encoder | `python scripts/smoke_test_visual_encoder.py` |
| 5 | Transformer baseline | `python scripts/smoke_test_baseline.py` |
| 6 | Baseline training | `python scripts/train_baseline.py --epochs 1 --max-train-batches 1 --max-val-batches 1` |
| 7 | NLG metrics | `python scripts/evaluate.py --max-batches 2` |
| 8 | Clinical evaluation | `python scripts/evaluate_clinical.py` |
| 9 | Semantic embedding | `python scripts/smoke_test_semantic_embedding.py` |
| 10 | Disease graph | `python scripts/build_disease_graph.py` |
| 11 | Graph embedding | `python scripts/smoke_test_graph_embedding.py` |
| 12 | GHFE | `python scripts/smoke_test_ghfe.py` |
| 13 | GHFE ablation | `python scripts/run_ghfe_ablation.py` |
| 14 | Mean Teacher + EMA | `python scripts/smoke_test_mean_teacher.py` |
| 15 | Semi-supervised batch | `python scripts/smoke_test_ramt_batch.py` |
| 16 | Report consistency | `python scripts/smoke_test_report_consistency.py` |
| 17 | Feature consistency | `python scripts/smoke_test_feature_consistency.py` |
| 18 | Full RAMT | `python scripts/train_ramt.py --epochs 1 --max-train-batches 1 --max-val-batches 1 --pretrained false` |
| 19 | RAMT evaluation | `python scripts/evaluate_ramt.py --max-batches 2` |
| 20 | Beta sensitivity | `python scripts/run_beta_sensitivity.py` |
| 21 | Qualitative analysis | `python scripts/run_qualitative_analysis.py` |
| 22 | Reproducibility | `python scripts/verify_project.py` |
| 23 | MIMIC-CXR geçişi | `python scripts/smoke_test_mimic_cxr.py --synthetic` |

## Checkpoint Resume

`--epochs` toplam hedef epoch sayısıdır. Örneğin epoch 1 checkpoint'inden epoch 2'ye devam etmek için:

```bash
python scripts/train_ramt.py --epochs 2 --resume checkpoints/ramt/last.pt
```

Resume student ve teacher ağırlıklarını, optimizer durumunu, en iyi validation loss değerini, optimizer/EMA sayaçlarını geri yükler.

## Tek Komut Doğrulama

```bash
python scripts/verify_project.py
```

Bu komut unit ve smoke pytest paketini çalıştırır. Hazır dataset/model cache'i bulunan makinede ayrı script smoke kontrollerini de eklemek için:

```bash
python scripts/verify_project.py --with-model-smokes
```

## Bilinen Sınırlamalar ve M2 Notları

- IU X-Ray küçük bir dataset'tir; smoke bütçeleri bilimsel sonuç olarak yorumlanmamalıdır.
- Resmi clinical labeler repository içinde yoktur. Harici label verilmediğinde clinical F1 üretilmez.
- Disease graph ve qualitative hallucination/missed-abnormality işaretleri lexical MVP yaklaşımıdır; negation çözümlemez ve klinik karar desteği değildir.
- Aynı seed aynı backend/yazılım ortamında tekrar üretilebilirlik sağlar; CPU, MPS ve CUDA kernel sonuçları bit düzeyinde aynı olmak zorunda değildir.
- MacBook Pro M2 için `num_workers: 0`, frozen encoder ve gradient accumulation varsayılanları korunur. MPS OOM durumunda fiziksel batch'i `4 -> 2`, image size'ı `224 -> 192`, projection/decoder boyutlarını `256 -> 128` düşürün.
- Pretrained DenseNet ağırlıkları ilk kullanımda ağ erişimi gerektirir. Offline smoke için `--pretrained false` kullanın.

Mimari ayrıntıları için `docs/architecture.md`, deney protokolü ve çıktı kayıtları için `docs/experiments.md` dosyasına bakın.

## Repository ve Veri Politikası

Datasetler, model checkpointleri, generated report çıktıları, TensorBoard
kayıtları ve eğitim logları Git repository'sine dahil edilmez. IU X-Ray veya
MIMIC-CXR verisini kullanan kişiler ilgili kaynağın erişim ve yeniden dağıtım
koşullarına uymalıdır. Özellikle credentialed MIMIC-CXR dosyaları hiçbir zaman
bu repository üzerinden paylaşılmamalıdır.

Kapsamlı raporda kullanılan mimari ve metrik grafikleri
`docs/assets/report/` altında tutulur. Hasta görüntüsü içeren qualitative
örnekler paylaşılmaz; yetkili kullanıcılar bu görselleri kendi yerel datasetleri
üzerinde `scripts/run_qualitative_analysis.py` ile yeniden üretebilir.

İncelenen IEEE makalesinin PDF'i telif ve yeniden dağıtım koşulları nedeniyle
repository'ye eklenmez. Kaynağa DOI `10.1109/TMM.2023.3273390` üzerinden
erişilmelidir.

## Atıf

Bu uygulama aşağıdaki çalışmanın yöntemini kaynak-kısıtlı bir araştırma
prototipi olarak incelemektedir:

```text
K. Zhang, H. Jiang, J. Zhang, Q. Huang, J. Fan, J. Yu, and W. Han,
"Semi-Supervised Medical Report Generation via Graph-Guided Hybrid Feature
Consistency," IEEE Transactions on Multimedia, vol. 26, pp. 904-915, 2024.
doi: 10.1109/TMM.2023.3273390
```

Repository kodu makalenin resmi implementasyonu değildir. Kullanım öncesinde
dataset ve üçüncü taraf model lisansları ayrıca kontrol edilmelidir.

## MIMIC-CXR Geçişi

Ayrıntılı erişim, indirme, klasör yerleşimi ve çalıştırma kontrol listesi için `docs/mimic_cxr_access.md` dosyasını kullanın.

MIMIC-CXR ve MIMIC-CXR-JPG credentialed PhysioNet kaynaklarıdır. Erişim için PhysioNet hesabı, gerekli eğitim ve veri kullanım sözleşmesi gerekir. Veriyi repository'ye veya başka kullanıcılara dağıtmayın:

- MIMIC-CXR-JPG 2.1.0: <https://physionet.org/content/mimic-cxr-jpg/2.1.0/>
- MIMIC-CXR 2.1.0 reports: <https://physionet.org/content/mimic-cxr/2.1.0/>

Dosyaları erişim onayından sonra aşağıdaki yapıda konumlandırın veya scriptlere mutlak root verin:

```text
data/raw/mimic-cxr-jpg/files/p10/p10000032/s50414267/<dicom_id>.jpg
data/raw/mimic-cxr/files/p10/p10000032/s50414267.txt
data/raw/mimic-cxr-2.0.0-metadata.csv.gz
data/raw/mimic-cxr-2.0.0-split.csv.gz
```

M2 üzerinde ilk kontrol için resmi splitten indirme listesini üretip ilgili JPG ve raporları yerleştirdikten sonra küçük bir study subset hazırlayın:

```bash
python scripts/select_mimic_subset.py --studies-per-split 16
python scripts/prepare_mimic_cxr.py --max-studies-per-split 16
python scripts/smoke_test_mimic_cxr.py
```

Gerçek veriye erişmeden parser ve pipeline sözleşmesini test etmek için:

```bash
python scripts/smoke_test_mimic_cxr.py --synthetic
```

Sentetik mod yalnız entegrasyon testidir; ürettiği NLG metrikleri bilimsel sonuç değildir. Hazırlama scripti PhysioNet'in resmi `train/validate/test` atamasını korur, aynı subject veya study birden fazla splitte görünürse durur, metadata'dan AP/PA görüntüyü tercih eder ve vocabulary'yi yalnız train raporlarından oluşturur.

MIMIC train graphını üretmek için:

```bash
python scripts/build_disease_graph.py --train-csv data/mimic_cxr/splits/train.csv --graphml-path data/mimic_cxr/disease_graph.graphml --tensor-path data/mimic_cxr/disease_graph.pt --png-path outputs/visualizations/mimic_cxr_disease_graph.png
```

Full RAMT eğitimi MacBook Pro M2 için varsayılmaz. CUDA sunucusunda:

```bash
python scripts/train_ramt.py --config configs/ramt_cuda.yaml
python scripts/evaluate_ramt.py --config configs/ramt_cuda.yaml
```

`configs/ramt_cuda.yaml` MIMIC split/vocab/graph yollarını, ayrı checkpoint/log klasörlerini ve `device: cuda` seçimini taşır. Model mimarisi IU X-Ray hattıyla aynıdır; dataset farkı parser ve dataset katmanında kalır.
