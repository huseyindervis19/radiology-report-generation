# RAMT Terminal Komutları

Bu komutlar macOS Terminal uygulamasında çalıştırılmalıdır.

## 1. Projeye Girme ve Sanal Ortam

Her yeni Terminal penceresinde:

```bash
PROJECT_ROOT="$HOME/Projects/ramt-medical-report-generation"
cd "$PROJECT_ROOT"
source .venv/bin/activate
```

Kontrol:

```bash
which python
python --version
```

Sanal ortamdan çıkış:

```bash
deactivate
```

## 2. MPS ve Proje Kontrolü

```bash
python scripts/smoke_test_device.py
python scripts/verify_project.py
```

Disk alanı ve çıktı boyutları:

```bash
df -h .
du -sh checkpoints runs outputs 2>/dev/null
```

## 3. Yeni Tam RAMT Eğitimi

Sıfırdan eğitim başlatırken `--resume` kullanmayın:

```bash
mkdir -p logs

python -u scripts/train_ramt.py \
  --epochs 5 \
  --batch-size 4 \
  --labeled-per-batch 1 \
  --unlabeled-per-batch 3 \
  --accumulation-steps 4 \
  --max-val-batches 50 \
  2>&1 | tee logs/ramt_full_train.log
```

`--max-train-batches` verilmediği için training verisinin tamamı kullanılır.

Eğitim başarıyla tamamlandığında aşağıdaki takip dosyaları otomatik oluşturulur:

```text
outputs/metrics/training/ramt_history.csv
outputs/metrics/training/ramt_history.json
outputs/visualizations/training/training_loss_overview.png
outputs/visualizations/training/consistency_tracking.png
outputs/visualizations/training/optimization_progress.png
```

`training_loss_overview.png` train, supervised ve validation loss eğrilerini
ve en iyi validation epoch'unu gösterir. `consistency_tracking.png`, `Lr`,
`Li`, `lambda` ve `beta` takibini; `optimization_progress.png` ise optimizer
ve EMA adımlarını gösterir. Epoch geçmişi checkpoint içinde de saklanır ve
yeni checkpoint'lerle yapılan resume işleminde grafik devam ettirilir.

## 4. Checkpoint'ten Eğitime Devam Etme

```bash
mkdir -p logs

python -u scripts/train_ramt.py \
  --epochs 5 \
  --batch-size 4 \
  --labeled-per-batch 1 \
  --unlabeled-per-batch 3 \
  --accumulation-steps 4 \
  --max-val-batches 50 \
  --resume checkpoints/ramt/last.pt \
  2>&1 | tee -a logs/ramt_full_train.log
```

`--epochs 5`, beş yeni epoch anlamına gelmez; toplam hedef epoch sayısıdır.
Checkpoint epoch 1 ise eğitim epoch 2'den epoch 5'e kadar devam eder.

## 5. Arka Planda Eğitim

Terminal kapansa ve Mac uykuya geçmese de eğitimin sürmesi için:

```bash
mkdir -p logs

nohup caffeinate -i .venv/bin/python -u scripts/train_ramt.py \
  --epochs 5 \
  --batch-size 4 \
  --labeled-per-batch 1 \
  --unlabeled-per-batch 3 \
  --accumulation-steps 4 \
  --max-val-batches 50 \
  --resume checkpoints/ramt/last.pt \
  > logs/ramt_full_train.log 2>&1 &
```

## 6. Eğitim İlerlemesini İzleme

Canlı log:

```bash
tail -f logs/ramt_full_train.log
```

`Ctrl+C`, yalnızca log görünümünü kapatır; arka plan eğitimini durdurmaz.

Son 50 satır:

```bash
tail -n 50 logs/ramt_full_train.log
```

Eğitim çalışıyor mu:

```bash
pgrep -af train_ramt.py
```

TensorBoard:

```bash
tensorboard --logdir runs/ramt --port 6006
```

Tarayıcıdan `http://localhost:6006` adresini açın.

Not: Mevcut trainer batch bazında hareketli progress bar göstermez. Epoch
tamamlandığında loss ve validation değerleri loglanır.

## 7. Eğitimi Durdurma

Ön planda çalışan eğitimi durdurmak için `Ctrl+C` kullanın.

Arka plandaki eğitimi durdurmak için:

```bash
pgrep -af train_ramt.py
kill PID
```

`PID` yerine ilk komutun gösterdiği process numarasını yazın. Checkpoint yalnızca
epoch sonunda kaydedildiği için yarım kalan epoch yeniden çalıştırılır.

## 8. Checkpoint Kontrolü

```bash
ls -lh checkpoints/ramt/last.pt checkpoints/ramt/best.pt
```

Checkpoint epoch ve validation loss bilgisi:

```bash
python -c "import torch; p=torch.load('checkpoints/ramt/last.pt', map_location='cpu', weights_only=False); print('epoch:', p['epoch'], 'val_loss:', p.get('val_loss'))"
```

Ana RAMT eğitimi yalnızca `last.pt` ve `best.pt` dosyalarını tutar ve bunların
üzerine yazar.

## 9. Kısa Test

Eğitim sonrasında önce iki batch ile hızlı test:

```bash
python -u scripts/evaluate_ramt.py \
  --checkpoint checkpoints/ramt/best.pt \
  --model-source teacher \
  --max-batches 2 \
  --generation-max-length 16
```

## 10. Tam Test

Test split'inin tamamını değerlendirmek için `--max-batches` kullanmayın:

```bash
python -u scripts/evaluate_ramt.py \
  --checkpoint checkpoints/ramt/best.pt \
  --model-source teacher
```

Test tamamlandığında aşağıdaki görseller otomatik oluşturulur:

```text
outputs/visualizations/evaluation/nlg_metrics.png
outputs/visualizations/evaluation/clinical_metrics.png
outputs/visualizations/evaluation/generation_summary.png
outputs/visualizations/evaluation/model_comparison.png
```

Resmi clinical labeler sağlanmamışsa `clinical_metrics.png`, metrik uydurmak
yerine Precision/Recall/F1'ın kullanılamadığını açıkça belirtir. Çıktı
klasörünü değiştirmek için train veya evaluate komutuna
`--visualization-dir YOL` ekleyin. Grafik üretimini kapatmak gerekirse
`--no-visualizations` kullanılabilir.

## 11. On Görsel Qualitative Test

En iyi RAMT teacher checkpoint'i ile 10 X-ray için referans rapor, üretilen
rapor, graph-attention heatmap ve aktif disease graph düğümlerini oluşturun:

~~~bash
mkdir -p .cache/matplotlib

MPLCONFIGDIR=.cache/matplotlib python -u scripts/run_qualitative_analysis.py \
  --ramt-checkpoint checkpoints/ramt/best.pt \
  --num-examples 10 \
  --generation-max-length 80 \
  --top-graph-nodes 4 \
  --output-dir outputs/visualizations/qualitative_epoch21_10
~~~

Çıktı klasörünü Finder'da açın:

~~~bash
open "outputs/visualizations/qualitative_epoch21_10"
~~~

Renkli katman gerçek anatomik segmentasyon maskesi değildir; 7x7 görsel grid
üzerindeki graph-attention heatmap'idir.

Test split'indeki ilk 10 örnek yerine sonraki 10 farklı örneği (indeks 10-19)
incelemek için:

~~~bash
MPLCONFIGDIR=.cache/matplotlib python -u scripts/run_qualitative_analysis.py \
  --ramt-checkpoint checkpoints/ramt/best.pt \
  --num-examples 10 \
  --start-index 10 \
  --generation-max-length 80 \
  --top-graph-nodes 4 \
  --output-dir outputs/visualizations/qualitative_epoch36_examples_11_20
~~~

`--start-index 20` değeri 21-30 arasındaki örnekleri, `--start-index 30`
değeri ise 31-40 arasındaki örnekleri seçer. İndeks sıfır tabanlıdır; çıktı
dosya adları kullanıcı için bir tabanlı numaralandırılır.

Test split'inin tamamından rastgele 10 farklı örnek seçmek için
`--start-index` kullanmadan:

~~~bash
MPLCONFIGDIR=.cache/matplotlib python -u scripts/run_qualitative_analysis.py \
  --ramt-checkpoint checkpoints/ramt/best.pt \
  --num-examples 10 \
  --random-sample \
  --sample-seed 2026 \
  --generation-max-length 80 \
  --top-graph-nodes 4 \
  --output-dir outputs/visualizations/qualitative_random_10_seed2026
~~~

Aynı `--sample-seed` değeri her çalıştırmada aynı görüntüleri seçer. Farklı
bir rastgele grup için seed değerini değiştirin. Seçilen sıfır tabanlı test
indeksleri terminal loguna ve `manifest.json` dosyasına kaydedilir.

## 12. MPS Bellek Hatasında Alternatif Eğitim

Yalnızca `MPS out of memory` hatası alırsanız:

```bash
python -u scripts/train_ramt.py \
  --epochs 5 \
  --batch-size 2 \
  --labeled-per-batch 1 \
  --unlabeled-per-batch 1 \
  --accumulation-steps 8 \
  --max-val-batches 50 \
  --resume checkpoints/ramt/last.pt
```

Bu ayar labeled/unlabeled oranını değiştirir; batch 4 çalışıyorsa kullanmayın.

---

## 13. MIMIC-CXR Karşılaştırmalı Ablasyon ve Model Deneyleri (Tüm Case'ler)

Bu bölüm, makaledeki **Tablo 1 (SOTA Karşılaştırması)** ve **Ablasyon Analizi** için geliştirilen 5 farklı model varyasyonunun eşit epoch sayısı (`EPOCHS=4`) ile eğitilmesi ve test edilmesi için hazırlanmıştır.

### Ön Hazırlık: Ortak Değişkenleri Tanımlama

> **CANLI İZLEME VE LOG KAYDI NOTU:**
> Aşağıdaki tüm komutlar **ön planda (foreground)** çalışır. Python'ın `-u` (*unbuffered*) parametresi ve `2>&1 | tee logs/...` borusu sayesinde:
> 1. Her eğitim adımı, loss değeri ve çıktılar **anlık olarak terminal ekranınızda canlı akar**, böylece eğitimi adım adım canlı izleyebilirsiniz.
> 2. Aynı zamanda ekranda gördüğünüz her satır eşzamanlı olarak `logs/` klasöründeki dosyaya harfi harfine kaydedilir.
> 3. İleride veya başka bir terminalden izlemek isterseniz `tail -f logs/train_ablation_base.log` ile de takip edebilirsiniz.

Terminalde önce epoch ve yol değişkenlerini belirleyin:

```bash
EPOCHS=4
SPLITS_DIR="data/splits_mimic_frontal"
mkdir -p logs checkpoints outputs/v2
```

---

### CASE 1: BASE Model (Sadece Temel Görme-Dil Modeli)
* **Özellik:** Bilgi Grafı (GHFE) **YOK**, Yarı-Denetimli Öğretmen (RAMT) **YOK**.
* **Amaç:** Saf denetimli modelin tek başına ne kadar başarım gösterdiğini (çıplak taban çizgisini) ölçmek.

```bash
caffeinate -i .venv/bin/python -u vlm_pipeline/train_blip_ramt.py \
  --epochs $EPOCHS \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --consistency_weight 0.0 \
  --mlc_weight 0.0 \
  --splits_dir $SPLITS_DIR \
  --output_dir checkpoints/ablation_base_model \
  2>&1 | tee logs/train_ablation_base.log
```

---

### CASE 2: BASE + GHFE (Temel Model + 14-Patoloji Bilgi Grafı)
* **Özellik:** Bilgi Grafı (ViT-GHFE) **AKTİF**, Yarı-Denetimli Öğretmen (RAMT) **YOK** (`--consistency_weight 0.0`).
* **Amaç:** Sadece 14-hastalık medikal bilgi grafı eklemenin modele tek başına sağladığı kazancı ölçmek.

```bash
caffeinate -i .venv/bin/python -u vlm_pipeline/train_blip_ramt.py \
  --epochs $EPOCHS \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --use_ghfe \
  --consistency_weight 0.0 \
  --mlc_weight 0.5 \
  --splits_dir $SPLITS_DIR \
  --output_dir checkpoints/ablation_base_ghfe \
  2>&1 | tee logs/train_ablation_base_ghfe.log
```

---

### CASE 3: RAMT w/o GHFE (Yarı-Denetimli Öğretmen-Öğrenci, Grafsız)
* **Özellik:** Yarı-Denetimli Mean-Teacher **AKTİF** (%30 etiketli + %70 etiketsiz veri, EMA `alpha=0.999`, `--consistency_weight 1.0`), Bilgi Grafı (GHFE) **YOK**.
* **Amaç:** Etiketsiz verilerden tutarlılık kaybı ile öğrenmenin tek başına sağladığı faydayı kanıtlamak.

```bash
caffeinate -i .venv/bin/python -u vlm_pipeline/train_blip_ramt.py \
  --epochs $EPOCHS \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --unlabeled_fraction 0.70 \
  --consistency_weight 1.0 \
  --mlc_weight 0.0 \
  --splits_dir $SPLITS_DIR \
  --output_dir checkpoints/ablation_ramt_wo_ghfe \
  2>&1 | tee logs/train_ablation_ramt_wo_ghfe.log
```

---

### CASE 4: BLIP-RAMT + ViT-GHFE (Faz-1: Tam Yarı-Denetimli + Bilgi Grafı)
* **Özellik:** Hem Yarı-Denetimli Mean-Teacher hem de 14-Düğümlü Bilgi Grafı (ViT-GHFE) **AKTİF**!
* **Amaç:** İki yöntemin sinerjisini ölçmek (Mevcut Faz-1 modelimiz).

```bash
caffeinate -i .venv/bin/python -u vlm_pipeline/train_blip_ramt.py \
  --epochs $EPOCHS \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --use_ghfe \
  --unlabeled_fraction 0.70 \
  --consistency_weight 1.0 \
  --mlc_weight 0.5 \
  --splits_dir $SPLITS_DIR \
  --output_dir checkpoints/blip_ramt_mimic_frontal_semisup \
  2>&1 | tee logs/train_phase1_ramt_ghfe.log
```

---

### CASE 5: BLIP-RAMT + ViT-GHFE + SCST (Faz-2: CIDEr-D Pekiştirmeli Dizi Öğrenimi)
* **Özellik:** Case 4 checkpoint'i üzerine doğrudan **CIDEr-D + BLEU-4 + 14-Hastalık Klinik F1** bileşik ödülüyle pekiştirmeli dizi optimizasyonu (Nihai Modelimiz).
* **Amaç:** Maruziyet sapmasını ve şablon çöküşünü kırarak rekor Klinik F1 (%52.39) ve Recall (%69.54) elde etmek.

```bash
caffeinate -i .venv/bin/python -u vlm_pipeline/train_frontal_scst_blip_ramt.py \
  --epochs $EPOCHS \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 1e-5 \
  --init_checkpoint checkpoints/blip_ramt_mimic_frontal_semisup/best_teacher \
  --splits_dir $SPLITS_DIR \
  --output_dir checkpoints/blip_ramt_mimic_frontal_scst \
  2>&1 | tee logs/train_phase2_scst.log
```

---

### 14. Tüm Case'leri Sırayla Otomatik Çalıştırma (Ekranda Canlı İzleme)

Tüm modelleri sırayla arka arkaya çalıştırmak ve her modelin adımlarını ekranda canlı canlı izlerken aynı zamanda log dosyalarına yazdırmak için:

```bash
caffeinate -i bash scripts/run_all_ablation_experiments.sh 4
```

> **Nasıl Çalışır?**  
> Bu komut arka planda gizlenmez; doğrudan terminalinizde çalışır ve ekrandan satır satır akar. Aynı zamanda 1. model bitince otomatik 2.'ye geçer ve her modelin logu `logs/train_...log` dosyasına anında yazılır. `caffeinate -i` ise işlem sürerken bilgisayarınızın uykuya dalmasını engeller.

---

### 15. Eğitilen Modelleri Test Etme ve Karşılaştırma Raporu Çıkarma

Tüm test kümesi (**1.000 vakanın tamamı**) üzerinde tam akademik değerlendirme yapmak için `--num_samples` parametresini kaldırabilir veya `--num_samples -1` verebilirsiniz:

> **Not:** 1.000 vakanın tamamını değerlendirmek Apple Silicon üzerinde yaklaşık 8-10 dakika sürer. Mac'inizin uykuya geçmemesi için başına `caffeinate -i` eklenmiştir.

```bash
# CASE 1 Tam Test (1.000 Vaka):
caffeinate -i .venv/bin/python scripts/benchmark_frontal_semisup_metrics.py \
  --model_path checkpoints/ablation_base_model/best_teacher \
  --test_csv data/splits_mimic_frontal/test.csv \
  --num_samples -1 \
  --output_md outputs/v2/BENCHMARK_CASE1_BASE.md

# CASE 2 Tam Test (1.000 Vaka):
caffeinate -i .venv/bin/python scripts/benchmark_frontal_semisup_metrics.py \
  --model_path checkpoints/ablation_base_ghfe/best_teacher \
  --test_csv data/splits_mimic_frontal/test.csv \
  --num_samples -1 \
  --output_md outputs/v2/BENCHMARK_CASE2_GHFE.md

# CASE 3 Tam Test (1.000 Vaka):
caffeinate -i .venv/bin/python scripts/benchmark_frontal_semisup_metrics.py \
  --model_path checkpoints/ablation_ramt_wo_ghfe/best_teacher \
  --test_csv data/splits_mimic_frontal/test.csv \
  --num_samples -1 \
  --output_md outputs/v2/BENCHMARK_CASE3_RAMT_WO_GHFE.md

# CASE 4 Tam Test (1.000 Vaka):
caffeinate -i .venv/bin/python scripts/benchmark_frontal_semisup_metrics.py \
  --model_path checkpoints/blip_ramt_mimic_frontal_semisup/best_teacher \
  --test_csv data/splits_mimic_frontal/test.csv \
  --num_samples -1 \
  --output_md outputs/v2/BENCHMARK_CASE4_PHASE1.md

# CASE 5 (Nihai SCST) Tam Test (1.000 Vaka):
caffeinate -i .venv/bin/python scripts/benchmark_frontal_semisup_metrics.py \
  --model_path checkpoints/blip_ramt_mimic_frontal_scst/best_teacher \
  --test_csv data/splits_mimic_frontal/test.csv \
  --num_samples -1 \
  --output_md outputs/v2/BENCHMARK_CASE5_SCST.md
```

*(İpucu: Hızlıca 1-2 dakikada ön kontrol yapmak isterseniz sonuna `--num_samples 100` ekleyebilirsiniz).*
  --test_csv data/splits_mimic_frontal/test.csv \
  --num_samples 100 \
  --output_md outputs/v2/BENCHMARK_CASE5_SCST.md
```
