# RAMT Medical Report Generation — Codex Faz Promptları (MacBook Pro M2)

> Bu dosya, `PROJECT_PLAN.md` içindeki geliştirme planını Codex ile adım adım uygulamak için hazırlanmıştır.
> Her faz ayrı bir prompt olarak kullanılmalıdır. Bir faz tamamlanmadan sonraki faza geçilmemelidir.

---

# Genel Codex Kuralları

Her fazda aşağıdaki kurallara uy:

```text
1. Önce PROJECT_PLAN.md dosyasını oku.
2. Proje Apple Silicon MacBook Pro M2 üzerinde geliştiriliyor.
3. CUDA hard-code etme.
4. Device sırası: CUDA > MPS > CPU.
5. İlk hedef correctness; optimizasyon daha sonra.
6. Büyük batch varsayma.
7. Config değerlerini hard-code etme.
8. Tensor shape'lerini açıkça logla.
9. Her yeni modül için smoke test yaz.
10. Mevcut çalışan kodu bozma.
11. Bir fazın kapsamı dışındaki özellikleri implement etme.
12. MVP yaklaşımı ile paper reproduction yaklaşımını kod yorumlarında ayır.
13. Her faz sonunda değişen dosyaları, testleri, çıktıları ve kalan TODO'ları özetle.
14. Sessiz fallback yapma.
15. MPS üzerinde desteklenmeyen operasyon varsa önce teşhis et, sonra en küçük uyumlu çözümü uygula.
```

---

# FAZ 0 — Ortam ve Repository Kurulumu

```text
PROJECT_PLAN.md dosyasını tamamen oku.

Şu anda yalnızca FAZ 0'ı uygula.

Amaç:
Apple Silicon MacBook Pro M2 üzerinde çalışacak temel Python/PyTorch proje altyapısını kurmak.

Yapılacaklar:
1. Repository klasör yapısını PROJECT_PLAN.md'ye göre oluştur.
2. Python 3.11 hedefle.
3. requirements.txt oluştur.
4. src/utils/device.py oluştur.
5. Device seçimi CUDA > MPS > CPU olsun.
6. src/utils/seed.py oluştur.
7. src/utils/logger.py için basit logging altyapısı kur.
8. configs/ klasörüne başlangıç YAML dosyalarını ekle.
9. .gitignore oluştur.
10. README.md içine proje amacı, environment kurulumu, MPS kontrolü ve klasör yapısını ekle.
11. Smoke test yaz: torch import, device detection, random tensor'ı device'a taşıma.
12. MPS yoksa CPU fallback çalışmalı.

Henüz dataset parser, model, GHFE, RAMT veya training loop yazma.

Başarı kriterleri:
Device: mps
Tensor device: mps
Repository import hatası yok.

Sonunda oluşturulan dosyaları, dependency'leri ve smoke test sonucunu özetle.
```

---

# FAZ 1 — IU X-Ray Veri Hazırlama

```text
PROJECT_PLAN.md dosyasını ve mevcut repository yapısını incele.
Şu anda yalnızca FAZ 1'i uygula.

Amaç:
IU X-Ray dataset'ini image + report pair formatına hazırlamak.

Yapılacaklar:
1. data/raw/images ve data/raw/reports klasörlerini kullan.
2. scripts/prepare_iu_xray.py XML parser'ını yaz.
3. FINDINGS, IMPRESSION, INDICATION, COMPARISON alanlarını çıkar.
4. target_report üret: FINDINGS + IMPRESSION; FINDINGS boşsa IMPRESSION.
5. İkisi de boşsa örneği filtrele/işaretle.
6. Image-report eşleşmesini gerçek dataset dosya yapısına göre kur.
7. 1 report = 1 image varsayımı yapma.
8. Bir study'de birden fazla image bilgisini koru.
9. İlk MVP'de representative/frontal image seçilebiliyorsa seç.
10. data/processed/reports.csv üret.
11. CSV en az: study_id,image_id,image_path,findings,impression,target_report.
12. Missing path, duplicate study ve empty report kontrolleri ekle.
13. Parser idempotent olsun.
14. Smoke test yaz.

Henüz tokenizer, DataLoader veya model yazma.

Başarı kriterleri:
- reports.csv oluşmalı.
- study/image sayıları loglanmalı.
- boş report sayısı loglanmalı.
- terminalde en az 3 örnek report gösterilmeli.
```

---

# FAZ 2 — Split + Report Preprocessing + Tokenizer

```text
PROJECT_PLAN.md dosyasını ve önceki fazları incele.
Şu anda yalnızca FAZ 2'yi uygula.

Amaç:
Report preprocessing, study-level split ve word-level tokenizer oluşturmak.

Yapılacaklar:
1. src/preprocessing/report.py oluştur.
2. lowercase, whitespace normalize ve kontrol karakteri temizliği uygula.
3. Medikal negation ifadelerini koru; "no pneumothorax" içindeki "no" kaybolmamalı.
4. scripts/create_splits.py oluştur.
5. Train 70%, validation 20%, test 10%.
6. Split study-level olsun; overlap olmasın.
7. Seed config üzerinden gelsin.
8. train.csv, val.csv, test.csv üret.
9. src/preprocessing/tokenizer.py oluştur.
10. Vocabulary sadece train split'ten oluşturulsun.
11. Special token'lar: <PAD>, <BOS>, <EOS>, <UNK>.
12. encode/decode ve max_length desteği ekle.
13. Vocabulary JSON olarak kaydedilebilsin.
14. Round-trip test yaz.

Henüz Dataset veya model yazma.

Başarı kriterleri:
- train/val/test overlap = 0.
- tokenizer encode/decode çalışıyor.
- vocab size ve örnek token id'leri loglanıyor.
```

---

# FAZ 3 — PyTorch Dataset ve DataLoader

```text
PROJECT_PLAN.md dosyasını ve önceki fazları incele.
Şu anda yalnızca FAZ 3'ü uygula.

Amaç:
IU X-Ray için çalışan PyTorch Dataset ve DataLoader oluşturmak.

Yapılacaklar:
1. src/datasets/iu_xray.py oluştur.
2. Image load + preprocessing + tokenizer encode uygula.
3. Dataset output en az image,input_ids,target_ids,attention_mask,raw_report,study_id,image_id içersin.
4. Image preprocessing: 224x224 resize, tensor, ImageNet normalization.
5. Train ve val/test transform'larını ayır.
6. İlk augmentation minimal olsun.
7. macOS ilk testinde num_workers=0.
8. Gerekirse collate function yaz ve padding'i doğru uygula.
9. DataLoader smoke test oluştur.

Henüz model/training/GHFE yazma.

Başarı kriterleri:
Device: mps veya cpu
Batch image shape: [B,C,H,W]
Batch input_ids: [B,L]
Batch target_ids: [B,L]
En az 2 raw report göster.
```

---

# FAZ 4 — DenseNet121 Visual Encoder

```text
PROJECT_PLAN.md dosyasını ve önceki fazları incele.
Şu anda yalnızca FAZ 4'ü uygula.

Amaç:
DenseNet121 tabanlı visual encoder oluşturmak.

Yapılacaklar:
1. src/models/visual_encoder.py oluştur.
2. torchvision DenseNet121 ve ImageNet pretrained weights kullan.
3. Classifier head'i kaldır.
4. Spatial feature map'i hemen global average pooling ile yok etme.
5. Output [B,C,H,W], C yaklaşık 1024 olsun.
6. pretrained ve freeze_encoder config üzerinden ayarlansın.
7. Forward shape validation ekle.
8. IU batch ile MPS smoke test yap.

Henüz Transformer veya report generation yazma.

Başarı kriterleri:
Input: [B,3,224,224]
Output: [B,1024,H,W]
MPS forward hatasız.
```

---

# FAZ 5 — Transformer Decoder + Baseline

```text
PROJECT_PLAN.md dosyasını ve önceki fazları incele.
Şu anda yalnızca FAZ 5'i uygula.

Amaç:
DenseNet121 visual features kullanarak ilk çalışan report generation baseline'ını kurmak.

Yapılacaklar:
1. src/models/transformer_decoder.py oluştur.
2. M2-friendly ayarlar: d_model=256,nhead=4,num_layers=2,dim_feedforward=512.
3. Tüm değerler config üzerinden değiştirilebilir olsun.
4. Visual feature map'i Transformer memory/token formatına çevir.
5. Token embedding + positional encoding ekle.
6. Causal mask kullan.
7. Teacher forcing destekle.
8. src/models/baseline.py oluştur.
9. Akış Image -> DenseNet121 -> Vf -> Transformer -> token logits.
10. Cross-entropy ile uyumlu [B,L,vocab_size] logits üret.
11. PAD ignore destekle.
12. Greedy decoding ekle.
13. Forward ve generation smoke test yaz.

Henüz GHFE/Graph/Semantic/Mean Teacher yazma.

Başarı kriterleri:
Forward [B,L,vocab_size]
Greedy generation <BOS> ... <EOS>
MPS üzerinde çalışmalı.
```

---

# FAZ 6 — Baseline Training

```text
PROJECT_PLAN.md dosyasını ve baseline kodunu incele.
Şu anda yalnızca FAZ 6'yı uygula.

Amaç:
Baseline modeli IU X-Ray üzerinde eğitmek.

Yapılacaklar:
1. src/training/baseline_trainer.py ve scripts/train_baseline.py oluştur.
2. CrossEntropyLoss(ignore_index=PAD_ID).
3. İlk M2 config: batch_size=4, accumulation_steps=4.
4. Encoder freeze destekle.
5. Adam/AdamW kullan; LR config'ten gelsin.
6. Gradient clipping ve NaN/Inf kontrolü ekle.
7. Validation loop yaz.
8. last.pt ve best.pt checkpoint oluştur.
9. Checkpoint model,optimizer,epoch,config,vocab/tokenizer,val_loss içersin.
10. TensorBoard logging ekle.
11. MPS üzerinde float32 ile başla.
12. 1 epoch smoke training destekle.

Henüz GHFE veya Mean Teacher yazma.

Başarı kriterleri:
- 1 epoch tamamlanmalı.
- train/val loss loglanmalı.
- checkpoint oluşmalı.
- validation image için generated report kaydedilmeli.
```

---

# FAZ 7 — NLG Evaluation

```text
PROJECT_PLAN.md dosyasını oku.
Şu anda yalnızca FAZ 7'yi uygula.

Amaç:
Generated report'ları NLG metrikleriyle değerlendirmek.

Yapılacaklar:
1. src/metrics/nlg.py oluştur.
2. BLEU-1, BLEU-2, BLEU-3, BLEU-4, METEOR, ROUGE-L implement et.
3. scripts/evaluate.py ile checkpoint yükle ve test split'te generate et.
4. Ground truth ile karşılaştır.
5. JSON ve CSV sonuç üret.
6. Generated/reference report çiftlerini kaydet.
7. Empty/hatalı generation'ları logla.

Başarı kriteri:
outputs/metrics/baseline_nlg.json içinde tüm metrikler bulunmalı.
```

---

# FAZ 8 — Clinical Evaluation

```text
PROJECT_PLAN.md dosyasını oku.
Şu anda yalnızca FAZ 8'i uygula.

Amaç:
Generated report'ları clinical correctness açısından değerlendirmek.

Yapılacaklar:
1. src/metrics/clinical.py oluştur.
2. Clinical observation extraction için modüler interface kur.
3. Precision, Recall, F1 hesapla.
4. 14 CheXpert-style observation sınıfını destekleyecek veri yapısı oluştur.
5. Label extraction backend'i modüler olsun.
6. Resmi labeler yoksa sahte/fallback sonuç üretme; açık TODO bırak.
7. Ground truth ve generated observation'ları karşılaştır.
8. Mümkünse micro ve macro metrikleri ayrı raporla.
9. outputs/metrics/baseline_clinical.json üret.

Başarı kriteri:
Clinical evaluation pipeline hazır olmalı; eksik external labeler açıkça belirtilmeli.
```

---

# FAZ 9 — Semantic Embedding (SE)

```text
PROJECT_PLAN.md dosyasını ve baseline kodunu incele.
Şu anda yalnızca FAZ 9'u uygula.

Amaç:
GHFE'nin Semantic Embedding branch'ini bağımsız geliştirmek.

Yapılacaklar:
1. src/models/ghfe/semantic_embedding.py oluştur.
2. Input Vf [B,C,H,W].
3. İlk MVP'de 14 clinical observation üzerinden medical term space oluştur.
4. Visual feature'dan term probability üret.
5. Top-K seç; K config, ilk değer K=3.
6. Learnable medical term embedding kullan.
7. Visual features ile term embeddings arasında attention uygula.
8. Output Vs üret.
9. Shape'i açıkça dokümante et.
10. Smoke/unit test yaz.
11. Debug modunda seçilen Top-K terimleri gösterebil.

Henüz GE/GHFE/Mean Teacher yazma.
```

---

# FAZ 10 — Disease Knowledge Graph

```text
PROJECT_PLAN.md dosyasını oku.
Şu anda yalnızca FAZ 10'u uygula.

Amaç:
Graph Embedding için disease knowledge graph veri yapısını oluşturmak.

Yapılacaklar:
1. NetworkX kullan.
2. Node = clinical observation/disease term.
3. Edge weight = train split co-occurrence tabanlı değer.
4. Validation/test bilgisi graph construction'a sızmasın.
5. Edge normalization ve threshold'u dokümante/config yap.
6. data/processed/disease_graph.graphml ve tensor representation kaydet.
7. outputs/visualizations/disease_graph.png üret.
8. Node/edge count ve en güçlü edge'leri logla.
9. Bunun makaledeki preconstructed graph'ın birebir reproduction'ı olmadığını açıkça belirt.

Henüz GCN/GE forward yazma.
```

---

# FAZ 11 — Graph Embedding (GE)

```text
PROJECT_PLAN.md ve disease graph çıktısını incele.
Şu anda yalnızca FAZ 11'i uygula.

Amaç:
Visual feature ile disease graph bilgisini birleştiren Graph Embedding branch'ini oluşturmak.

Yapılacaklar:
1. src/models/ghfe/graph_embedding.py oluştur.
2. Input Vf [B,C,H,W].
3. Visual features'i disease node space'e project et.
4. İlk MVP: 2-layer GCN, hidden_dim=128 config.
5. Graph node features'i visual features ile ilişkilendir.
6. Attention ile graph context'i visual representation'a geri taşı.
7. Output Vg üret.
8. MPS uyumluluğunu test et.
9. PyTorch Geometric sorun çıkarırsa sessiz CPU fallback yapma; teşhis edip minimum custom/simple GCN fallback uygula.
10. Shape smoke test yaz.

Henüz Full GHFE veya Mean Teacher yazma.
```

---

# FAZ 12 — GHFE

```text
PROJECT_PLAN.md, SE ve GE modüllerini incele.
Şu anda yalnızca FAZ 12'yi uygula.

Amaç:
Visual, Graph ve Semantic feature'ları GHFE içinde birleştirmek.

Yapılacaklar:
1. src/models/ghfe/ghfe.py oluştur.
2. Vf -> GE -> Vg ve Vf -> SE -> Vs paralel branch'lerini kullan.
3. Fusion: Vf + Vg + Vs concat.
4. M2 memory için projection layer destekle; ilk projection yaklaşık 1024->256 olabilir.
5. Vhybrid üret.
6. Transformer decoder'ın Vhybrid kullanmasını sağla.
7. Baseline/GHFE geçişi config ile seçilebilsin.
8. scripts/train_ghfe.py oluştur.
9. V, V+SE, V+GE, V+GE+SE forward smoke testleri yaz.

Henüz Mean Teacher yazma.
```

---

# FAZ 13 — GHFE Ablation

```text
PROJECT_PLAN.md ve GHFE kodunu incele.
Şu anda yalnızca FAZ 13'ü uygula.

Amaç:
GE ve SE katkısını ölçmek.

Deneyler:
1. V
2. V + GE
3. V + SE
4. V + GE + SE

Kurallar:
- aynı split
- aynı seed
- aynı training budget

Her deney için BLEU-1..4, METEOR, ROUGE-L, Precision, Recall, F1 kaydet.
outputs/metrics/ghfe_ablation.csv üret.
Config snapshot sakla.
M2 için küçük training budget yeterlidir.
```

---

# FAZ 14 — Mean Teacher + EMA

```text
PROJECT_PLAN.md ve mevcut modeli incele.
Şu anda yalnızca FAZ 14'ü uygula.

Amaç:
Student/Teacher ve EMA update mekanizmasını kurmak.

Yapılacaklar:
1. src/models/ramt/student.py
2. src/models/ramt/teacher.py
3. src/models/ramt/ema.py
4. Teacher başlangıçta Student weights kopyası olsun.
5. Teacher requires_grad=False.
6. Teacher optimizer olmasın.
7. Teacher forward torch.no_grad().
8. EMA: theta_t = alpha*theta_t + (1-alpha)*theta_s.
9. ema_alpha config olsun.
10. Unit test: Student değişsin, EMA sonrası Teacher beklenen yönde değişsin.
11. Teacher gradient taşımadığını doğrula.

Henüz consistency loss veya full RAMT training yazma.
```

---

# FAZ 15 — Semi-Supervised Batch + Dual Augmentation

```text
PROJECT_PLAN.md ve Mean Teacher kodunu incele.
Şu anda yalnızca FAZ 15'i uygula.

Amaç:
25% labeled + 75% unlabeled training altyapısı kurmak.

Yapılacaklar:
1. Train data içinde reproducible labeled/unlabeled subset oluştur.
2. Seed kullan.
3. M2 fiziksel batch=4 için yaklaşık 1 labeled + 3 unlabeled destekle.
4. Gerekirse iki DataLoader kullan.
5. Aynı image için student_transform ve teacher_transform üret.
6. Transform: small rotation, translation, horizontal flip.
7. Val/test deterministic kalsın.
8. Batch içinde labeled mask tut.
9. Smoke test ile labeled/unlabeled count ve shape'leri logla.

Henüz Lr/Li/full RAMT yazma.
```

---

# FAZ 16 — Report Consistency Loss (Lr)

```text
PROJECT_PLAN.md ve Mean Teacher altyapısını incele.
Şu anda yalnızca FAZ 16'yı uygula.

Amaç:
Student ve Teacher report distributions arasında KL-divergence consistency loss kurmak.

Yapılacaklar:
1. src/losses/report_consistency.py oluştur.
2. Student/Teacher logits kabul et.
3. Numerically stable log-probability/probability dönüşümü yap.
4. PAD positions mask et.
5. Teacher gradient taşımasın.
6. Generic tasarla.
7. Unit test: aynı distribution düşük loss, farklı distribution daha yüksek loss.
8. NaN/Inf kontrolü yap.

Başarı kriteri:
Lr backward yalnız Student tarafına gitmeli.
```

---

# FAZ 17 — Feature Consistency Loss (Li)

```text
PROJECT_PLAN.md ve makale notlarını incele.
Şu anda yalnızca FAZ 17'yi uygula.

Amaç:
Student/Teacher intermediate hybrid feature consistency loss oluşturmak.

İki mod destekle:
1. MVP: direct MSE
2. Paper-like: Gram matrix / sample correlation representation

Yapılacaklar:
1. src/losses/feature_consistency.py oluştur.
2. feature_consistency(student_features, teacher_features, mode=...) API yaz.
3. MSE mode implement et.
4. Paper-like correlation mode ayrı fonksiyon olsun.
5. Feature normalization ve shape validation ekle.
6. Teacher detach/no_grad.
7. Unit test: identical -> düşük, farklı -> yüksek loss.
8. mode config üzerinden seçilsin.

Paper-like ve MVP yaklaşımını kod yorumlarında net ayır.
```

---

# FAZ 18 — Full RAMT Training

```text
PROJECT_PLAN.md ve önceki tüm RAMT bileşenlerini incele.
Şu anda FAZ 18'i uygula.

Amaç:
Full RAMT training loop'u oluşturmak.

Yapılacaklar:
1. src/training/ramt_trainer.py ve scripts/train_ramt.py oluştur.
2. Student forward.
3. Teacher forward no_grad.
4. Labeled samples için Ls = supervised CE.
5. Report consistency Lr.
6. Feature consistency Li.
7. Total loss:
   L = Ls + lambda * (Lr + beta * Li)
8. beta config.
9. lambda ramp-up: exp(-5*(1-t/T)^2).
10. Student backward.
11. Gradient accumulation.
12. Student optimizer step.
13. Ardından Teacher EMA update.
14. Teacher optimizer olmasın.
15. Checkpoint hem Student hem Teacher weights içersin.
16. Log: total,Ls,Lr,Li,lambda,beta.
17. MPS OOM için anlaşılır config önerisi ver.
18. 1 epoch smoke training destekle.

Başarı kriterleri:
Full RAMT 1 epoch tamamlamalı; Student optimizer ile, Teacher EMA ile değişmeli.
```

---

# FAZ 19 — RAMT Evaluation

```text
PROJECT_PLAN.md ve RAMT checkpoint yapısını incele.
Şu anda yalnızca FAZ 19'u uygula.

Amaç:
RAMT'ı baseline ve GHFE ile aynı pipeline'da değerlendirmek.

Yapılacaklar:
1. Student/Teacher checkpoint load destekle.
2. Evaluation modeli config ile student veya teacher seçilsin.
3. Test split'te generate et.
4. BLEU-1..4, METEOR, ROUGE-L hesapla.
5. Precision, Recall, F1 hesapla.
6. outputs/metrics/ramt_results.json üret.
7. Generated/reference çiftlerini kaydet.
8. Baseline, GHFE, RAMT karşılaştırma tablosu üret.
```

---

# FAZ 20 — Sensitivity Analysis

```text
PROJECT_PLAN.md ve RAMT config sistemini incele.
Şu anda yalnızca FAZ 20'yi uygula.

Amaç:
beta değerinin performansa etkisini ölçmek.

Beta:
0.05
0.2
1
5
20

Yapılacaklar:
1. Experiment runner oluştur.
2. Aynı seed/split/training budget kullan.
3. Her deney için config snapshot sakla.
4. M2 için küçük epoch budget kullan.
5. BLEU, METEOR, ROUGE-L, Precision, Recall, F1 kaydet.
6. outputs/metrics/beta_sensitivity.csv üret.
7. Ayrı matplotlib figürleri üret: beta vs ROUGE-L ve beta vs F1.
8. Subplot kullanma.
```

---

# FAZ 21 — Qualitative Analysis ve Görselleştirme

```text
PROJECT_PLAN.md dosyasını oku.
Şu anda yalnızca FAZ 21'i uygula.

Amaç:
Metriklerin yanında örnek report ve attention/feature davranışlarını incelemek.

Yapılacaklar:
1. Test set'ten örnekler seç.
2. Her örnek için X-Ray, Ground Truth, Baseline, GHFE ve RAMT report göster.
3. Attention weights varsa heatmap üret.
4. Aktif disease graph node/edge bilgisi varsa görselleştir.
5. Başarılı ve başarısız örnekleri ayrı kaydet.
6. outputs/visualizations/qualitative/ kullan.
7. Hallucination ve missed abnormality örneklerini işaretle.
8. Training kodundan bağımsız visualization modülü kullan.

Başarı kriteri:
En az 5 örnek qualitative comparison.
```

---

# FAZ 22 — Reproducibility ve Cleanup

```text
PROJECT_PLAN.md ve tüm repository'yi incele.
Şu anda yalnızca FAZ 22'yi uygula.

Amaç:
Projeyi temiz, reproducible ve taşınabilir hale getirmek.

Yapılacaklar:
1. Dead code temizle.
2. Hard-coded path'leri kaldır.
3. Config validation ekle.
4. README'yi güncelle.
5. Her faz için komut örnekleri ekle.
6. Seed kullanımını kontrol et.
7. Checkpoint resume test et.
8. MPS/CUDA/CPU portability kontrol et.
9. Unit/smoke testleri tek komutla çalıştır.
10. requirements güncelle.
11. data/outputs'un git'e girmediğini kontrol et.
12. docs/architecture.md ve docs/experiments.md oluştur.
13. Known limitations ve MacBook Pro M2 notları ekle.

Başarı kriteri:
Yeni clone sonrası README adımlarıyla proje ayağa kalkmalı.
```

---

# FAZ 23 — MIMIC-CXR'a Geçiş

```text
PROJECT_PLAN.md dosyasını oku.
Bu faza yalnızca IU X-Ray üzerinde baseline, GHFE, Mean Teacher ve RAMT çalışıyorsa geç.

Amaç:
Mevcut pipeline'ı MIMIC-CXR'a uyarlamak.

Yapılacaklar:
1. src/datasets/mimic_cxr.py oluştur.
2. Dataset-specific logic yalnız dataset katmanında olsun.
3. Model kodunu değiştirme.
4. MIMIC metadata/report yapısını parse et.
5. Official split varsa kullan.
6. Data leakage kontrolü yap.
7. İlk test küçük subset ile olsun.
8. M2 üzerinde full training yapma.
9. Küçük subset ile DataLoader, forward, generation ve evaluation smoke test yap.
10. Full CUDA training için configs/ramt_cuda.yaml oluştur.
11. Device farkı yalnız config/device helper üzerinden yönetilsin.

Başarı kriteri:
MIMIC-CXR küçük subset aynı pipeline ile çalışmalı.
```

---

# Önerilen Uygulama Sırası

```text
FAZ 0  Environment
FAZ 1  IU X-Ray Parser
FAZ 2  Split + Tokenizer
FAZ 3  Dataset/DataLoader
FAZ 4  DenseNet121
FAZ 5  Transformer + Baseline
FAZ 6  Baseline Training
FAZ 7  NLG Metrics
FAZ 8  Clinical Metrics
FAZ 9  Semantic Embedding
FAZ 10 Disease Graph
FAZ 11 Graph Embedding
FAZ 12 GHFE
FAZ 13 GHFE Ablation
FAZ 14 Mean Teacher + EMA
FAZ 15 Semi-supervised Batch
FAZ 16 Report Consistency
FAZ 17 Feature Consistency
FAZ 18 Full RAMT
FAZ 19 RAMT Evaluation
FAZ 20 Sensitivity Analysis
FAZ 21 Qualitative Analysis
FAZ 22 Cleanup/Reproducibility
FAZ 23 MIMIC-CXR
```

---

# Her Fazdan Önce Verilecek Kısa Prompt

```text
Önce PROJECT_PLAN.md ve RAMT_CODEX_PHASE_PROMPTS.md dosyalarını oku.
Mevcut repository durumunu incele.
Sadece istediğim fazı uygula; sonraki faza geçme.
Mevcut çalışan davranışı koru ve M2/MPS uyumluluğunu bozma.

İş sonunda:
1. değişen dosyaları,
2. çalıştırılan testleri,
3. elde edilen çıktıları,
4. kalan TODO'ları
özetle.
```

---

# Ana Prensip

Codex'in bütün sistemi tek seferde yazmasına izin verme.

```text
küçük
→ test edilebilir
→ ölçülebilir
→ geri alınabilir
→ fazlar
```

şeklinde ilerle.

RAMT çok bileşenli bir sistemdir:

```text
CNN
+ Transformer
+ Knowledge Graph
+ Semantic Embedding
+ Mean Teacher
+ Semi-Supervised Loss
```

Bu nedenle her bileşen ayrı doğrulanmadan full sisteme geçilmemelidir.
