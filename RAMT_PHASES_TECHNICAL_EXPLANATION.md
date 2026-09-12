# RAMT Projesi — Faz Faz Teknik Açıklama Rehberi

> Bu doküman, RAMT Medical Report Generation projesindeki her fazın **ne yaptığını**, **neden gerekli olduğunu**, kullanılan **teknik kavramların ne anlama geldiğini** ve ilgili komutun **neyi test ettiğini** açıklar.

## Genel Mimari

```text
Chest X-Ray
   ↓
DenseNet121
   ↓
Visual Features (Vf)
   ├───────────────┐
   │               │
   ↓               ↓
Graph Embedding    Semantic Embedding
(Vg)               (Vs)
   │               │
   └───────┬───────┘
           ↓
         GHFE
           ↓
   Hybrid Features
           ↓
     Transformer
           ↓
    Medical Report
```

Semi-supervised tarafta:

```text
                    X-Ray
                      │
          ┌───────────┴───────────┐
          │                       │
       Student                 Teacher
          │                       │
          └──────── EMA ──────────┘
```

Teacher doğrudan gradient ile eğitilmez. Student ağırlıklarının **EMA (Exponential Moving Average)** sürümüdür.

---

# Faz 0 — Ortam ve Device

**Amaç:** Python/PyTorch ortamının ve MacBook Pro M2 üzerindeki MPS hızlandırmasının çalıştığını doğrulamak.

**Komut:**
```bash
python scripts/smoke_test_device.py
```

Bu fazda model veya veri yoktur. Yalnızca Python, PyTorch, device seçimi ve tensor'ın seçilen cihaza taşınması kontrol edilir.

### Teknik kavramlar

- **Device:** Tensor ve modelin hangi donanımda çalıştığını belirtir.
- **CPU:** Genel amaçlı işlemci.
- **CUDA:** NVIDIA GPU hızlandırma platformu.
- **MPS:** Apple Silicon GPU'larını PyTorch ile kullanmayı sağlayan Metal Performance Shaders backend'i.
- **Smoke test:** Bir bileşenin ayrıntılı doğruluğunu değil, temel olarak çalışıp çalışmadığını sınayan küçük test.

MacBook Pro M2 için beklenen ana device `mps`'dir.

---

# Faz 1 — IU X-Ray İndirme ve Hazırlama

**Amaç:** Ham IU X-Ray görüntülerini ve radyoloji raporlarını modelin kullanabileceği `image ↔ report` eşleşmelerine dönüştürmek.

**Komut:**
```bash
python scripts/download_iu_xray.py && python scripts/prepare_iu_xray.py
```

Akış:

```text
IU X-Ray
↓
Images + XML Reports
↓
XML Parsing
↓
FINDINGS / IMPRESSION
↓
Image-Report Matching
↓
reports.csv
```

### Teknik kavramlar

- **Dataset:** Eğitim ve değerlendirmede kullanılan veri topluluğu.
- **XML:** Yapısal metin formatı.
- **Parsing:** XML içinden gerekli alanları programatik olarak çıkarma.
- **FINDINGS:** Radyoloğun görüntüde gördüğü bulgular.
- **IMPRESSION:** Bulguların daha kısa klinik özeti/yorumu.
- **Study:** Bir hastaya ait belirli görüntüleme incelemesi; bir study birden fazla görüntü içerebilir.

Beklenen çıktı:

```text
data/processed/reports.csv
```

Örnek kolonlar:

```text
study_id
image_id
image_path
findings
impression
target_report
```

---

# Faz 2 — Split ve Tokenizer

**Amaç:** Veriyi train/validation/test olarak ayırmak ve rapor metnini modelin kullanabileceği sayısal token dizilerine dönüştürmek.

**Komut:**
```bash
python scripts/create_splits.py
```

### Teknik kavramlar

- **Train set:** Modelin ağırlıklarını öğrendiği veri.
- **Validation set:** Training sırasında genelleme davranışını kontrol etmek için kullanılır.
- **Test set:** Nihai performans değerlendirmesi için ayrılır.
- **Data leakage:** Test/validation bilgisinin training sürecine sızması.
- **Tokenizer:** Metni token'lara ve token ID'lerine çeviren bileşen.
- **Vocabulary:** Modelin bildiği token/kelime sözlüğü.
- **`<PAD>`:** Cümleleri aynı uzunluğa getirmek için padding token.
- **`<BOS>`:** Sequence başlangıcı.
- **`<EOS>`:** Sequence sonu.
- **`<UNK>`:** Vocabulary dışında kalan token.

Örnek:

```text
no pleural effusion
↓
["no", "pleural", "effusion"]
↓
[12, 43, 89]
```

---

# Faz 3 — Dataset / DataLoader

**Amaç:** Diskteki image ve report'ları PyTorch batch'leri olarak modele beslemek.

**Komut:**
```bash
python scripts/smoke_test_dataloader.py
```

### Teknik kavramlar

- **PyTorch Dataset:** Tek bir örneğin nasıl yükleneceğini tanımlar.
- **DataLoader:** Dataset örneklerini batch halinde üretir.
- **Batch:** Modelin aynı anda işlediği örnek grubu.
- **Tensor:** PyTorch'un çok boyutlu sayısal veri yapısı.
- **Tensor shape:** Tensor'ın boyutlarını gösterir.

Örneğin:

```text
[B, C, H, W] = [4, 3, 224, 224]
```

Burada:
- `B`: batch
- `C`: channel
- `H`: height
- `W`: width

---

# Faz 4 — DenseNet121 Encoder

**Amaç:** X-Ray görüntüsünü anlamlı görsel feature map'e dönüştürmek.

**Komut:**
```bash
python scripts/smoke_test_visual_encoder.py
```

Akış:

```text
X-Ray
↓
DenseNet121
↓
Feature Map (Vf)
```

### Teknik kavramlar

- **Encoder:** Ham input'u daha anlamlı bir representation'a dönüştüren model bölümü.
- **CNN:** Convolutional Neural Network; görüntülerde lokal pattern, edge, texture ve şekilleri öğrenir.
- **DenseNet121:** 121 katmanlı CNN mimarisi.
- **Feature map:** CNN'in ürettiği görsel özellik tensor'ı.
- **Pretrained:** Modelin daha önce büyük bir dataset üzerinde eğitilmiş olması.

Örnek çıktı:

```text
[B, 1024, H, W]
```

Buradaki `1024`, feature channel sayısıdır.

---

# Faz 5 — Transformer Baseline

**Amaç:** İlk çalışan `X-Ray → Report` modelini kurmak.

**Komut:**
```bash
python scripts/smoke_test_baseline.py
```

Akış:

```text
Image
↓
DenseNet121
↓
Visual Features
↓
Transformer Decoder
↓
Report Tokens
```

### Teknik kavramlar

- **Transformer:** Attention tabanlı sequence modelleme mimarisi.
- **Decoder:** Önceki token'ları ve image feature'larını kullanarak sonraki token'ı üretir.
- **Attention:** Modelin hangi feature veya token'a daha fazla odaklanacağını öğrenmesi.
- **Teacher forcing:** Training sırasında decoder'a önceki gerçek token'ın verilmesi.
- **Causal mask:** Decoder'ın gelecekteki token'ları görmesini engeller.

Örnek generation:

```text
<BOS>
↓
no
↓
pleural
↓
effusion
↓
<EOS>
```

---

# Faz 6 — Baseline Training

**Amaç:** Baseline modelinin gerçek anlamda öğrenebildiğini doğrulamak.

**Komut:**
```bash
python scripts/train_baseline.py --epochs 1 --max-train-batches 1 --max-val-batches 1
```

Bu komut tam eğitim değildir; training pipeline smoke testidir.

### Teknik kavramlar

- **Epoch:** Modelin train dataset'i bir kez görmesi.
- **Forward pass:** Input'un modelden geçirilip output üretilmesi.
- **Loss:** Tahmin ile gerçek hedef arasındaki hata.
- **Cross Entropy:** Doğru token olasılığını artırmak için kullanılan loss.
- **Backpropagation:** Loss'tan geriye doğru gradient hesaplama.
- **Gradient:** Parametrenin loss'u hangi yönde değiştirdiğini gösterir.
- **Optimizer:** Gradient'ları kullanarak model ağırlıklarını günceller.
- **Validation loss:** Modelin görmediği validation verisindeki hata.

---

# Faz 7 — NLG Metrics

**Amaç:** Generated report ile ground truth report arasındaki dil benzerliğini ölçmek.

**Komut:**
```bash
python scripts/evaluate.py --max-batches 2
```

### Teknik kavramlar

- **NLG:** Natural Language Generation.
- **BLEU-1:** Tek kelimelik n-gram eşleşmeleri.
- **BLEU-2:** İkili token dizileri.
- **BLEU-3:** Üçlü diziler.
- **BLEU-4:** Dörtlü diziler.
- **METEOR:** Precision/recall ve kelime eşleşmelerini daha dengeli değerlendiren metrik.
- **ROUGE-L:** Longest Common Subsequence tabanlı benzerlik metriği.

Önemli:

```text
Yüksek NLG skoru ≠ kesin klinik doğruluk
```

Örneğin:

```text
No pneumothorax
```

ve

```text
Pneumothorax
```

kelime olarak benzer ama klinik olarak zıttır.

---

# Faz 8 — Clinical Evaluation

**Amaç:** Generated report'un klinik olarak ne kadar doğru olduğunu ölçmek.

**Komut:**
```bash
python scripts/evaluate_clinical.py
```

Akış:

```text
Generated Report
↓
Clinical Label Extraction
↓
Disease/Observation Labels
↓
Ground Truth ile karşılaştırma
```

### Teknik kavramlar

- **Clinical label:** Rapordan çıkarılan bulgu/hastalık etiketi.
- **TP:** Model var dedi, gerçekten var.
- **FP:** Model var dedi, gerçekte yok.
- **FN:** Gerçekte var, model kaçırdı.
- **Precision:** `TP / (TP + FP)`
- **Recall:** `TP / (TP + FN)`
- **F1:** Precision ve Recall'un harmonik ortalaması.

Medical report generation için bu faz çok önemlidir çünkü sadece dil benzerliği yeterli değildir.

---

# Faz 9 — Semantic Embedding

**Amaç:** Visual feature'a tıbbi kavram/terim bilgisini eklemek.

**Komut:**
```bash
python scripts/smoke_test_semantic_embedding.py
```

Akış:

```text
Vf
↓
Medical Term Prediction
↓
Top-K Terms
↓
Term Embeddings
↓
Semantic Feature (Vs)
```

### Teknik kavramlar

- **Semantic:** Bir feature'ın taşıdığı anlam.
- **Embedding:** Bir kelime veya kavramın dense vector olarak temsil edilmesi.
- **Top-K:** En yüksek olasılıklı K terimin seçilmesi.

Örnek:

```text
Effusion       0.82
Edema          0.73
Atelectasis    0.68
```

K=3 ise bu üç terim seçilir.

Çıktı:

```text
Vs
```

---

# Faz 10 — Disease Graph

**Amaç:** Hastalıklar ve patolojik bulgular arasındaki ilişkileri graph olarak temsil etmek.

**Komut:**
```bash
python scripts/build_disease_graph.py
```

### Teknik kavramlar

- **Graph:** Node ve edge'lerden oluşan ilişki yapısı.
- **Node:** Disease/clinical observation.
- **Edge:** İki node arasındaki ilişki.
- **Edge weight:** İlişkinin gücü.
- **Co-occurrence:** İki bulgunun aynı raporda birlikte görülme sıklığı.

Örnek:

```text
Edema ───── Atelectasis
       └──── Pleural Effusion
```

Graph, modele "hangi bulgular birbiriyle ilişkili olabilir?" bilgisini verir.

### Projede disease graph nasıl hesaplanıyor?

Bu projedeki graph, yalnızca **train split raporlarından** oluşturulan bir
eş-oluşum (co-occurrence) grafiğidir. Validation ve test raporları graph
hesabına katılmaz.

14 CheXpert tarzı gözlem kümesi `O = {o_1, ..., o_14}` olsun. Her train raporu
`r`, `scripts/build_disease_graph.py` içindeki gözlem kalıplarıyla taranır ve
raporda bulunan gözlem kümesi aşağıdaki gibi elde edilir:

```text
M(r) = {o_i ∈ O | o_i için tanımlı terimlerden en az biri r raporunda geçiyor}
```

Bir raporda anormal bir gözlem ile birlikte `No Finding` bulunursa,
`No Finding` kümeden çıkarılır. Hiç gözlem bulunmayan raporlar ağırlık
normalizasyonuna katılmaz. Kullanılabilir rapor sayısı:

```text
U = Σ[r ∈ R_train] 1(|M(r)| > 0)
```

Bir gözlemin raporlardaki görülme sayısı:

```text
c_i = Σ[r ∈ R_train] 1(o_i ∈ M(r))
```

İki farklı gözlemin aynı raporda birlikte görülme sayısı:

```text
c_ij = Σ[r ∈ R_train] 1(o_i ∈ M(r) ve o_j ∈ M(r)),  i ≠ j
```

Projede kullanılan kenar ağırlığı:

```text
w_ij = c_ij / max(U, 1)
```

`τ`, `--edge-threshold` veya
`ghfe.graph.edge_threshold` ile belirlenen eşik olmak üzere adjacency matrisi:

```text
A_ij = w_ij,  w_ij ≥ τ ve i ≠ j ise
A_ij = 0,     w_ij < τ ve i ≠ j ise
A_ii = 1
```

Graph yönsüz olduğu için `A_ij = A_ji` olur. Köşegendeki `1` değerleri
self-loop'tur; her düğümün GCN içinde kendi bilgisini de korumasını sağlar.
`c_i` düğüm metadata'sı olarak, `A` matrisi ve kenar ağırlıkları ise
`data/processed/disease_graph.pt` içinde saklanır.

Örnek olarak `U=1000` kullanılabilir train raporunda `Pneumonia` ve
`Lung Opacity` birlikte 120 kez geçiyorsa:

```text
w(Pneumonia, Lung Opacity) = 120 / 1000 = 0.12
```

Bu değer klinik nedensellik veya anatomik komşuluk değildir. Yalnızca iki
gözlemin train raporlarında birlikte yazılma sıklığını gösterir. Terim çıkarımı
regex tabanlı bir MVP olduğundan negation, belirsizlik ve bağlamı tam olarak
çözmez; klinik labeler yerine kullanılamaz ve makaledeki preconstructed graph'ın
birebir yeniden üretimi değildir.

---

# Faz 11 — Graph Embedding

**Amaç:** Disease graph bilgisini neural network'ün kullanabileceği numeric feature haline getirmek.

**Komut:**
```bash
python scripts/smoke_test_graph_embedding.py
```

Akış:

```text
Vf
↓
Disease Projection
↓
Graph Nodes
↓
GCN
↓
Graph Feature (Vg)
```

### Teknik kavramlar

- **GCN:** Graph Convolutional Network.
- **Neighbor aggregation:** Bir node'un bağlı olduğu komşu node'lardan bilgi toplaması.
- **Graph embedding:** Graph bilgisinin dense numeric representation'ı.

CNN pixel komşuluklarını kullanırken GCN graph komşuluklarını kullanır.

### Adjacency normalizasyonu ve GCN formülleri

GCN'e verilmeden önce adjacency matrisi simetrik derece normalizasyonundan
geçirilir:

```text
D_ii = Σ_j A_ij
Â = D^(-1/2) A D^(-1/2)
```

Burada `D` derece matrisi, `Â` ise normalize edilmiş adjacency matrisidir.
Görüntü özelliği `Vf ∈ R^(B×C×H×W)` global average pooling ve doğrusal
projeksiyonla 14 düğüm özelliğine dönüştürülür. Öğrenilebilir düğüm embedding'i
`E` eklenerek başlangıç düğüm temsili hesaplanır:

```text
H^(0) = reshape(W_v · GAP(Vf)) + E
```

Projede iki yoğun GCN katmanı kullanılır:

```text
H^(1) = ReLU(W_1(Â H^(0)))
H^(2) = W_2(Â Dropout(H^(1)))
```

Uygulamada doğrusal projeksiyon `ÂH` çarpımından sonra çalışır; bias
`nn.Linear` katmanının parçasıdır. İkinci katmanın çıktısı graph node
feature'larını verir.

Graph bilgisini tekrar uzamsal görüntü temsiline taşımak için `Vf`,
`H×W` adet spatial token'a açılır. Her konumdaki query ile graph düğümleri
arasında scaled dot-product attention hesaplanır:

```text
Q = W_q · flatten_spatial(Vf)
S = Q (H^(2))^T / sqrt(d)
α = softmax(S, dim=node)
C = α H^(2)
```

`α ∈ R^(B×HW×14)`, her görüntü konumunun 14 graph düğümüne verdiği attention
ağırlıklarıdır. Son graph destekli görüntü özelliği:

```text
Vg = BatchNorm(Vf + reshape(W_c · C))
```

Qualitative görseldeki düğüm skorları, `α` değerlerinin uzamsal konumlar
üzerindeki ortalamasından gelir. Gösterilen kenarlar ise görüntüye özel yeniden
öğrenilmiş ilişkiler değil, train split'ten hesaplanan sabit `A` matrisinin
seçilen üst düğümler arasındaki değerleridir.

Çıktı:

```text
Vg
```

---

# Faz 12 — GHFE

**Amaç:** Visual, Graph ve Semantic feature'ları tek hybrid representation içinde birleştirmek.

**Komut:**
```bash
python scripts/smoke_test_ghfe.py
```

Akış:

```text
Vf = Visual
Vg = Graph
Vs = Semantic
       ↓
     Fusion
       ↓
   Vhybrid
```

### Teknik kavramlar

- **GHFE:** Graph-Guided Hybrid Feature Encoding.
- **Fusion:** Birden fazla feature kaynağını birleştirme.
- **Concatenation:** Tensor'ları feature dimension boyunca yan yana ekleme.

Örnek:

```text
Vf = 256
Vg = 256
Vs = 256
↓
Vhybrid = 768
```

---

# Faz 13 — GHFE Ablation

**Amaç:** GE ve SE bileşenlerinin gerçekten fayda sağlayıp sağlamadığını ölçmek.

**Komut:**
```bash
python scripts/run_ghfe_ablation.py
```

Deneyler:

```text
V
V + GE
V + SE
V + GE + SE
```

### Teknik kavramlar

- **Ablation study:** Modelden belirli bir bileşeni çıkarıp performans farkını inceleme.
- **Controlled comparison:** Diğer training ayarlarını aynı tutup yalnız ilgili bileşeni değiştirme.

Bu faz, "hangi modül katkı sağlıyor?" sorusuna cevap verir.

---

# Faz 14 — Mean Teacher + EMA

**Amaç:** Semi-supervised learning için Student ve Teacher modellerini oluşturmak.

**Komut:**
```bash
python scripts/smoke_test_mean_teacher.py
```

Akış:

```text
Student
   │
   └── EMA ──> Teacher
```

### Teknik kavramlar

- **Student:** Backpropagation ile doğrudan eğitilen model.
- **Teacher:** Student'ın EMA ile güncellenen stabil versiyonu.
- **EMA:** Exponential Moving Average.
- **`no_grad`:** Teacher tarafında gradient tutulmasını engeller.

Formül:

```text
theta_teacher =
alpha * theta_teacher
+
(1-alpha) * theta_student
```

Teacher optimizer ile değil EMA ile güncellenir.

---

# Faz 15 — Semi-Supervised Batch

**Amaç:** Labeled ve unlabeled örnekleri aynı training sisteminde kullanmak.

**Komut:**
```bash
python scripts/smoke_test_ramt_batch.py
```

Makale yaklaşımı:

```text
25% labeled
75% unlabeled
```

M2 için örnek:

```text
batch size = 4
1 labeled
3 unlabeled
```

### Teknik kavramlar

- **Labeled data:** Image + Ground Truth Report.
- **Unlabeled data:** Image var, ground truth report yok.
- **Semi-supervised learning:** Labeled ve unlabeled verinin birlikte kullanılması.
- **Dual augmentation:** Aynı image'in Student ve Teacher için iki farklı perturbation ile hazırlanması.

---

# Faz 16 — Report Consistency

**Amaç:** Student ve Teacher report prediction'larını birbirine yaklaştırmak.

**Komut:**
```bash
python scripts/smoke_test_report_consistency.py
```

### Teknik kavramlar

- **Consistency learning:** Aynı klinik anlamı taşıyan iki input versiyonunun benzer output üretmesi gerektiği fikri.
- **Probability distribution:** Modelin her token için ürettiği olasılıklar.
- **KL Divergence:** İki probability distribution arasındaki farkı ölçen fonksiyon.

Örnek:

```text
Student:
effusion 0.70
edema    0.20
other    0.10

Teacher:
effusion 0.80
edema    0.15
other    0.05
```

Bu fark:

```text
Lr
```

ile ölçülür.

---

# Faz 17 — Feature Consistency

**Amaç:** Student ve Teacher'ın yalnız final report'unu değil, intermediate feature representation'larını da yakınlaştırmak.

**Komut:**
```bash
python scripts/smoke_test_feature_consistency.py
```

### Teknik kavramlar

- **Intermediate feature:** Modelin final output'tan önceki iç representation'ı.
- **MSE:** Mean Squared Error; iki feature arasındaki doğrudan farkı ölçebilir.
- **Gram Matrix:** Feature'lar arasındaki correlation yapısını temsil eder.
- **Correlation representation:** Feature veya sample ilişkilerini temsil eden yapı.

Amaç:

```text
Student internal representation
≈
Teacher internal representation
```

---

# Faz 18 — Full RAMT

**Amaç:** Student, Teacher, GHFE ve tüm loss'ları tek training loop içinde birleştirmek.

**Komut:**
```bash
python scripts/train_ramt.py --epochs 1 --max-train-batches 1 --max-val-batches 1 --pretrained false
```

Toplam loss:

```text
L = Ls + lambda * (Lr + beta * Li)
```

Burada:

```text
Ls = Supervised Loss
Lr = Report Consistency
Li = Feature Consistency
```

### Teknik kavramlar

- **Lambda:** Unsupervised loss'un toplam loss üzerindeki etkisini belirler.
- **Ramp-up:** Training'in başında lambda'yı küçük tutup zamanla artırmak.
- **Beta:** Feature consistency ağırlığı.
- **Full training loop:** Forward, loss, backward, optimizer ve EMA update'in tek akışta birleşmesi.

Akış:

```text
Batch
↓
Student Forward
↓
Teacher Forward
↓
Ls + Lr + Li
↓
Total Loss
↓
Student Backward
↓
Optimizer Step
↓
EMA Teacher Update
```

---

# Faz 19 — RAMT Evaluation

**Amaç:** Full RAMT modelini baseline ve GHFE ile karşılaştırmak.

**Komut:**
```bash
python scripts/evaluate_ramt.py --max-batches 2
```

Karşılaştırma:

```text
Baseline
vs
GHFE
vs
RAMT
```

Metrikler:

```text
BLEU
METEOR
ROUGE-L
Precision
Recall
F1
```

Bu faz, eklenen karmaşıklığın gerçekten performans getirip getirmediğini gösterir.

---

# Faz 20 — Beta Sensitivity

**Amaç:** Feature consistency ağırlığı `beta` değiştikçe performansın nasıl değiştiğini incelemek.

**Komut:**
```bash
python scripts/run_beta_sensitivity.py
```

Örnek beta değerleri:

```text
0.05
0.2
1
5
20
```

### Teknik kavramlar

- **Hyperparameter:** Model tarafından öğrenilmeyen, dışarıdan verilen ayar.
- **Sensitivity analysis:** Bir hyperparameter değişiminin sonuç üzerindeki etkisini inceleme.

Amaç:

```text
beta çok küçük → Li etkisiz olabilir
beta uygun      → katkı sağlayabilir
beta çok büyük  → feature consistency training'i domine edebilir
```

---

# Faz 21 — Qualitative Analysis

**Amaç:** Modelin davranışını yalnız sayılarla değil gerçek örnekler üzerinden incelemek.

**Komut:**
```bash
python scripts/run_qualitative_analysis.py
```

Karşılaştırma:

```text
X-Ray
Ground Truth
Baseline Report
GHFE Report
RAMT Report
```

### Teknik kavramlar

- **Qualitative analysis:** Örnekleri insan gözüyle inceleme.
- **Hallucination:** Görüntüde olmayan bir bulgunun raporda üretilmesi.
- **Missed abnormality:** Gerçek bulgunun model tarafından kaçırılması.
- **Attention map:** Modelin görüntünün hangi bölgelerine odaklandığını gösteren görsel.

---

# Faz 22 — Reproducibility

**Amaç:** Projenin başka ortamda da aynı şekilde kurulabilir ve çalıştırılabilir olmasını doğrulamak.

**Komut:**
```bash
python scripts/verify_project.py
```

### Teknik kavramlar

- **Reproducibility:** Aynı code/config/data ile deneyin tekrar üretilebilmesi.
- **Seed:** Random süreçlerin tekrar edilebilirliğini artıran başlangıç değeri.
- **Checkpoint:** Model ve training state kaydı.
- **Config snapshot:** Deney ayarlarının kaydedilmiş kopyası.
- **Resume training:** Checkpoint'ten training'e devam etme.

Kontroller:

```text
hard-coded path var mı?
config çalışıyor mu?
MPS/CUDA/CPU uyumlu mu?
checkpoint yükleniyor mu?
testler geçiyor mu?
```

---

# Faz 23 — MIMIC-CXR Geçişi

**Amaç:** IU X-Ray üzerinde çalışan pipeline'ı daha büyük MIMIC-CXR dataset'ine taşımak.

**Komut:**
```bash
python scripts/smoke_test_mimic_cxr.py --synthetic
```

### Teknik kavramlar

- **Synthetic data:** Gerçek dataset'in formatını taklit eden yapay test verisi.
- **Dataset adapter:** Farklı dataset yapısını mevcut model interface'ine uyduran katman.
- **Scale-up:** Küçük dataset'te çalışan sistemi daha büyük ölçekte kullanma.

`--synthetic` burada model kalitesini ölçmez. Yalnız pipeline'ın yeni dataset formatını işleyebildiğini test eder.

---

# Tüm Fazların Bağlantısı

```text
0  Environment
↓
1  Raw IU X-Ray
↓
2  Split + Tokenizer
↓
3  Dataset/DataLoader
↓
4  DenseNet121
↓
5  Transformer Baseline
↓
6  Baseline Training
↓
7  NLG Evaluation
↓
8  Clinical Evaluation
↓
9  Semantic Embedding
↓
10 Disease Graph
↓
11 Graph Embedding
↓
12 GHFE
↓
13 Ablation
↓
14 Mean Teacher + EMA
↓
15 Semi-Supervised Batch
↓
16 Report Consistency
↓
17 Feature Consistency
↓
18 Full RAMT
↓
19 RAMT Evaluation
↓
20 Beta Sensitivity
↓
21 Qualitative Analysis
↓
22 Reproducibility
↓
23 MIMIC-CXR
```

---

# Kısa Referans Tablosu

| Faz | Amaç | Ana Kavram |
|---|---|---|
| 0 | Ortam | MPS, Device, Smoke Test |
| 1 | Veri | Dataset, XML Parsing |
| 2 | Veri bölme / metin | Split, Tokenizer, Vocabulary |
| 3 | Veri pipeline | Dataset, DataLoader, Batch |
| 4 | Görsel temsil | CNN, DenseNet121, Feature Map |
| 5 | Rapor üretimi | Transformer, Attention, Decoder |
| 6 | Öğrenme | Loss, Gradient, Backpropagation |
| 7 | Metin metriği | BLEU, METEOR, ROUGE |
| 8 | Klinik metrik | Precision, Recall, F1 |
| 9 | Tıbbi semantik | Embedding, Top-K |
| 10 | Hastalık ilişkileri | Graph, Node, Edge |
| 11 | Graph öğrenme | GCN, Graph Embedding |
| 12 | Hybrid feature | GHFE, Fusion |
| 13 | Katkı analizi | Ablation |
| 14 | Semi-supervised model | Mean Teacher, EMA |
| 15 | Veri stratejisi | Labeled / Unlabeled |
| 16 | Output tutarlılığı | KL Divergence |
| 17 | Feature tutarlılığı | MSE, Gram Matrix |
| 18 | Tam model | RAMT, Total Loss |
| 19 | Son değerlendirme | NLG + Clinical |
| 20 | Hyperparameter | Beta Sensitivity |
| 21 | Örnek analizi | Hallucination, Attention |
| 22 | Proje kalitesi | Reproducibility |
| 23 | Ölçekleme | MIMIC-CXR, Synthetic Test |

---

# Ana Öğrenme Mantığı

Bu projeyi sadece script listesi olarak düşünme. Fazlar şu soruları sırayla cevaplıyor:

```text
Veriyi nasıl hazırlıyorum?
↓
Metni modele nasıl anlatıyorum?
↓
Görüntüyü nasıl temsil ediyorum?
↓
Raporu nasıl üretiyorum?
↓
Model nasıl öğreniyor?
↓
Performansı nasıl ölçüyorum?
↓
Tıbbi bilgi nasıl ekleniyor?
↓
Disease ilişkileri nasıl kullanılıyor?
↓
Etiketsiz veri nasıl öğrenmeye katılıyor?
↓
Eklenen her modül gerçekten faydalı mı?
```

RAMT mimarisi bu parçaların birleşimidir.
