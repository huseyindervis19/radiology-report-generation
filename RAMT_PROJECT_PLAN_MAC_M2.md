# RAMT Medical Report Generation — MacBook Pro M2 Odaklı Proje Planı

> Amaç: **Semi-Supervised Medical Report Generation via Graph-Guided Hybrid Feature Consistency** makalesindeki yaklaşımı, Apple Silicon tabanlı **MacBook Pro M2** üzerinde geliştirilebilir ve test edilebilir şekilde adım adım yeniden kurmak.
>
> Ana yaklaşım: önce küçük çalışan sistem, sonra makale reproduction, sonra gerekirse CUDA tabanlı GPU sunucuya ölçekleme.

---

## 1. Genel Strateji

```text
IU X-Ray
   ↓
Dataset + Tokenizer
   ↓
DenseNet121 Encoder
   ↓
Küçük Transformer Decoder
   ↓
Baseline Report Generation
   ↓
Evaluation
   ↓
Semantic Embedding
   ↓
Graph Embedding
   ↓
GHFE
   ↓
Mean Teacher
   ↓
RAMT
```

Doğrudan full RAMT ile başlanmayacak.

---

## 2. MacBook Pro M2 Donanım Stratejisi

M2 üzerinde:

```text
CUDA ❌
MPS ✅
CPU ✅
```

Device seçimi:

```python
import torch

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
```

M2 üzerinde rahat yapılabilecekler:

```text
✅ IU X-Ray preprocessing
✅ XML/CSV parsing
✅ Tokenizer ve DataLoader
✅ DenseNet121 inference
✅ Küçük baseline training
✅ Küçük Transformer
✅ BLEU / METEOR / ROUGE
✅ Semantic Embedding
✅ Disease Graph
✅ Küçük GCN
✅ GHFE prototipi
✅ Mean Teacher prototipi
✅ Küçük batch RAMT
```

Ağır olabilecekler:

```text
⚠️ Full MIMIC-CXR training
⚠️ Büyük batch
⚠️ Büyük Transformer
⚠️ Student + Teacher + GHFE yüksek çözünürlükte
```

---

## 3. Teknoloji Stack

```text
Python 3.11
PyTorch
torchvision
timm
transformers
tokenizers
numpy
pandas
scikit-learn
Pillow
OpenCV
pydicom
nltk
rouge-score
NetworkX
PyYAML
TensorBoard
```

Graph fazında gerekirse:

```text
PyTorch Geometric
```

eklenecek.

> PyTorch Geometric ilk sprintte zorunlu değil. Apple Silicon uyumluluğu nedeniyle projeyi ilk günden PyG kurulumuna bağımlı hale getirme.

---

## 4. Repository Yapısı

```text
ramt-medical-report/
│
├── PROJECT_PLAN.md
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── baseline_m2.yaml
│   ├── ghfe_m2.yaml
│   └── ramt_m2.yaml
│
├── data/
│   ├── raw/
│   │   ├── images/
│   │   └── reports/
│   ├── processed/
│   │   └── reports.csv
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── src/
│   ├── datasets/
│   │   ├── iu_xray.py
│   │   └── mimic_cxr.py
│   ├── preprocessing/
│   │   ├── image.py
│   │   ├── report.py
│   │   └── tokenizer.py
│   ├── models/
│   │   ├── visual_encoder.py
│   │   ├── transformer_decoder.py
│   │   ├── baseline.py
│   │   ├── ghfe/
│   │   │   ├── graph_embedding.py
│   │   │   ├── semantic_embedding.py
│   │   │   └── ghfe.py
│   │   └── ramt/
│   │       ├── student.py
│   │       ├── teacher.py
│   │       └── ema.py
│   ├── losses/
│   │   ├── supervised.py
│   │   ├── report_consistency.py
│   │   └── feature_consistency.py
│   ├── metrics/
│   │   ├── nlg.py
│   │   └── clinical.py
│   ├── training/
│   │   ├── baseline_trainer.py
│   │   └── ramt_trainer.py
│   └── utils/
│       ├── device.py
│       ├── seed.py
│       ├── checkpoint.py
│       └── logger.py
│
├── scripts/
│   ├── prepare_iu_xray.py
│   ├── create_splits.py
│   ├── train_baseline.py
│   ├── train_ghfe.py
│   ├── train_ramt.py
│   └── evaluate.py
│
├── checkpoints/
└── outputs/
    ├── generated_reports/
    ├── metrics/
    └── visualizations/
```

---

## 5. Python Ortamı

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch torchvision
```

Kontrol:

```python
import torch
print(torch.__version__)
print(torch.backends.mps.is_available())
```

Beklenen:

```text
True
```

---

## 6. requirements.txt — İlk Sürüm

```text
torch
torchvision
timm
transformers
tokenizers
numpy
pandas
scikit-learn
Pillow
opencv-python
pydicom
nltk
rouge-score
networkx
tqdm
pyyaml
tensorboard
```

PyTorch Geometric daha sonra eklenecek.

---

## 7. M2 İçin İlk Model Ayarları

### Görüntü boyutu

Başlangıç:

```text
224 × 224
```

Daha sonra:

```text
320 × 320
```

denenebilir.

İlk aşamada 512×512 kullanma.

### Encoder

```text
DenseNet121
```

### Transformer

İlk sürüm:

```yaml
decoder:
  d_model: 256
  nhead: 4
  num_layers: 2
  dim_feedforward: 512
  dropout: 0.1
```

### Sequence length

```text
max_length = 80
```

ile başla.

---

## 8. Batch Size ve Bellek

Baseline:

```text
batch_size = 4
```

Stabil ise:

```text
8
```

dene.

RAMT:

```text
batch_size = 2 veya 4
```

ile başla.

Çünkü aynı anda:

```text
Student
+
Teacher
+
GHFE
```

bellekte olacak.

---

## 9. Gradient Accumulation

Örnek:

```text
physical batch = 4
accumulation_steps = 4
effective batch = 16
```

Pseudo-code:

```python
loss = loss / accumulation_steps
loss.backward()

if (step + 1) % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()
```

---

## 10. Mixed Precision

İlk sürümde MPS üzerinde:

```text
float32
```

kullan.

`torch.cuda.amp` doğrudan kullanılmamalı.

Önce correctness, sonra hız optimizasyonu.

---

# FAZ 1 — IU X-Ray Dataset

## 11. Raw Data

```text
data/raw/
├── images/
└── reports/
```

İlk hedef:

```text
image + report
```

pair üretmek.

XML report'tan:

```text
FINDINGS
IMPRESSION
```

çıkar.

Target report:

```text
FINDINGS + IMPRESSION
```

FINDINGS boşsa yalnız IMPRESSION kullanılabilir.

---

## 12. reports.csv

```csv
study_id,image_id,image_path,findings,impression,target_report
```

Bir report birden fazla görüntü içeriyorsa ilk MVP'de:

```text
tek frontal image
```

kullan.

Multi-view daha sonra.

---

## 13. Split

İlk yaklaşım:

```text
Train 70%
Validation 20%
Test 10%
```

Aynı study farklı split'lere girmemeli.

---

# FAZ 2 — Report Preprocessing

## 14. Preprocessing

```text
lowercase
whitespace normalize
empty report filtering
```

Medikal negation kesinlikle korunmalı.

Yanlış:

```text
"No pneumothorax" → "pneumothorax"
```

Doğru:

```text
"No pneumothorax" → "no pneumothorax"
```

---

## 15. Word-Level Tokenizer

Özel token'lar:

```text
<PAD>
<BOS>
<EOS>
<UNK>
```

İlk reproduction için word-level tokenizer yeterlidir.

---

# FAZ 3 — Dataset / DataLoader

## 16. Dataset Output

```python
{
    "image": Tensor,
    "input_ids": Tensor,
    "target_ids": Tensor,
    "raw_report": str,
    "study_id": str
}
```

Mac'te ilk test:

```text
num_workers = 0
```

Daha sonra:

```text
num_workers = 2
```

denenebilir.

---

# FAZ 4 — Baseline

## 17. Mimari

```text
Image
  ↓
DenseNet121
  ↓
Vf
  ↓
Transformer Decoder
  ↓
Report
```

Bu aşamada:

```text
GE yok
SE yok
GHFE yok
Teacher yok
```

---

## 18. DenseNet121

ImageNet pretrained.

Classifier head kaldırılacak.

Feature map korunmalı:

```text
[B, 1024, H, W]
```

İlk training'de encoder tamamen freeze edilebilir:

```text
DenseNet frozen
Transformer trainable
```

Daha sonra:

```text
last DenseNet block trainable
```

yapılabilir.

---

## 19. Baseline Config

```yaml
device: auto

image:
  size: 224

model:
  encoder: densenet121
  pretrained: true
  freeze_encoder: true

decoder:
  d_model: 256
  nhead: 4
  num_layers: 2
  dim_feedforward: 512
  dropout: 0.1

training:
  batch_size: 4
  accumulation_steps: 4
  epochs: 10
  lr_decoder: 0.0001
  lr_encoder: 0.00001
```

---

# FAZ 5 — Evaluation

## 20. NLG Metrics

```text
BLEU-1
BLEU-2
BLEU-3
BLEU-4
METEOR
ROUGE-L
```

## 21. Clinical Metrics

```text
Precision
Recall
F1
```

NLG ve clinical metric ayrı raporlanmalı.

---

# FAZ 6 — Semantic Embedding

## 22. Akış

```text
Vf
 ↓
Medical Term Classifier
 ↓
Term Probabilities
 ↓
Top-K
 ↓
Medical Term Embeddings
 ↓
Attention
 ↓
Vs
```

İlk MVP:

```text
K = 3
```

ve 14 clinical observation ile başlanabilir.

---

# FAZ 7 — Disease Knowledge Graph

## 23. İlk Graph

M2 için önce:

```text
NetworkX
```

ile graph oluştur.

Nodes:

```text
clinical observations
```

Edges:

```text
co-occurrence
```

İlk graph dosyaları:

```text
data/processed/disease_graph.graphml
data/processed/disease_graph.pt
```

---

## 24. Graph Embedding

İlk MVP:

```text
2-layer GCN
hidden_dim = 128
```

PyTorch Geometric kurulumu problem çıkarırsa önce basit PyTorch graph operasyonuyla prototip yap.

---

# FAZ 8 — GHFE

## 25. Fusion

```text
Vf + Vg + Vs
```

concat.

M2 memory için gerekirse projection:

```text
Vf: 1024 → 256
Vg: 1024 → 256
Vs: 1024 → 256
```

sonra:

```text
concat → 768
```

İlk MVP'de bu kullanılabilir.

---

# FAZ 9 — Mean Teacher

## 26. Student / Teacher

Başlangıç:

```python
teacher.load_state_dict(student.state_dict())
```

Teacher:

```text
optimizer almaz
gradient almaz
```

Teacher forward:

```python
with torch.no_grad():
    teacher_output = teacher(...)
```

---

## 27. EMA

```text
theta_teacher =
alpha * theta_teacher
+
(1-alpha) * theta_student
```

Başlangıç:

```text
ema_alpha = 0.99
```

ile test edilebilir.

---

# FAZ 10 — Semi-Supervised Batch

## 28. Oran

Paper yaklaşımına yakın:

```text
25% labeled
75% unlabeled
```

M2 için fiziksel batch 4 ise:

```text
1 labeled
3 unlabeled
```

ile başlanabilir.

---

## 29. Augmentation

Aynı image için:

```text
Student view
Teacher view
```

oluştur.

Kullan:

```text
small rotation
translation
horizontal flip
```

Aşırı augmentation yapma.

---

# FAZ 11 — RAMT Losses

## 30. Supervised Loss

```text
Ls = Cross Entropy
```

yalnız labeled report için.

## 31. Report Consistency

```text
Lr = KL(Student logits, Teacher logits)
```

Teacher output detach/no_grad.

## 32. Feature Consistency

İlk MVP:

```text
MSE(Student features, Teacher features)
```

Paper reproduction aşamasında:

```text
Gram matrix / correlation representation
```

uygulanacak.

## 33. Total Loss

```text
L = Ls + lambda * (Lr + beta * Li)
```

Başlangıç:

```text
beta = 0.2
```

---

## 34. Lambda Ramp-Up

```text
lambda(t) = exp(-5 * (1 - t/T)^2)
```

İlk epoch'larda düşük, sonra 1'e yaklaşır.

---

# FAZ 12 — RAMT M2 Config

```yaml
device: auto

image:
  size: 224

training:
  batch_size: 4
  accumulation_steps: 4
  epochs: 15

semi_supervised:
  labeled_ratio: 0.25
  beta: 0.2
  ema_alpha: 0.99
  rampup_epochs: 5

memory:
  teacher_no_grad: true
  freeze_encoder_initially: true
```

---

## 35. MPS Out-of-Memory Olursa

Sırayla:

```text
1. batch 4 → 2
2. image 224 → 192
3. d_model 256 → 128
4. transformer layer 2 → 1
5. encoder freeze
6. accumulation_steps artır
7. GHFE projection dimension küçült
```

---

# FAZ 13 — Ablation

Minimum:

```text
EXP-01 Visual Only
EXP-02 V + GE
EXP-03 V + SE
EXP-04 Full GHFE
EXP-05 Mean Teacher w/o GHFE
EXP-06 Full RAMT
EXP-07 Full Supervised GHFE
```

Sensitivity:

```text
beta = 0.05
beta = 0.2
beta = 1
beta = 5
beta = 20
```

---

# FAZ 14 — MIMIC-CXR

Şu şartlar tamamlanmadan geçme:

```text
✅ IU parser
✅ Baseline
✅ Evaluation
✅ Semantic
✅ Graph
✅ GHFE
✅ Mean Teacher
✅ RAMT 1 epoch
```

MIMIC-CXR full training için GPU server tercih edilir.

Kod device-agnostic olmalı:

```text
M2 → mps
GPU server → cuda
```

Kod değişmemeli, yalnız config değişmeli.

---

# 36. Sprint Planı

## Sprint 1

```text
Environment
IU X-Ray parser
reports.csv
Split
Tokenizer
Dataset
DataLoader
MPS device helper
```

## Sprint 2

```text
DenseNet121
Transformer
Baseline
```

## Sprint 3

```text
Training
Generation
NLG evaluation
Clinical evaluation
```

## Sprint 4

```text
Semantic Embedding
```

## Sprint 5

```text
Disease Graph
Graph Embedding
```

## Sprint 6

```text
GHFE
Ablation
```

## Sprint 7

```text
Student
Teacher
EMA
```

## Sprint 8

```text
Report consistency
Feature consistency
Lambda ramp-up
Full RAMT
```

---

# 37. Codex İçin İlk Görev

```text
PROJECT_PLAN.md dosyasını oku.

Bu proje Apple Silicon MacBook Pro M2 üzerinde geliştirilecek.

Şu anda yalnız Sprint 1'i uygula.

Henüz model, GHFE veya RAMT kodu yazma.

Yapılacaklar:

1. Python 3.11 proje yapısını oluştur.
2. requirements.txt hazırla.
3. CUDA > MPS > CPU device helper yaz.
4. IU X-Ray raw klasörlerini oluştur.
5. XML report parser yaz.
6. reports.csv üretme scriptini yaz.
7. study-level train/val/test split yaz.
8. word-level tokenizer yaz.
9. PyTorch IU X-Ray Dataset oluştur.
10. DataLoader smoke test yaz.
11. macOS için ilk DataLoader testinde num_workers=0 kullan.
12. Tensor shape'lerini logla.

Sprint sonunda şu çıktı görülmeli:

Device: mps
Batch image shape: [B, C, H, W]
Batch token shape: [B, L]
Raw report example: ...

Bu başarı kriterleri tamamlanmadan Sprint 2'ye geçme.
```

---

# 38. Codex İçin M2 Kuralları

1. CUDA hard-code edilmemeli.
2. `torch.cuda.*` zorunlu kullanılmamalı.
3. MPS desteklenmeli.
4. CPU fallback olmalı.
5. İlk DataLoader `num_workers=0`.
6. Büyük batch varsayılmamalı.
7. Image size config olmalı.
8. Transformer boyutu config olmalı.
9. Encoder freeze desteklenmeli.
10. Gradient accumulation desteklenmeli.
11. Teacher `no_grad` çalışmalı.
12. Full MIMIC training lokal varsayılmamalı.
13. Her faz için smoke test olmalı.
14. MPS üzerinde unsupported operation çıkarsa anlaşılır hata/log üretmeli.
15. Paper-perfect ve MVP implementasyonları kodda açıkça ayrılmalı.

---

# 39. Definition of Done

MacBook Pro M2 üzerinde en az:

```text
✅ IU X-Ray preprocessing
✅ Dataset/DataLoader
✅ DenseNet121 baseline
✅ Küçük Transformer report generation
✅ BLEU / METEOR / ROUGE
✅ Clinical Precision / Recall / F1
✅ Semantic Embedding
✅ Disease Graph
✅ Graph Embedding
✅ GHFE
✅ Mean Teacher
✅ EMA
✅ Report consistency
✅ Feature consistency
✅ Full RAMT forward/backward
✅ Small-scale training
✅ Ablation
```

çalışmalıdır.

---

# 40. Son Ana Kural

Bu proje MacBook Pro M2 üzerinde geliştirildiği için ilk hedef:

> Paper'daki büyük eğitim ayarlarını birebir kopyalamak değil, mimariyi küçük ölçekte doğru ve modüler şekilde kurmaktır.

Daha sonra aynı kod:

```text
MPS → CUDA
IU X-Ray → MIMIC-CXR
Small model → Paper-scale model
```

şeklinde ölçeklenebilir.
