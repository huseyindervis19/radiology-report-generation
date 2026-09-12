# RAMT Makalesi ve M2-Uyumlu Uygulama: Kapsamlı İnceleme Raporu

**İncelenen çalışma:** Semi-Supervised Medical Report Generation via Graph-Guided Hybrid Feature Consistency

**Yazarlar:** Ke Zhang, Hanliang Jiang, Jian Zhang, Qingming Huang, Jianping Fan, Jun Yu ve Weidong Han

**Yayın:** IEEE Transactions on Multimedia, Cilt 26, 2024, s. 904-915

**DOI:** 10.1109/TMM.2023.3273390

**Yerel uygulama:** RAMT Medical Report Generation repository'si

**Rapor tarihi:** 11 Eylül 2026
**Rapor türü:** Makale incelemesi, yöntem analizi, yerel uygulama değerlendirmesi ve sonuç karşılaştırması

---

## Yönetici özeti

İncelenen makale, eşleştirilmiş radyoloji görüntüsü-rapor verisinin sınırlı
olduğu durumda etiketsiz radyoloji görüntülerinden de yararlanmayı amaçlayan
Relation-Aware Mean Teacher (RAMT) yöntemini önermektedir. RAMT, öğrenci
(student) ve üstel hareketli ortalamayla güncellenen öğretmen (EMA teacher)
ağlarını bir araya getirir. Modelin görüntü encoder'ı, Graph-guided Hybrid
Feature Encoding (GHFE) modülüyle güçlendirilir. GHFE; doğrudan görsel
özellikleri, hastalık grafiğinden gelen graph embedding'i ve tıbbi terimlerden
gelen semantic embedding'i birleştirir. Bu birleşik temsil Transformer tabanlı
decoder tarafından radyoloji raporuna dönüştürülür.

Bu repository'de makalenin ana fikirleri Apple M2 Pro ve 16 GB birleşik bellekte
çalışacak biçimde yeniden uygulanmıştır. Sistem IU X-Ray üzerinde çalışmakta,
DenseNet121 ile `1024 x 7 x 7` görsel özellik çıkarmakta, 14 CheXpert tarzı
gözlemden oluşturulan train-split eş-oluşum grafiğini kullanmakta ve raporu
standart Transformer decoder ile üretmektedir. Fiziksel batch 4, labeled ve
unlabeled dağılımı 1+3, gradient accumulation 16 olduğunda effective batch 64
elde edilmiştir.

Yerel uygulamanın en iyi değerlendirilen RAMT teacher checkpoint'i epoch 36'dır.
383 test örneğinde BLEU-1 `0.295`, BLEU-4 `0.128`, METEOR `0.307` ve
ROUGE-L `0.321` elde edilmiştir. Makalenin IU X-Ray RAMT sonucu sırasıyla
`0.480`, `0.159`, `0.196` ve `0.368` değerlerini bildirmektedir. Yerel
sonuç BLEU ve ROUGE-L bakımından makalenin gerisindedir. METEOR'un makaleden
çok yüksek olması, tek başına üstünlük olarak yorumlanmamalıdır; tokenizer,
normalizasyon veya metric implementation farkı olasılığı yüksektir.

Bu çalışma bir segmentasyon sistemi değildir. Üretilen renkli attention haritası
bir hastalığın piksel sınırlarını göstermez. Harita, seçilen graph düğümü ile
DenseNet'in 49 uzamsal görüntü konumu arasındaki attention ağırlıklarının
görselleştirilmiş halidir. Ana model çıktısı hastalık maskesi veya doğrulanmış
tanı sınıfı değil, metinsel radyoloji raporudur.

Sonuç olarak repository, RAMT ve GHFE ilkelerini gerçekleştiren çalışan,
test edilebilir ve M2-uyumlu bir araştırma prototipidir. Ancak makaledeki 20
düğümlü önceden hazırlanmış disease graph, MIMIC üzerinde pretrained semantic
space, aynı veri split'i, aynı optimizer/scheduler, aynı clinical labeler ve
aynı metrik pipeline'ı henüz birebir yeniden üretilmediği için çalışma
“tam reprodüksiyon” olarak değil, “makale ilkelerini izleyen kaynak-kısıtlı MVP
uyarlaması” olarak sunulmalıdır.

---

## 1. Araştırma problemi

### 1.1 Medical report generation nedir?

Medical report generation, bir radyoloji görüntüsünden doğal dilde klinik rapor
üretme problemidir. Sistem bir göğüs röntgeni alır ve görüntüdeki normal veya
anormal bulguları tarif eden bir metin üretmeye çalışır.

```text
Girdi:  Göğüs X-ray görüntüsü
Çıktı:  "The lungs are clear. No pleural effusion or pneumothorax..."
```

Bu görev klasik görüntü sınıflandırmasından daha zordur. Model yalnızca
`Pneumonia: pozitif` demek yerine bulgunun türünü, konumunu, şiddetini,
birlikte görülen diğer bulguları ve normal anatomik yapıları tutarlı bir metin
halinde ifade etmelidir.

### 1.2 Makalenin ele aldığı iki temel sorun

Makale iki temel motivasyon üzerinde durmaktadır:

1. **Etiketli veri azlığı:** Radyoloji raporu üretmek uzmanlık gerektirir.
   Görüntü-rapor eşleştirmelerinin hazırlanması maliyetli, zaman alıcı ve
   gizlilik kurallarına tabidir.
2. **Bulgular arası ilişkilerin ihmal edilmesi:** Akciğer opasitesi, efüzyon,
   atelektazi veya ödem gibi yerel patolojik değişiklikler birbirinden tamamen
   bağımsız değildir. Bu ilişkiler rapor üretiminde yararlı ön bilgi olabilir.

RAMT birinci sorunu semi-supervised Mean Teacher ile, ikinci sorunu GHFE ve
disease knowledge graph ile ele almaktadır.

### 1.3 Araştırma sorusu

Temel araştırma sorusu şu şekilde ifade edilebilir:

> Yalnızca sınırlı sayıda görüntü-rapor çifti kullanırken etiketsiz radyoloji
> görüntülerinden ve bulgular arası ön bilgiden yararlanarak daha kaliteli
> radyoloji raporları üretilebilir mi?

---

## 2. Görevin doğru tanımı: sınıflandırma, segmentasyon ve rapor üretimi

| Görev | Beklenen çıktı | Bu projedeki rol |
|---|---|---|
| Sınıflandırma | Hastalık sınıfı veya pozitif/negatif olasılığı | Yardımcı iç temsil; nihai klinik çıktı değil |
| Segmentasyon | Her piksel için sınıf veya lezyon maskesi | Uygulanmıyor |
| Rapor üretimi | Serbest biçimli radyoloji metni | Ana görev |
| Attention | Modelin önem verdiği ara bölgeler/kavramlar | Açıklayıcı ara çıktı |

Projede semantic branch 14 klinik gözlem için iç skorlar üretir ve graph branch
49 görüntü konumu ile 14 graph düğümü arasında attention hesaplar. Ancak bu
skorlar ayrı, resmi hastalık etiketleriyle doğrulanmış bir tanı sınıflandırıcısı
olarak kullanılmamaktadır. Modelin optimize edildiği ve değerlendirildiği ana
çıktı rapor metnidir.

Attention haritası da segmentasyon değildir. Segmentasyon için piksel düzeyinde
ground-truth maskeler, Dice/IoU gibi kayıplar ve U-Net veya Mask2Former benzeri
bir segmentation decoder gerekir. Bu repository'de bu bileşenler bulunmaz.

---

## 3. Makaledeki RAMT yöntemi

### 3.1 Mean Teacher yapısı

Makale labeled veri kümesini
(D_L = \{(x_i,y_i)\}_{i=1}^{N}), unlabeled veri kümesini ise
(D_U = \{x_i\}_{i=N+1}^{N+M}) olarak tanımlar. Student ve teacher aynı ağ
mimarisine, farklı parametrelere sahiptir.

Teacher parametreleri her iterasyonda student parametrelerinin EMA değeriyle
güncellenir:

[
\theta_t^{k}=\alpha\theta_t^{k-1}+(1-\alpha)\theta_s^{k}
]

Burada (alpha) teacher'ın ne kadar yavaş güncelleneceğini belirler. EMA
teacher, tek bir student adımına göre zamansal olarak daha kararlı bir hedef
üretmeyi amaçlar.

### 3.2 Supervised rapor kaybı

Labeled görüntüler için student tahmini ile gerçek rapor arasındaki token-level
cross-entropy hesaplanır:

[
L_S=-\sum_{i=1}^{N}\sum_{j=1}^{L}\sum_{c=1}^{C}
y_{ij}(c)\log p_{ij}(c)
]

(C) vocabulary boyutu, (L) rapor uzunluğu, (p_{ij}) ise ilgili token
konumundaki student dağılımıdır.

### 3.3 Report consistency

Student ve teacher'a aynı görüntünün farklı perturbation'ları verilir. İki ağın
token dağılımlarının tutarlı olması KL divergence ile teşvik edilir:

[
L_R = \sum q(c)\log\frac{q(c)}{p(c)}
]

Burada (q) teacher, (p) student token dağılımını temsil eder.

### 3.4 Intermediate feature consistency

Makale, student ve teacher'ın GHFE sonrası ara temsilleri arasında da tutarlılık
ister:

[
L_I=\sum_i \lVert h_i^s-h_i^t\rVert_2^2
]

Makaledeki ayrıntılı tasarım, visual/graph/semantic feature'ların batch
ilişkilerini Gram/correlation temsiliyle karşılaştırır.

### 3.5 Toplam amaç fonksiyonu

[
L=L_S+\lambda L_U=L_S+\lambda(L_R+\beta L_I)
]

(eta), intermediate consistency katkısını kontrol eder. (lambda), ilk
epoch'larda güvenilmez teacher sinyalinin eğitimi domine etmesini önlemek için
0'dan 1'e yükseltilir. Makalede Gaussian ramp-up:

[
\lambda(t)=\exp\left[-5\left(1-\frac{t}{T}\right)^2\right]
]

şeklindedir.

### 3.6 GHFE

Graph-guided Hybrid Feature Encoding üç özelliği birleştirir:

[
V_{hybrid}=[V_f,V_g,V_s]
]

- (V_f): DenseNet121'den gelen visual feature.
- (V_g): Disease graph ve GCN/attention ile üretilen graph embedding.
- (V_s): Tıbbi terim uzayından alınan semantic embedding.

Bu temsil Transformer decoder'a gönderilir.

### 3.7 Makaledeki Graph Embedding

Makale, önceki çalışmadan alınan 20 disease kategorili preconstructed knowledge
graph kullanır. Görsel özellikler learnable disease space'e projekte edilir;
GCN graph ilişkilerini düğüm temsillerine taşır ve multi-head attention graph
bilgisini görüntü uzamına geri aktarır.

Makalenin graph'ı basit bir veri-seti eş-oluşum grafiği olarak tanımlanmamıştır.
Bu nokta yerel uygulamayla en önemli mimari farklardan biridir.

### 3.8 Makaledeki Semantic Embedding

Makale, MIMIC veri kümesinde multi-label classification göreviyle pretrained
medical term space kullanır. Görüntü için en yüksek top-K terimler seçilir ve
öğrenilebilir sözlükten semantic embedding alınır. Bu tasarım potansiyel
patolojik değişiklikleri daha ince tıbbi terimlerle temsil etmeyi amaçlar.

### 3.9 Transformer decoder

Decoder raporu autoregressive olarak üretir:

[
p(y_j|y_1,\ldots,y_{j-1},V_{hybrid})
]

Eğitim amacı gerçek raporun koşullu log-likelihood değerini maksimize etmektir.

---

## 4. Makalenin deney düzeni

### 4.1 Veri kümeleri

| Veri kümesi | Görüntü | Rapor | Makaledeki split |
|---|---:|---:|---|
| IU X-Ray | 7.470 | 3.955 | Raporlu örneklerde rastgele 7:2:1 |
| MIMIC-CXR | 373.057 | 206.563 | Resmi train/validation/test protokolü |

Makale MIMIC-CXR için 368.960 train, 2.991 validation ve 5.159 test görüntüsü
bildirmektedir.

### 4.2 Temel hiperparametreler

| Ayar | Makale |
|---|---|
| Encoder | ImageNet pretrained DenseNet121 |
| Visual feature boyutu | 1024 |
| Decoder | Rastgele başlatılmış Transformer |
| Optimizer | Adam |
| Fiziksel batch | 64 |
| Labeled / unlabeled | 16 / 48 |
| Labeled oranı | %25 |
| Encoder LR | (5\times10^{-5}) |
| Diğer parametre LR | (10^{-4}) |
| LR decay | Her epoch 0.8 |
| Perturbation | Rotation, translation, horizontal flip |
| Visual extractor dropout | 0.2 |
| IU X-Ray ramp-up | 10 epoch |
| MIMIC-CXR ramp-up | 30 epoch |
| Seçilen beta | 0.2 |

### 4.3 Değerlendirme

Makale metin benzerliği için BLEU, METEOR ve ROUGE-L; klinik içerik için
CheXpert tabanlı Precision, Recall ve F1 kullanır. NLG metrikleri kelime ve
cümle benzerliğini ölçer fakat klinik doğruluğu tek başına garanti etmez.

---

## 5. Makalenin sonuçları

### 5.1 IU X-Ray

| Model | Labeled | Unlabeled | B-1 | B-2 | B-3 | B-4 | METEOR | R-L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE | %25 | - | 0.406 | 0.257 | 0.183 | 0.136 | 0.169 | 0.354 |
| RAMT w/o GHFE | %25 | %75 | 0.458 | 0.279 | 0.196 | 0.142 | 0.181 | 0.362 |
| BASE + GHFE | %25 | - | 0.433 | 0.278 | 0.197 | 0.148 | 0.176 | 0.354 |
| **RAMT** | **%25** | **%75** | **0.480** | **0.302** | **0.214** | **0.159** | **0.196** | **0.368** |
| RAMT Upperbound | %100 | - | 0.482 | 0.310 | 0.221 | 0.165 | 0.195 | 0.377 |

RAMT'nin aynı labeled bütçedeki BASE+GHFE'ye göre artışı B-1'de `+0.047`,
B-4'te `+0.011`, METEOR'da `+0.020` ve ROUGE-L'de `+0.014` düzeyindedir.
Sonuç, makalenin semi-supervised consistency ile unlabeled görüntülerden
yararlanıldığı iddiasını desteklemektedir.

### 5.2 MIMIC-CXR

| Model | B-1 | B-2 | B-3 | B-4 | METEOR | R-L | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE + GHFE | 0.323 | 0.202 | 0.136 | 0.097 | 0.134 | 0.278 | 0.341 | 0.276 | 0.264 |
| **RAMT** | **0.358** | **0.221** | **0.148** | **0.106** | **0.153** | **0.289** | **0.362** | **0.304** | **0.309** |
| RAMT Upperbound | 0.362 | 0.229 | 0.157 | 0.113 | 0.153 | 0.284 | 0.380 | 0.342 | 0.335 |

RAMT, BASE+GHFE'ye göre clinical F1 değerini `0.264 -> 0.309` yükseltmiştir.
Bu, yalnız metinsel örtüşmede değil, seçilen klinik gözlemlerde de kazanım
bildirildiğini gösterir.

### 5.3 GHFE ablation

Makalenin MIMIC-CXR semi-supervised ablation sonucu:

| Özellik | B-1 | METEOR | R-L | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| V | 0.335 | 0.139 | 0.276 | 0.331 | 0.266 | 0.262 |
| V + GE | 0.354 | 0.144 | 0.280 | 0.356 | 0.291 | 0.286 |
| V + SE | 0.352 | 0.148 | 0.286 | 0.352 | 0.283 | 0.272 |
| **V + GE + SE** | **0.358** | **0.153** | **0.289** | **0.362** | **0.304** | **0.309** |

GE ve SE ayrı ayrı iyileştirme sağlamış, birlikte kullanıldıklarında genel
olarak en güçlü sonuç alınmıştır.

### 5.4 Beta duyarlılığı

| Beta | B-1 | B-2 | METEOR | R-L |
|---:|---:|---:|---:|---:|
| 0.05 | 0.346 | 0.210 | 0.142 | 0.277 |
| **0.2** | **0.358** | **0.221** | **0.153** | **0.289** |
| 1 | 0.355 | 0.216 | 0.148 | 0.284 |
| 5 | 0.354 | 0.213 | 0.145 | 0.282 |
| 20 | 0.337 | 0.205 | 0.136 | 0.272 |

Makale (eta=0.2) seçmiştir. Çok yüksek beta, intermediate consistency
kaybının dengesiz biçimde büyümesine ve performans düşüşüne yol açmıştır.

---

## 6. Bu repository'deki uygulama

### 6.1 Uçtan uca akış

![Şekil 1. M2-uyumlu RAMT sistem akışı](assets/report/ramt_system_flow.png)

*Şekil 1. Repository'de uygulanan görüntüden rapora akış. Ana çıktı rapordur;
attention segmentasyon maskesi değildir.*

Uygulama akışı:

1. IU X-Ray XML raporları ve PNG görüntüleri hazırlanır.
2. Study-level train/validation/test split oluşturulur.
3. Vocabulary yalnız train raporlarından üretilir.
4. DenseNet121 görüntüden `Vf` çıkarır.
5. Semantic branch 14 gözlem uzayından `Vs` üretir.
6. Graph branch 14 düğümlü eş-oluşum grafiğini GCN ile işleyerek `Vg` üretir.
7. GHFE `Vf`, `Vg`, `Vs` özelliklerini birleştirir.
8. Transformer raporu token token üretir.
9. RAMT eğitiminde teacher, student ağırlıklarının EMA değeriyle güncellenir.

### 6.2 Yerel veri

| Dosya/split | Örnek sayısı | Study sayısı |
|---|---:|---:|
| Hazırlanmış raporlar | 3.826 | 3.826 |
| Train | 2.678 | 2.678 |
| Validation | 765 | 765 |
| Test | 383 | 383 |
| Vocabulary | 1.829 token | - |

Split yaklaşık 70/20/10 oranındadır ve study-level ayrım uygulanmıştır.
RAMT train split'i seed 42 ile %25 labeled ve %75 unlabeled olarak ayırır.
Yuvarlama sonucunda yaklaşık 670 labeled ve 2.008 unlabeled train örneği oluşur.

### 6.3 M2-uyumlu model ayarları

| Bileşen | Yerel uygulama |
|---|---|
| Donanım | Apple M2 Pro, 12 CPU core, 16 GB unified memory |
| Eğitim device | MPS |
| Görüntü boyutu | 224 x 224 |
| Encoder | ImageNet pretrained DenseNet121 |
| Encoder durumu | Frozen |
| Visual feature | 1024 x 7 x 7 |
| GHFE projection | 256 |
| Graph hidden dimension | 128 |
| Semantic top-K | 3 |
| Transformer | d_model 256, 4 head, 2 layer |
| Feed-forward | 512 |
| Dropout | 0.1 |
| Maksimum rapor uzunluğu | 80 |
| Optimizer | AdamW |
| Decoder LR | 1e-4 |
| Encoder LR | 1e-5, fakat encoder frozen |
| Fiziksel batch | 4 |
| Labeled / unlabeled | 1 / 3 |
| Gradient accumulation | 16 |
| Effective batch | 64 |
| EMA alpha | 0.99 |
| Beta | 0.2 |
| Ramp-up | 10 epoch |
| Feature consistency | Normalize feature map üzerinde MSE |

### 6.4 Yerel disease graph

Makaledeki 20 düğümlü preconstructed graph yerine 14 CheXpert tarzı observation
düğümü kullanılmıştır:

1. No Finding
2. Enlarged Cardiomediastinum
3. Cardiomegaly
4. Lung Opacity
5. Lung Lesion
6. Edema
7. Consolidation
8. Pneumonia
9. Atelectasis
10. Pneumothorax
11. Pleural Effusion
12. Pleural Other
13. Fracture
14. Support Devices

Her train raporu regex tabanlı gözlem kalıplarıyla taranır. (M(r)), rapor
(r)'de bulunan gözlem kümesi; (U), en az bir gözlem içeren train raporu
sayısı olsun. İki gözlem arasındaki kenar:

[
c_{ij}=\sum_{r\in R_{train}}\mathbb{1}(o_i\in M(r)\land o_j\in M(r))
]

[
w_{ij}=\frac{c_{ij}}{\max(U,1)}
]

olarak hesaplanır. Adjacency simetriktir ve (A_{ii}=1) self-loop kullanır.
GCN öncesi normalizasyon:

[
\hat A=D^{-1/2}AD^{-1/2}
]

şeklindedir.

![Şekil 2. IU X-Ray train-split disease co-occurrence graph](assets/report/disease_graph.png)

*Şekil 2. Yerel graph. Düğüm büyüklükleri train raporlarındaki terim sayısını,
kenarlar eş-oluşumu gösterir. Negation çözülmediği için bu grafik klinik
prevalans veya nedensellik grafiği değildir.*

### 6.5 Yerel GHFE

DenseNet görsel özelliği (V_f), graph dalı (V_g) ve semantic dalı (V_s)
kanal boyutunda birleştirilir:

[
V_{hybrid}=\operatorname{ReLU}
\left(\operatorname{BN}\left(\operatorname{Conv}_{1\times1}
([V_f,V_g,V_s])\right)\right)
]

Makaledeki GCN ve multi-head attention tasarımının birebir kopyası yerine,
PyTorch Geometric gerektirmeyen iki katmanlı dense GCN ve scaled dot-product
graph attention kullanılmıştır. Bu seçim M2 kurulumu ve bağımlılık yönetimini
basitleştirir, ancak makaleyle mimari eşdeğerlik sağlamaz.

### 6.6 Yerel RAMT kayıpları

Yerel toplam kayıp makaleyle aynı üst düzey formu izler:

[
L=L_S+\lambda(L_R+\beta L_I)
]

- (L_S): yalnız labeled örneklerde token cross-entropy.
- (L_R): teacher ve student token dağılımları arasında temperature-scaled KL.
- (L_I): mevcut ayarda normalize student/teacher hybrid feature map'leri
  arasında MSE.
- (lambda): batch düzeyinde sigmoid/Gaussian ramp-up.
- (eta=0.2): feature consistency katsayısı.

Teacher gradient almaz; her optimizer adımından hemen sonra EMA ile
güncellenir.

---

## 7. Eğitim süreci ve checkpoint seçimi

Paper-aligned yerel çalışma 30 epoch eğitilmiş, ardından `last.pt` üzerinden
40 epoch hedefine resume edilmiştir. Optimizer ve EMA sayaçları restore
edilmiştir.

![Şekil 3. RAMT eğitim eğrileri](assets/report/ramt_training_curves_epoch1_40.png)

*Şekil 3. Toplam train loss, supervised loss, validation loss ve lambda ramp-up.
Kesikli çizgi seçilen epoch 36 checkpoint'ini gösterir.*

Temel gözlemler:

- Toplam train loss epoch 1'de `6.242`, epoch 40'ta `1.754` olmuştur.
- Supervised (L_S), `6.235 -> 1.432` azalmıştır.
- Validation loss `5.321` seviyesinden epoch 36'da `2.629` değerine
  düşmüştür.
- Epoch 36 sonrasında train loss düşmeye devam ederken validation loss anlamlı
  biçimde iyileşmemiş ve epoch 40'ta `2.656` olmuştur.
- Bu ayrışma geç dönemde overfitting başlangıcı veya validation platosu olarak
  yorumlanabilir.
- En iyi saklanan checkpoint epoch 36 teacher ağırlıklarıdır.
- Checkpoint epoch 36'da optimizer ve EMA adım sayısı 1.512 civarındadır;
  epoch 40 sonunda her ikisi 1.680'e ulaşmıştır.

Bu çalışmada `--max-val-batches 50` kullanıldığı için checkpoint seçimini
belirleyen validation loss tüm 765 validation örneği yerine en fazla 50 batch
üzerinden hesaplanmıştır. Fiziksel validation batch 4 ise bu yaklaşık 200
örnektir. Bu durum best checkpoint seçiminin tam validation seti kadar kararlı
olmamasına neden olabilir.

---

## 8. Yerel deney sonuçları

### 8.1 Üç RAMT çalışması

| Çalışma | Batch | Accum. | Ramp-up | Best epoch | B-1 | B-2 | B-3 | B-4 | METEOR | R-L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| İlk 1+3 | 1L+3U | 4 | 5 | 21 | 0.279 | 0.194 | 0.145 | 0.115 | 0.284 | 0.299 |
| Balanced | 2L+2U | 4 | 5 | 23 | 0.273 | 0.191 | 0.142 | 0.111 | 0.280 | 0.295 |
| **Paper-aligned** | **1L+3U** | **16** | **10** | **36** | **0.295** | **0.214** | **0.162** | **0.128** | **0.307** | **0.321** |

Tüm RAMT değerlendirmeleri 383 test örneğinde teacher ağırlıklarıyla
yapılmıştır. Paper-aligned çalışma ilk 1+3 çalışmasına göre bütün rapor
metriklerini yükseltmiştir:

- BLEU-1: `+0.016`
- BLEU-2: `+0.019`
- BLEU-3: `+0.017`
- BLEU-4: `+0.013`
- METEOR: `+0.023`
- ROUGE-L: `+0.021`

Bu artış, 10 epoch ramp-up ve effective batch 64 ayarlarının önceki yerel
konfigürasyondan daha iyi olduğunu gösterir. Fakat tek seed kullanıldığı için
iyileşmenin varyansı bilinmemektedir.

### 8.2 Makale ile karşılaştırma

| Metrik | Yerel epoch 36 | Makale RAMT | Mutlak fark | Göreli fark |
|---|---:|---:|---:|---:|
| BLEU-1 | 0.295 | 0.480 | -0.185 | -%38.6 |
| BLEU-2 | 0.214 | 0.302 | -0.088 | -%29.2 |
| BLEU-3 | 0.162 | 0.214 | -0.052 | -%24.2 |
| BLEU-4 | 0.128 | 0.159 | -0.031 | -%19.3 |
| METEOR | 0.307 | 0.196 | +0.111 | +%56.4 |
| ROUGE-L | 0.321 | 0.368 | -0.047 | -%12.9 |

![Şekil 4. Makale ve proje metrik karşılaştırması](assets/report/paper_vs_project_metrics.png)

*Şekil 4. Sayısal karşılaştırma yalnız yön göstericidir; veri split'i ve metric
pipeline'ı eşdeğer değildir.*

BLEU ve ROUGE-L sonuçları makale seviyesine ulaşmamıştır. BLEU-4 ve ROUGE-L
farkı BLEU-1 farkından daha küçüktür, ancak bu tek başına klinik doğruluğu
göstermez. METEOR'un belirgin biçimde yüksek olması diğer metriklerle tutarlı
değildir. Aynı tokenizer, stemming, synonym kaynakları, report cleaning ve
METEOR implementation kullanılmadan bu sonuç “makaleden daha iyi” olarak
sunulmamalıdır.

### 8.3 Clinical metrics

Yerel sonuçta clinical Precision, Recall ve F1 `labeler_unavailable`
durumundadır. Repository sahte veya regex tabanlı clinical skor üretmemektedir.
Makale MIMIC-CXR üzerinde CheXpert labeler ile F1 `0.309` bildirse de yerel
uygulamada karşılık gelen değer olmadığı için klinik etkinlik karşılaştırması
yapılamaz.

### 8.4 Baseline ve GHFE sonuçlarının durumu

Mevcut `baseline_nlg.json` ve `ghfe_ablation.csv` çıktıları yalnız iki test
örneği veya çok az smoke batch üzerinde üretilmiştir. Bu sonuçlar entegrasyonun
çalıştığını doğrular, fakat 383 örnekli RAMT sonucuyla veya makale tablolarıyla
bilimsel performans karşılaştırması için kullanılamaz. Güvenilir ablation için
BASE, V, V+GE, V+SE ve tam GHFE modelleri aynı split, aynı generation ayarları,
tam test seti ve en az üç seed ile yeniden eğitilmelidir.

---

## 9. Qualitative analiz ve attention

### 9.1 Attention nasıl çıkarılıyor?

Graph embedding çıktısındaki attention tensorü:

```text
[batch, H*W, 14] = [batch, 49, 14]
```

boyutundadır. Düğüm skoru, 49 konumdaki attention değerlerinin ortalamasıdır.
En yüksek skorlu düğümün 49 değeri `7 x 7` haritaya dönüştürülür. Görsel
sunumda bicubic interpolation ve hafif Gaussian blur kullanılır.

Yumuşatma yalnız kareli görünümü azaltır; modelin attention çözünürlüğünü
artırmaz. Harita:

- lezyon maskesi değildir,
- hastalık sınırı değildir,
- ground-truth localization değildir,
- klinik tanı kanıtı değildir,
- seçilen graph düğümü ile uzamsal feature'lar arasındaki model ağırlığıdır.

### 9.2 Görece başarılı örnek

*Qualitative X-ray görseli dataset yeniden dağıtım koşulları nedeniyle GitHub
repository'sine dahil edilmez. Şekil yerel olarak qualitative analiz komutuyla
yeniden üretilebilir. İncelenen CXR100 örneğinin subset içi ROUGE-L değeri
0.602'dir; RAMT teacher normal kardiyopulmoner görünümü büyük ölçüde doğru
üretmiştir.*

Bu örnekte referans rapor akciğerlerin açık, kalp ve mediastinumun normal
olduğunu belirtmektedir. RAMT teacher benzer biçimde “lungs are clear”,
“heart and mediastinum are normal” ve akut anormallik olmadığını üretmiştir.
Metinsel benzerlik yüksektir.

Buna rağmen üst graph düğümünün `Pneumonia` olması ve diğer düğümlerin normal
raporla tam uyumlu görünmemesi önemli bir uyarıdır. Graph-attention skoru,
doğrulanmış hastalık olasılığı değildir. Normal örnekte patoloji düğümünün üstte
çıkması, düğüm skorlarının klinik classifier olarak kullanılmaması gerektiğini
gösterir.

### 9.3 Başarısız örnek

*Qualitative X-ray görseli repository'ye dahil edilmez. İncelenen CXR101
örneğinin subset içi ROUGE-L değeri 0.097'dir; referanstaki birden fazla
anormallik RAMT raporunda kaçırılmıştır.*

Referans; hafif kardiyomegali, atelektazi, plevral efüzyon ve opasite gibi
bulgular içermektedir. RAMT teacher ise büyük ölçüde normal bir rapor üretmiş ve
bu bulguların çoğunu kaçırmıştır. Bu örnek modelin sık görülen normal rapor
kalıplarına yönelme ve karmaşık anormallikleri eksik raporlama riskini gösterir.

### 9.4 Qualitative “successful/failed” etiketinin anlamı

Qualitative script örnekleri kendi seçilen subset'i içinde RAMT ROUGE-L skoruna
göre iki gruba ayırır. “Successful” klinik olarak doğru, “failed” klinik olarak
yanlış anlamına gelmez. Bunlar yalnızca subset içindeki göreli metin benzerliği
etiketleridir.

---

## 10. Makale ve yerel uygulama arasındaki farklar

| Alan | Makale | Yerel uygulama | Olası etkisi |
|---|---|---|---|
| IU split | Raporlu veride rastgele 7:2:1 | 3.826 study üzerinde yerel 70/20/10 | Test örnekleri eşdeğer değil |
| Fiziksel batch | 64 | 4 | Batch istatistikleri ve optimizasyon farklı |
| Effective batch | 64 | Accumulation ile 64 | Gradient toplamı yakın, fiziksel batch eşdeğer değil |
| Optimizer | Adam | AdamW | Optimizasyon dinamiği değişir |
| LR scheduler | Her epoch 0.8 decay | Sabit LR | Yakınsama ve best epoch değişir |
| Encoder | (5e-5) ile eğitiliyor | Frozen | Domain adaptasyonu sınırlanır |
| Perturbation | Rotation, translation, horizontal flip | İki ayrı rotation/translation/flip görünümü | Benzer fikir, parametreler aynı değil |
| Dropout | Visual extractor 0.2 | Decoder/GHFE 0.1; encoder frozen | Düzenlileştirme eşdeğer değil |
| Disease graph | 20 disease, preconstructed | 14 lexical co-occurrence düğümü | Graph bilgisi farklı |
| Semantic space | MIMIC MLC pretrained | 14 terimli, end-to-end MVP | Tıbbi semantic önbilgi daha zayıf |
| GCN/attention | Makaleye özgü GE + MHA | Dense iki katmanlı GCN + dot-product attention | Mimari birebir değil |
| Intermediate loss | Correlation/Gram temsili | Normalize feature MSE | (L_I) farklı |
| Validation | Makale protokolü | En fazla 50 batch | Checkpoint seçimi daha gürültülü |
| Clinical evaluation | CheXpert CE | Labeler yok | Klinik kıyas yapılamıyor |
| NLG toolkit | Makalenin değerlendirme toolkit'i | Yerel Python implementasyonu | METEOR başta olmak üzere skorlar kayabilir |
| Seed raporu | Makalede tek sonuç tabloları | Yerelde seed 42 | Varyans bilinmiyor |

Bu farklar nedeniyle iki tabloda aynı metrik adlarının bulunması tam
karşılaştırılabilirlik anlamına gelmez.

---

## 11. Geçerlilik tehditleri ve teknik sınırlamalar

### 11.1 Graph terim çıkarımı negation çözmüyor

Yerel graph, raporda bir terim geçtiğinde onu pozitif mention olarak sayar.
“No pneumothorax” ifadesinde `pneumothorax` kelimesi bulunması yanlış pozitif
düğüm sayımına yol açabilir. Bu durum bazı düğümlerin, özellikle sık negated
edilen bulguların, gerçek prevalanstan daha yüksek görünmesine neden olur.

### 11.2 Unlabeled örneklerde metin bağlamı riski

Yerel RAMT DataLoader unlabeled örneklerin supervised target kaybını
`labeled_mask` ile kapatmaktadır. Ancak student ve teacher forward çağrıları
aynı `input_ids` dizisini, yani veri setindeki gerçek rapordan türetilen
teacher-forcing prefix'lerini kullanmaktadır. Bu nedenle unlabeled görüntünün
raporu (L_S)'de hedef olarak kullanılmasa da token bağlamı modele girmektedir.

Makaledeki (D_U=\{x_i\}) tanımı unlabeled örneğin yalnız görüntüden oluşmasını
öngörür. Tam semi-supervised eşdeğerlik için unlabeled örneklerde gerçek rapor
prefix'leri kaldırılmalı; student/teacher consistency autoregressive tahminler,
pseudo token'lar veya maskelenmiş başlangıç dizileri üzerinden kurulmalıdır.
Bu, mevcut uygulamanın en önemli metodolojik inceleme maddelerinden biridir.

### 11.3 Attention klinik açıklama değildir

Attention değerleri modelin iç ağırlıklarıdır. “Model bu bölgeye baktı, dolayısıyla
tanı doğrudur” çıkarımı yapılamaz. Lokalizasyon doğruluğu için bounding box veya
segmentation ground truth ile ayrıca değerlendirme gerekir.

### 11.4 Tek seed

Tek seed sonucu model, sampling ve optimizasyon varyansını göstermez. En az üç
seed ile ortalama ve standart sapma raporlanmalıdır.

### 11.5 Küçük ve farklı test split'i

Yerel test seti 383 örnektir. Makaledeki IU test düzeni ve örnek sayısı farklıdır.
Aynı raporların seçildiği doğrulanmadan doğrudan reprodüksiyon iddiası kurulamaz.

### 11.6 NLG metriklerinin klinik sınırlılığı

Yüksek BLEU/ROUGE, klinik bulguların doğru olduğu anlamına gelmez. Normal ve sık
kullanılan ifadeler metin skorunu yükseltebilir; kritik fakat az geçen bir
bulgunun atlanması klinik açıdan ciddi olsa da NLG metriğinde sınırlı ceza
alabilir.

---

## 12. Güçlü yönler

- Uçtan uca veri hazırlama, eğitim, resume, değerlendirme ve qualitative analiz
  hattı çalışmaktadır.
- CUDA, MPS ve CPU device seçimi desteklenmektedir.
- Teacher parametreleri optimizer dışında tutulmakta ve EMA adımları checkpoint
  içinde saklanmaktadır.
- Train/validation/test ve vocabulary leakage kontrolleri bulunmaktadır.
- Fiziksel batch 4 ile gradient accumulation kullanılarak M2 üzerinde effective
  batch 64 elde edilmiştir.
- Disease graph, adjacency, GCN ve attention çıktıları incelenebilir durumdadır.
- Checkpoint birikmesini sınırlayan `best.pt` ve `last.pt` yaklaşımı
  kullanılmaktadır.
- Evaluation, resmi clinical labeler yokken sahte klinik skor üretmemektedir.
- Random ve indeks tabanlı qualitative örnek seçimi yeniden üretilebilir seed
  bilgisiyle desteklenmektedir.
- Attention görselleri segmentasyon olarak değil, açıklayıcı ara çıktı olarak
  etiketlenmektedir.

---

## 13. İyileştirme ve deney yol haritası

### 13.1 Öncelik 1: metodolojik doğruluk

1. Unlabeled örneklerde ground-truth report prefix kullanımını kaldır.
2. Negation ve uncertainty destekli resmi CheXpert labeler veya CheXbert ekle.
3. Graph'ı pozitif/negatif/belirsiz gözlem durumlarıyla yeniden oluştur.
4. Makaleyle aynı IU X-Ray split ve report preprocessing protokolünü sabitle.
5. COCO-compatible BLEU/METEOR/ROUGE implementation ile metrikleri yeniden üret.

### 13.2 Öncelik 2: makaleye mimari yakınlık

1. Makaledeki 20 düğümlü disease graph'ı güvenilir kaynaktan yeniden kur.
2. MIMIC-CXR multi-label task üzerinde semantic term space pretraining uygula.
3. Intermediate consistency'yi makaledeki sample-correlation/Gram tanımına
   yaklaştır.
4. Makaledeki GE ve MHA yapısını daha doğrudan uygula.
5. Adam ve 0.8/epoch LR decay deneyini ekle.

### 13.3 Öncelik 3: model performansı

1. DenseNet encoder'ı düşük LR ile kademeli olarak aç.
2. Tam validation setiyle checkpoint seç.
3. En az üç seed çalıştır ve ortalama ± standart sapma raporla.
4. Beam search, length penalty ve repetition penalty için kontrollü generation
   deneyleri yap.
5. Normal/anormal örnek dengesini ve nadir bulgu recall değerlerini ölç.
6. MIMIC-CXR full eğitimi CUDA sunucusunda tamamla.

### 13.4 Öncelik 4: klinik ve nitel değerlendirme

1. Clinical Precision, Recall ve F1 üret.
2. Her observation için ayrı sensitivity/specificity veya F1 raporla.
3. Hallucination ve missed abnormality oranlarını negation-aware labeler ile ölç.
4. Radyolog değerlendirmesi için körlenmiş örnekleme protokolü oluştur.
5. Attention lokalizasyonunu uygun bounding-box veri setinde doğrula.

---

## 14. Sonuç

Makale, labeled raporların yetersiz olduğu medical report generation probleminde
Mean Teacher consistency ve graph-guided hybrid feature yaklaşımını birlikte
kullanarak güçlü bir semi-supervised çerçeve önermektedir. Makaledeki sonuçlar,
%25 labeled ve %75 unlabeled veriyle tam GHFE kullanan RAMT'nin aynı labeled
bütçedeki BASE+GHFE ve RAMT w/o GHFE modellerini geçtiğini göstermektedir.

Yerel repository bu yaklaşımın ana parçalarını işlevsel biçimde gerçekleştirmiştir:
DenseNet121 visual encoder, 14 gözlemli disease graph, semantic embedding, GHFE
fusion, Transformer report decoder, student/EMA-teacher eğitimi, üç kayıplı RAMT
amacı, checkpoint resume ve qualitative attention analizi.

En iyi yerel teacher modeli önceki yerel çalışmalara göre bütün NLG metriklerinde
iyileşmiştir. Bununla birlikte BLEU ve ROUGE-L sonuçları makalenin gerisindedir,
METEOR sonucu metrik uyumluluğu doğrulanmadan yorumlanamaz ve clinical metrikler
henüz mevcut değildir. Ayrıca unlabeled örneklerde report prefix kullanımı ve
regex graph'ın negation çözmemesi, tam semi-supervised reprodüksiyon iddiasından
önce ele alınması gereken önemli metodolojik sınırlamalardır.

Çalışmanın savunulabilir akademik tanımı şöyledir:

> Bu çalışma, IU X-Ray görüntülerinden radyoloji raporu üretmek için görsel,
> semantik ve graph tabanlı özellikleri GHFE içinde birleştiren ve sınırlı
> labeled veri koşulunda student/EMA-teacher tutarlılığından yararlanan,
> Apple M2 Pro üzerinde çalışabilir kaynak-kısıtlı bir RAMT uyarlamasıdır.

Sistem segmentasyon modeli veya bağımsız klinik tanı aracı değildir. Attention
haritaları yalnız modelin graph düğümü-görüntü bölgesi ilişkisini incelemek için
kullanılan düşük çözünürlüklü açıklayıcı görsellerdir.

---

## 15. Yeniden üretilebilirlik özeti

### En iyi checkpoint değerlendirmesi

```bash
python -u scripts/evaluate_ramt.py \
  --checkpoint checkpoints/ramt/best.pt \
  --model-source teacher
```

### Rastgele 10 qualitative örnek

```bash
MPLCONFIGDIR=.cache/matplotlib python -u scripts/run_qualitative_analysis.py \
  --ramt-checkpoint checkpoints/ramt/best.pt \
  --num-examples 10 \
  --random-sample \
  --sample-seed 2026 \
  --generation-max-length 80 \
  --top-graph-nodes 4 \
  --output-dir outputs/visualizations/qualitative_random_10_seed2026
```

### Rapor figürlerini yeniden üretme

```bash
MPLCONFIGDIR=.cache/matplotlib python scripts/create_report_figures.py
```

### Otomatik eğitim ve test takip görselleri

Yeni RAMT eğitimleri tamamlandığında epoch geçmişi
`outputs/metrics/training/` altında CSV ve JSON olarak, eğitim grafikleri ise
`outputs/visualizations/training/` altında otomatik oluşturulur. Üretilen
grafikler train/validation loss, `Ls`, `Lr`, `Li`, `lambda`, `beta` ve
optimizer/EMA adımlarını ayrı görsellerde izler.

`scripts/evaluate_ramt.py` tamamlandığında NLG metrik grafiği, clinical metrik
durumu, boş/dolu rapor üretimi özeti ve mevcut model karşılaştırması
`outputs/visualizations/evaluation/` altında otomatik oluşturulur. Clinical
labeler yoksa grafik bu durumu açıkça gösterir ve tahmini klinik metrik üretmez.

#### Eğitim takip görselleri

![Şekil 7. Train, supervised ve validation loss takibi](assets/report/training_loss_overview.png)

![Şekil 8. Report/feature consistency kayıpları ile lambda ve beta takibi](assets/report/consistency_tracking.png)

![Şekil 9. Optimizer ve EMA adımlarının kümülatif ilerlemesi](assets/report/optimization_progress.png)

#### Test ve metrik görselleri

![Şekil 10. RAMT teacher NLG test metrikleri](assets/report/nlg_metrics.png)

![Şekil 11. Clinical metriklerin kullanılabilirlik durumu](assets/report/clinical_metrics.png)

![Şekil 12. Üretilen ve boş kalan raporların sayısal özeti](assets/report/generation_summary.png)

![Şekil 13. Mevcut model sonuçlarının örnek sayılarıyla karşılaştırılması](assets/report/model_comparison.png)

Şekil 13'teki Baseline ve GHFE değerleri yalnız iki örneklik smoke evaluation
çıktılarıdır; RAMT değeri ise 383 test örneğine dayanır. Bu nedenle grafik,
mevcut artifact'ların durumunu izlemek içindir ve eş protokollü bilimsel bir
model üstünlüğü karşılaştırması olarak kullanılmamalıdır.

---

## 16. Kaynaklar

1. K. Zhang, H. Jiang, J. Zhang, Q. Huang, J. Fan, J. Yu ve W. Han,
   “Semi-Supervised Medical Report Generation via Graph-Guided Hybrid Feature
   Consistency,” *IEEE Transactions on Multimedia*, cilt 26, s. 904-915, 2024.
   DOI: `10.1109/TMM.2023.3273390`.
2. A. Tarvainen ve H. Valpola, “Mean Teachers Are Better Role Models:
   Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning
   Results,” NeurIPS, 2017.
3. G. Huang, Z. Liu, L. van der Maaten ve K. Q. Weinberger, “Densely Connected
   Convolutional Networks,” CVPR, 2017.
4. Z. Chen, Y. Song, T.-H. Chang ve X. Wan, “Generating Radiology Reports via
   Memory-Driven Transformer,” EMNLP, 2020.
5. J. Irvin ve diğerleri, “CheXpert: A Large Chest Radiograph Dataset with
   Uncertainty Labels and Expert Comparison,” AAAI, 2019.
6. D. Demner-Fushman ve diğerleri, “Preparing a Collection of Radiology
   Examinations for Distribution and Retrieval,” *Journal of the American
   Medical Informatics Association*, 2016.

---

## Ek A. Kullanılan dosyalar ve kanıt kaynakları

| İçerik | Repository yolu |
|---|---|
| İncelenen makale | `Semi-Supervised_Medical_Report_Generation_via_Graph-Guided_Hybrid_Feature_Consistency.pdf` |
| En iyi RAMT sonucu | `outputs/metrics/ramt_paper_aligned_results.json` |
| Eğitim logu | `logs/ramt_paper_aligned_train.log` |
| Model karşılaştırması | `outputs/metrics/ramt_paper_aligned_comparison.csv` |
| Generated/reference çiftleri | `outputs/generated_reports/ramt_paper_aligned_pairs.csv` |
| Best checkpoint | `checkpoints/ramt/best.pt` |
| RAMT config | `configs/ramt_m2.yaml` |
| GHFE config | `configs/ghfe_m2.yaml` |
| Baseline config | `configs/baseline_m2.yaml` |
| Disease graph | `data/processed/disease_graph.pt` |
| Graph görseli | `outputs/visualizations/disease_graph.png` |
| Qualitative manifest | `outputs/visualizations/qualitative_random_10_seed2026/manifest.json` |

## Ek B. Word belgesine dönüştürme notları

- İlk sayfada başlık, yazar/öğrenci adı, kurum, danışman ve tarih için kapak
  alanı oluşturulmalıdır.
- Otomatik içindekiler için Markdown başlıkları Word Heading 1/2/3 stillerine
  dönüştürülmelidir.
- Denklem blokları Word Equation formatına çevrilmelidir.
- Şekiller ortalanmalı, genişlikleri sayfa sınırını aşmamalı ve açıklamaları
  “Şekil 1”, “Şekil 2” biçiminde korunmalıdır.
- Tablolar sayfa genişliğine göre otomatik sığdırılmalıdır.
- Qualitative görüntüler landscape sayfada daha okunabilir olacaktır.
- Makale değerleri ile yerel değerlerin aynı protokol olmadığı dipnotlarda
  tekrar belirtilmelidir.
- Attention görsellerinin altına “segmentasyon maskesi değildir” uyarısı
  korunmalıdır.
