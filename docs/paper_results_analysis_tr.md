# RAMT Makalesi Sonuç İncelemesi

## İncelenen yayın

**Başlık:** Semi-Supervised Medical Report Generation via Graph-Guided Hybrid Feature Consistency

**Yazarlar:** Ke Zhang, Hanliang Jiang, Jian Zhang, Qingming Huang, Jianping Fan, Jun Yu ve Weidong Han

**Yayın:** IEEE Transactions on Multimedia, Cilt 26, 2024, s. 904-915

**DOI:** 10.1109/TMM.2023.3273390
**Yerel kaynak:** `Semi-Supervised_Medical_Report_Generation_via_Graph-Guided_Hybrid_Feature_Consistency.pdf`

Bu belge makaledeki ana sonuç tablolarını, deney düzenini, ablation bulgularını ve
bu repository'de elde edilen sonuçlarla karşılaştırmayı özetler.

## 1. Makalenin temel yaklaşımı

Makale, az sayıda görüntü-rapor çifti bulunduğunda etiketsiz görüntülerden de
yararlanmak amacıyla Relation-Aware Mean Teacher (RAMT) yaklaşımını önerir.

- Student ağ gradient ile optimize edilir.
- Teacher ağı student parametrelerinin EMA güncellemesiyle oluşturulur.
- Student ve teacher'a farklı görüntü perturbation'ları uygulanır.
- `Ls`, labeled verideki supervised rapor kaybıdır.
- `Lr`, student ve teacher rapor dağılımları arasındaki tutarlılık kaybıdır.
- `Li`, ara/hybrid feature temsilleri arasındaki tutarlılık kaybıdır.
- Toplam amaç `L = Ls + lambda * (Lr + beta * Li)` biçimindedir.
- GHFE; visual feature, graph embedding ve semantic embedding'i birleştirir.

## 2. Makalenin deney düzeni

Makalenin bildirdiği temel ayarlar:

| Ayar | Makaledeki değer |
|---|---:|
| Görsel encoder | ImageNet pretrained DenseNet121 |
| Görsel feature boyutu | 1024 |
| Decoder | Rastgele başlatılmış standart Transformer |
| Optimizer | Adam |
| Fiziksel batch | 64 |
| Labeled / unlabeled | 16 / 48 (%25 / %75) |
| Encoder learning rate | `5e-5` |
| Diğer parametrelerin learning rate'i | `1e-4` |
| Learning-rate decay | Her epoch `0.8` katsayısı |
| IU X-Ray ramp-up | 10 epoch |
| MIMIC-CXR ramp-up | 30 epoch |
| Seçilen beta | `0.2` |
| Görüntü perturbation | Rotation, translation, horizontal flip |
| Visual extractor dropout | `0.2` |

IU X-Ray için raporlu olmayan görüntüler çıkarılmış ve veri rastgele `7:2:1`
oranında train/validation/test olarak ayrılmıştır. Makalenin Appendix Table VI
özetine göre test bölümünde yaklaşık 1.5K görüntü ve 0.8K rapor vardır.

## 3. IU X-Ray ana sonuçları

Table I ve Table VII'deki IU X-Ray NLG sonuçları:

| Model | Labeled | Unlabeled | B-1 | B-2 | B-3 | B-4 | METEOR | ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE | %25 | - | 0.406 | 0.257 | 0.183 | 0.136 | 0.169 | 0.354 |
| RAMT w/o GHFE | %25 | %75 | 0.458 | 0.279 | 0.196 | 0.142 | 0.181 | 0.362 |
| Upperbound, BASE | %100 | - | 0.466 | 0.295 | 0.205 | 0.148 | 0.183 | 0.359 |
| BASE + GHFE | %25 | - | 0.433 | 0.278 | 0.197 | 0.148 | 0.176 | 0.354 |
| **RAMT** | **%25** | **%75** | **0.480** | **0.302** | **0.214** | **0.159** | **0.196** | **0.368** |
| RAMT-Upperbound | %100 | - | 0.482 | 0.310 | 0.221 | 0.165 | 0.195 | 0.377 |

Table I ayrıca tamamen supervised yöntemler için şu değerleri bildirir:

| Model | B-1 | B-2 | B-3 | B-4 | METEOR | ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|
| HRGR-Agent | 0.438 | 0.298 | 0.208 | 0.151 | - | 0.322 |
| CMAS-RL | 0.464 | 0.301 | 0.210 | 0.154 | - | 0.362 |
| SentSAT+KG | 0.441 | 0.291 | 0.203 | 0.147 | - | 0.367 |
| R2Gen | 0.470 | 0.304 | 0.219 | 0.165 | 0.187 | 0.371 |
| R2GenCMN | 0.475 | 0.309 | 0.222 | 0.170 | 0.191 | 0.375 |
| PPKED | 0.483 | 0.315 | 0.224 | 0.168 | 0.201 | 0.376 |
| CMM+RL | 0.494 | 0.321 | 0.235 | 0.181 | - | 0.384 |

### IU X-Ray yorumu

- RAMT, aynı %25 labeled veriyi kullanan BASE+GHFE'yi bütün NLG metriklerinde
  geçmektedir.
- BASE+GHFE -> RAMT artışı B-1'de `+0.047`, B-4'te `+0.011`, METEOR'da
  `+0.020` ve ROUGE-L'de `+0.014` düzeyindedir.
- RAMT, %100 labeled RAMT-Upperbound'a oldukça yaklaşmaktadır.
- RAMT METEOR'da upperbound'dan `0.001` yüksek; diğer çoğu IU metriğinde
  upperbound daha yüksektir.
- RAMT bütün fully-supervised yöntemleri geçmemektedir. Örneğin CMM+RL'nin
  BLEU ve ROUGE-L değerleri daha yüksektir. Makalenin güçlü iddiası, yalnız %25
  labeled veriyle rekabetçi sonuç üretmesidir.

## 4. MIMIC-CXR ana sonuçları

Table II ve Table VII'deki MIMIC-CXR sonuçları:

| Model | Labeled | Unlabeled | B-1 | B-2 | B-3 | B-4 | METEOR | R-L | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE | %25 | - | 0.313 | 0.192 | 0.127 | 0.091 | 0.128 | 0.270 | - | - | - |
| RAMT w/o GHFE | %25 | %75 | 0.335 | 0.207 | 0.140 | 0.097 | 0.139 | 0.276 | - | - | - |
| Upperbound, BASE | %100 | - | 0.348 | 0.216 | 0.144 | 0.101 | 0.144 | 0.278 | - | - | - |
| BASE + GHFE | %25 | - | 0.323 | 0.202 | 0.136 | 0.097 | 0.134 | 0.278 | 0.341 | 0.276 | 0.264 |
| **RAMT** | **%25** | **%75** | **0.358** | **0.221** | **0.148** | **0.106** | **0.153** | **0.289** | **0.362** | **0.304** | **0.309** |
| RAMT-Upperbound | %100 | - | 0.362 | 0.229 | 0.157 | 0.113 | 0.153 | 0.284 | 0.380 | 0.342 | 0.335 |

Karşılaştırılan bazı fully-supervised yöntemler:

| Model | B-1 | B-2 | B-3 | B-4 | METEOR | R-L | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Top-Down | 0.317 | 0.195 | 0.130 | 0.092 | 0.128 | 0.267 | 0.320 | 0.231 | 0.238 |
| R2Gen | 0.353 | 0.218 | 0.145 | 0.103 | 0.142 | 0.277 | 0.333 | 0.273 | 0.276 |
| R2GenCMN | 0.353 | 0.218 | 0.148 | 0.106 | 0.142 | 0.278 | 0.334 | 0.275 | 0.278 |
| PPKED | 0.360 | 0.224 | 0.149 | 0.106 | 0.149 | 0.284 | - | - | - |
| CMM+RL | 0.381 | 0.232 | 0.155 | 0.109 | 0.151 | 0.287 | 0.342 | 0.294 | 0.292 |

### MIMIC-CXR yorumu

- RAMT, BASE+GHFE'ye göre bütün NLG ve CE metriklerini yükseltmektedir.
- En büyük CE artışı F1'de görülür: `0.264 -> 0.309` (`+0.045`).
- RAMT'nin F1 değeri CMM+RL (`0.292`) ve R2GenCMN (`0.278`) değerlerinden
  yüksektir.
- RAMT, ROUGE-L'de `%100` labeled upperbound'ı `0.289 -> 0.284` farkıyla
  geçmektedir; METEOR eşittir.
- RAMT-Upperbound özellikle Precision/Recall/F1 bakımından hâlâ daha güçlüdür.

## 5. GHFE ablation sonuçları

Table III, MIMIC-CXR üzerinde Graph Embedding (GE) ve Semantic Embedding (SE)
bileşenlerinin katkısını inceler.

### Semi-supervised RAMT

| Feature | B-1 | METEOR | R-L | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| V (yalnız visual) | 0.335 | 0.139 | 0.276 | 0.331 | 0.266 | 0.262 |
| V + GE | 0.354 | 0.144 | 0.280 | 0.356 | 0.291 | 0.286 |
| V + SE | 0.352 | 0.148 | 0.286 | 0.352 | 0.283 | 0.272 |
| **GHFE** | **0.358** | **0.153** | **0.289** | **0.362** | **0.304** | **0.309** |

### Fully-supervised

| Feature | B-1 | METEOR | R-L | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| V (yalnız visual) | 0.348 | 0.144 | 0.278 | 0.347 | 0.281 | 0.268 |
| V + GE | 0.355 | 0.150 | 0.279 | 0.363 | 0.303 | 0.297 |
| V + SE | 0.358 | 0.156 | 0.284 | 0.369 | 0.317 | 0.299 |
| **GHFE** | **0.362** | **0.153** | **0.284** | **0.380** | **0.342** | **0.335** |

GE ve SE tek başlarına iyileştirme sağlar; tam GHFE özellikle clinical F1 ve
recall açısından en güçlü bileşimdir. METEOR bakımından fully-supervised V+SE
(`0.156`) tam GHFE'den (`0.153`) biraz yüksektir; dolayısıyla her sütunda mutlak
üstünlük yoktur.

## 6. Beta duyarlılık analizi

Table IV, MIMIC-CXR ve %25 labeled protokolünde beta değerini değiştirir:

| beta | B-1 | B-2 | METEOR | ROUGE-L |
|---:|---:|---:|---:|---:|
| 0.05 | 0.346 | 0.210 | 0.142 | 0.277 |
| **0.2** | **0.358** | **0.221** | **0.153** | **0.289** |
| 1 | 0.355 | 0.216 | 0.148 | 0.284 |
| 5 | 0.354 | 0.213 | 0.145 | 0.282 |
| 20 | 0.337 | 0.205 | 0.136 | 0.272 |

Makale `beta=0.2` değerini seçmektedir. `0.2-5` aralığında düşüş sınırlı,
`beta=20` değerinde ise ara-feature consistency etkisinin aşırı büyümesiyle
belirgin bozulma vardır.

## 7. Bu repository ile karşılaştırma

Projede makale protokolüne en yakın sonuç, `1 labeled + 3 unlabeled` batch düzeni
ve %25 labeled subset ile alınan epoch 21 RAMT teacher sonucudur:

| Sonuç | B-1 | B-2 | B-3 | B-4 | METEOR | ROUGE-L | Test örneği |
|---|---:|---:|---:|---:|---:|---:|---:|
| Makale RAMT, IU X-Ray | 0.480 | 0.302 | 0.214 | 0.159 | 0.196 | 0.368 | yaklaşık 0.8K rapor |
| Bu proje, RAMT 1+3 | 0.279 | 0.194 | 0.145 | 0.115 | 0.284 | 0.299 | 383 |
| Bu proje, RAMT 2+2 | 0.273 | 0.191 | 0.142 | 0.111 | 0.280 | 0.295 | 383 |

Makale RAMT ile projenin `1+3` sonucu arasındaki mutlak fark:

| Metrik | Proje - makale |
|---|---:|
| B-1 | -0.201 |
| B-2 | -0.108 |
| B-3 | -0.069 |
| B-4 | -0.044 |
| METEOR | +0.088 |
| ROUGE-L | -0.069 |

### Neden doğrudan eşdeğer benchmark değildir?

Bu karşılaştırma yalnız yön gösterir. Sonuçlar aşağıdaki nedenlerle doğrudan
"paper reproduction" olarak yorumlanamaz:

1. Makale IU X-Ray'i rastgele `7:2:1` ayırır; proje test setinde 383 örnek vardır
   ve split/protokol aynı değildir.
2. Makalenin fiziksel batch'i 64'tür; projede fiziksel batch 4 ve gradient
   accumulation ile effective batch 16 kullanılmıştır.
3. Makale IU X-Ray için 10 epoch ramp-up kullanır; proje 5 epoch kullanır.
4. Makale Adam ve epoch başına `0.8` LR decay bildirir; proje AdamW ve sabit LR
   kullanır.
5. Makale visual encoder için `5e-5` learning rate bildirir; projede DenseNet121
   encoder frozen tutulmuştur.
6. Makale rotation, translation ve horizontal flip kullanır; proje yalnız küçük
   rotation augmentation uygular.
7. Makalenin GE bileşeni 20 düğümlü pre-constructed disease knowledge graph
   kullanır. Proje, train split'ten lexical eşleşmeyle çıkarılmış 14 CheXpert-style
   observation co-occurrence graph kullanır ve kodda bunun makalenin tam grafı
   olmadığı açıkça belirtilir.
8. Makaledeki semantic term space MIMIC multi-label classification ile
   pretrain edilmiştir. Projedeki 14 terimli MVP semantic embedding böyle bir
   MIMIC pretraining kullanmaz.
9. Tokenization, report cleaning ve BLEU/METEOR uygulamaları aynı olduğu
   doğrulanmamıştır. Proje METEOR'unun makaleden çok yüksek, diğer bütün NLG
   metriklerinin düşük olması özellikle metrik/preprocessing uyumsuzluğuna işaret
   eder.
10. Projede resmi CheXpert labeler yapılandırılmadığı için clinical Precision,
    Recall ve F1 hesaplanamamıştır.

Bu nedenle tezde "makaledeki RAMT'yi birebir yeniden ürettik" yerine, "RAMT ve
GHFE ilkelerini temel alan M2-uyumlu MVP uygulaması geliştirdik" ifadesi teknik
olarak daha savunulabilirdir.

## 8. Makalenin nitel bulguları

Makale Fig. 4 ve Fig. 5'te GHFE kullanılan ve kullanılmayan RAMT varyantlarını
karşılaştırır. Yazarların gözlemleri:

- GHFE, bazı örneklerde left pleural effusion ve atelectasis gibi ilişkili
  bulguları daha doğru üretir.
- Effusion ile Pneumothorax arasındaki graph ilişkisi, birlikte görülen bulguların
  yakalanmasına yardımcı olur.
- GHFE olmadan model sık kullanılan genel ifadeleri seçmeye daha yatkındır.
- Buna rağmen RAMT cardiomegaly gibi bazı kalp/mediastinum bulgularını hâlâ
  kaçırmaktadır.

Bu son sınırlama projede gözlenen genel "normal" rapor üretme ve bazı ciddi
anormallikleri kaçırma davranışıyla kavramsal olarak uyumludur.

## 9. Sonuç ve proje için çıkarımlar

Makalenin en güçlü nicel sonucu, yalnız %25 labeled veri kullanan RAMT'nin aynı
labeled bütçedeki BASE+GHFE'yi bütün temel metriklerde geçmesi ve bazı
fully-supervised sistemlerle rekabetçi olmasıdır. İyileşme yalnız Mean Teacher'dan
değil, GE ve SE bileşenlerini birlikte kullanan GHFE'den gelmektedir.

Proje açısından öncelikli gap'ler:

1. Makaleyle aynı split ve preprocessing protokolünü kurmak.
2. IU X-Ray ramp-up değerini 10 yapmak.
3. Adam + `0.8/epoch` LR decay eklemek.
4. Encoder'ı makaledeki LR ile eğitmek veya kademeli açmak.
5. Translation ve horizontal flip perturbation'larını kontrollü eklemek.
6. Makalenin 20 düğümlü disease graph ve MIMIC-pretrained semantic term space'ine
   daha yakın bileşenler oluşturmak.
7. Aynı NLG metric implementation'ını doğrulamak.
8. Resmi CheXpert labeler ile Precision, Recall ve F1 üretmek.
9. En az üç seed çalıştırıp ortalama ve standart sapma raporlamak.

Bu adımlar tamamlanmadan paper tablosuyla sayı bazında doğrudan üstünlük veya
başarılı reprodüksiyon iddiasında bulunulmamalıdır.
