# RAMT Projesi Tam Olarak Ne Yapıyor?

## Kısa cevap

Bu projenin ana görevi, bir göğüs röntgenini girdi olarak alıp radyoloji
raporuna benzeyen metin üretmektir. Yani sistemin temel problemi **medical
report generation** problemidir.

Sistem:

- temel görev olarak piksel düzeyinde segmentasyon yapmaz,
- temel çıktı olarak tek bir hastalık sınıfı vermez,
- görüntüden özellik çıkarır,
- görüntüyü 14 klinik gözlem kavramı ve bunların graf ilişkileriyle işler,
- son olarak Transformer decoder ile bir rapor üretir.

Kısaca:

```text
Göğüs röntgeni → görsel/semantik/graf özellikleri → metinsel radyoloji raporu
```

## Sınıflandırma mı, segmentasyon mu?

Çalışmanın ana görevi bunların ikisi de değildir. Ana görev **görüntüden metin
üretme** işlemidir. Bununla birlikte modelin içinde sınıflandırmaya benzeyen
yardımcı bir semantik mekanizma vardır.

| Görev | Bu projede durum |
|---|---|
| Rapor üretimi | Ana görev ve nihai model çıktısı |
| Hastalık sınıflandırması | 14 gözlem için iç önem/terim skorları vardır; ayrı bir nihai klinik sınıflandırıcı değildir |
| Segmentasyon | Yapılmıyor; piksel maskesi veya lezyon sınırı üretilmiyor |
| Attention görselleştirmesi | Modelin belirli bir graf düğümüyle ilişkilendirdiği görüntü bölgelerini yaklaşık olarak gösterir |

Dolayısıyla `Pneumonia` düğümünün yüksek attention alması, modelin bu kavramı
rapor üretirken önemli bulduğunu gösterir. Bu değer tek başına doğrulanmış bir
`Pneumonia pozitif` tanısı değildir.

## Model görüntüden ne çıkarıyor?

Girdi görüntüsü önce DenseNet121 görsel encoder'a verilir. Varsayılan IU X-Ray
ayarında görüntü `224×224` boyutuna getirilir ve encoder yaklaşık olarak
`[1024, 7, 7]` boyutunda bir özellik haritası çıkarır.

```text
X-ray [3, 224, 224]
        ↓ DenseNet121
Vf [1024, 7, 7]
```

Bu `7×7` yapı, görüntünün 49 uzamsal bölgesine ait yüksek seviyeli özellikleri
taşır. Hücrelerin değerleri doğrudan akciğer, kalp veya lezyon maskesi değildir.
Bunlar modelin öğrendiği sayısal görsel temsillerdir.

## 14 klinik gözlem

Projede aşağıdaki 14 CheXpert tarzı gözlem kavramı kullanılır:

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

Bunların tamamı hastalık değildir. Örneğin `No Finding` normal bulguyu,
`Support Devices` tüp ve kateter gibi cihazları, `Lung Opacity` ise genel bir
radyolojik bulguyu temsil eder.

## GHFE hangi bilgileri birleştiriyor?

GHFE, Graph-Guided Hybrid Feature Encoding anlamına gelir. DenseNet'ten gelen
`Vf` görsel özelliğini üç yönden işler:

### 1. Görsel özellik

`Vf`, röntgenin doğrudan DenseNet temsilidir. Doku, yoğunluk, şekil ve bölgesel
örüntüler gibi rapor üretimi için yararlı görsel bilgileri taşır.

### 2. Semantik özellik

Semantic Embedding dalı, global görüntü özelliğini 14 gözlem terimiyle
ilişkilendirerek `Vs` semantik özellik haritasını üretir. Buradaki terim
skorları modelin iç temsilidir; bu projede bağımsız klinik sınıflandırma
etiketleriyle doğrulanmış nihai tanı çıktıları değildir.

### 3. Graf özelliği

Disease graph, yalnız train raporlarında birlikte geçen gözlemlerden hazırlanır.
Örneğin `Pneumonia` ve `Lung Opacity` aynı raporlarda sık geçiyorsa aralarında
daha yüksek ağırlıklı bir kenar bulunur. GCN, bu komşulukları kullanarak düğümler
arasında bilgi aktarır ve `Vg` graf destekli görüntü özelliğini üretir.

Bu üç özellik birleştirilir:

```text
Vhybrid = Projection(Concat(Vf, Vg, Vs))
```

Projede birleşik temsil M2 belleğine uygun olacak şekilde 256 kanala projekte
edilir ve Transformer decoder'a gönderilir.

## Rapor nasıl üretiliyor?

Transformer decoder, `Vhybrid` özelliğini kullanarak raporu token token üretir:

```text
<BOS> → the → lungs → are → clear → ... → <EOS>
```

Her adımda bir sonraki kelime için vocabulary üzerinde olasılık/logit değerleri
hesaplanır. Mevcut generation kodu en yüksek skorlu token'ı seçerek ilerler.
Nihai kullanıcı çıktısı görüntü maskesi değil, üretilmiş rapor metnidir.

## RAMT yarı-denetimli eğitim nasıl çalışıyor?

RAMT yapısında aynı mimariye sahip iki ağ bulunur:

- **Student:** Gradient ile doğrudan eğitilen modeldir.
- **Teacher:** Gradient ile eğitilmez; student ağırlıklarının EMA ortalamasıyla
  güncellenir.

Her batch içinde etiketli ve etiketsiz görüntüler birlikte bulunur. Örneğin
`1 labeled + 3 unlabeled` ayarında dört görüntünün biri referans raporla
supervised eğitim alır. Mevcut uygulamada student-teacher consistency kayıpları
ise labeled ve unlabeled örneklerin bulunduğu karma batch'in tamamına uygulanır.

Toplam kayıp:

```text
L = Ls + λ(Lr + βLi)
```

- `Ls`: Yalnız labeled örneklerde student raporu ile gerçek rapor arasındaki
  supervised cross-entropy kaybı.
- `Lr`: Student ve teacher token olasılıkları arasındaki KL divergence tabanlı
  rapor tutarlılığı kaybı.
- `Li`: Student ve teacher ara özellikleri arasındaki feature consistency
  kaybı; mevcut eğitimde normalize feature map'ler üzerinde MSE kullanılır.
- `β`: Feature consistency etkisi; mevcut çalışmada `0.2`.
- `λ`: Consistency kayıplarını eğitimin başında kademeli olarak etkinleştiren
  ramp-up ağırlığı.

Teacher güncellemesi:

```text
θ_teacher ← α θ_teacher + (1-α) θ_student
```

Mevcut çalışmada `α=0.99` kullanılır. Amaç, teacher modelinin student'a göre
daha kararlı hedefler üretmesidir.

## Attention haritası tam olarak nedir?

Graph dalı, DenseNet'in 49 görüntü konumu ile 14 graf düğümü arasında attention
hesaplar:

```text
attention shape = [batch, 49 görüntü konumu, 14 graf düğümü]
```

Qualitative analizde:

1. Her düğümün 49 konumdaki ortalama attention değeri hesaplanır.
2. En yüksek skorlu düğümler seçilir.
3. En yüksek düğümün 49 değeri `7×7` haritaya çevrilir.
4. Harita yalnız görsel sunum için röntgen boyutuna interpolasyonla büyütülür ve
   hafifçe yumuşatılır.

Renkli bölgeler şu soruya yaklaşık cevap verir:

> Model bu graf gözlemiyle ilişki kurarken görüntünün hangi bölgelerindeki
> özelliklere daha fazla ağırlık verdi?

Attention haritası şunları **göstermez**:

- hastalığın kesin anatomik sınırını,
- piksel düzeyinde lezyon maskesini,
- hastalıklı dokunun gerçek alanını,
- klinik olarak doğrulanmış tanıyı,
- model kararının kesin nedensel açıklamasını.

Bu nedenle attention haritası segmentasyon olarak raporlanmamalıdır.
Interpolasyon ve Gaussian yumuşatma yalnız kareli `7×7` görünümü daha okunabilir
yapar; modelin gerçek uzamsal çözünürlüğünü veya lokalizasyon doğruluğunu
artırmaz.

## Görseldeki hastalık grafiği neyi gösteriyor?

Qualitative çıktıda `--top-graph-nodes 4` kullanılırsa yalnız en yüksek
attention alan dört gözlem düğümü çizilir:

- düğüm skoru, o görüntü için ortalama graph-attention değeridir;
- düğüm boyutu ve rengi bu skoru görselleştirir;
- kenar, iki gözlemin train raporlarındaki eş-oluşum ilişkisidir;
- kenar kalınlığı, sabit adjacency matrisindeki ilişki ağırlığını gösterir.

Kenarlar görüntüye özel olarak yeniden hesaplanan klinik ilişkiler değildir.
Görüntüye göre değişen bölüm hangi düğümlerin en yüksek attention aldığıdır;
kenar ağırlıkları train split'ten önceden hesaplanmıştır.

## Sistem hangi çıktıları üretiyor?

Ana ve yardımcı çıktılar:

1. **Üretilen rapor:** Sistemin asıl tahminidir.
2. **NLG metrikleri:** BLEU-1/2/3/4, METEOR ve ROUGE-L.
3. **Qualitative karşılaştırma:** X-ray, attention, aktif graf, gerçek rapor ve
   üretilen raporlar.
4. **Checkpoint:** Student, EMA teacher, optimizer ve eğitim sayaçları.

Resmi clinical labeler yapılandırılmadığı sürece klinik Precision, Recall ve F1
hesaplanmaz. Attention veya regex tabanlı gözlem eşleşmeleri bu metriklerin
yerine kullanılamaz.

## Bir örnek üzerinden yorum

Bir röntgende modelin üst düğümleri `Pneumonia`, `Lung Opacity`,
`Pleural Effusion` ve `Atelectasis` olabilir. Bunun anlamı:

1. Görüntü özellikleri bu kavramlarla yüksek attention ilişkisi kurmuştur.
2. Graph, bu kavramların train raporlarındaki eş-oluşum bağlantılarını GCN ile
   modele taşımıştır.
3. Transformer bu birleşik bilgiyi kullanarak rapor üretmiştir.

Ancak buradan `hastada bu dört hastalık kesin vardır` veya `renkli alan
hastalığın sınırıdır` sonucu çıkarılamaz. Klinik doğruluk, referans raporlar,
resmi labeler ve uzman değerlendirmesiyle ayrıca ölçülmelidir.

## Doğru akademik tanım

Bu çalışma aşağıdaki şekilde tanımlanabilir:

> IU X-Ray görüntülerinden radyoloji raporu üretmek için DenseNet121 görsel
> özelliklerini, 14 gözlemli train-split eş-oluşum grafiğini ve semantik terim
> temsillerini GHFE içinde birleştiren; labeled ve unlabeled örneklerden
> student/EMA-teacher tutarlılığıyla yararlanan M2 uyumlu yarı-denetimli bir
> medical report generation sistemidir.

Çalışma bir segmentasyon sistemi veya bağımsız klinik tanı aracı olarak
sunulmamalıdır.

## İlgili teknik belgeler

- Ayrıntılı faz ve formüller: `RAMT_PHASES_TECHNICAL_EXPLANATION.md`
- Mimari özeti: `docs/architecture.md`
- Makale karşılaştırması: `docs/paper_results_analysis_tr.md`
- Eğitim ve test komutları: `docs/terminal_commands_tr.md`
- Disease graph hesabı: `scripts/build_disease_graph.py`
- GHFE modeli: `src/models/ghfe/ghfe.py`
- Graph embedding: `src/models/ghfe/graph_embedding.py`
- RAMT eğitimi: `src/training/ramt_trainer.py`
