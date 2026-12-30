# Türkçe Anlamsal Arama: BM25, e5 ve Yeniden Sıralama

*Retrieval for Turkish question answering (the search step of a RAG system) on the Turkish part of XQuAD: BM25, multilingual-e5 embeddings, hybrid fusion, a cross-encoder reranker and my own fine-tuning of e5-small on an RTX 3050 Ti. At sentence level, Recall@1 goes from 0.598 (BM25) to 0.741 (e5-base) and 0.841 with reranking; fine-tuning and the hybrid did not help.*

Bir dil modeline belgelerden soru cevaplatırken (RAG) asıl iş, soruya cevap olan metni doğru bulmak. Yanlış metin gelirse model ne kadar iyi olursa olsun cevap yanlış olur. Bu projede Türkçe sorularda bu arama adımını ölçtüm: klasik kelime eşleşmesi, anlam tabanlı vektör arama, ikisinin birleşimi ve yeniden sıralama. Az veriyle ince ayarın işe yarayıp yaramadığına da baktım.

## Veri

[XQuAD](https://github.com/google-deepmind/xquad) (Artetxe ve ark., 2020), Türkçe bölümü. SQuAD'ın 48 Vikipedi makalesinden alınmış 240 paragraf ve 1.190 sorunun profesyonel çevirisi. Lisansı CC BY-SA 4.0.

Her sorunun cevabı tek bir paragrafta. Görev: soruyu alıp bütün belgeler arasından o paragrafı (ya da cevabın geçtiği cümleyi) en üste getirmek.

- **Bölme:** Aynı makalenin soruları birbirine çok benzediği için makaleye göre böldüm (seed 0): 24 makale ince ayar için, 24 makale test için. Test tarafında 555 soru var.
- **Arama havuzu:** Testte arama, iki taraftaki **bütün** belgeler arasında yapılıyor, sadece test makalelerinde değil.
- **İki düzey:**
  - Paragraf düzeyi: 240 paragraf, ortalama 101 kelime.
  - Cümle düzeyi: Paragrafları cümlelere böldüm, 1.218 cümle çıktı (ortalama 20 kelime). Doğru cümle, cevabın başladığı cümle. 1.190 sorunun 20'sinde cevap iki cümleye taşıyor; onlarda da cevabın başladığı cümleyi doğru saydım.

Paragraf düzeyi bu veri için kolay kaldı (240 belge az). Asıl karşılaştırmayı cümle düzeyinde yaptım, çünkü RAG'de metinler genelde küçük parçalara bölünüyor.

Ölçüler: **Recall@k** (doğru belge ilk k sonuçta mı) ve **MRR@10** (doğru belgenin sırasının tersinin ortalaması). Süre, tek bir soru için ekran kartında (FP16) geçen süre. Belgeler önceden vektöre çevrildiği için bu süreye dahil değil.

## Yöntemler

- **BM25 (`rank-bm25`):** Kelime eşleşmesine dayanan klasik yöntem. Metni Türkçe küçük harfe çevirip (I → ı) kelimelere ayırdım. Kök bulma yok.
- **e5-small ve e5-base:** [intfloat/multilingual-e5](https://huggingface.co/intfloat/multilingual-e5-base) modelleri. Soru ve belgeleri vektöre çevirip kosinüs benzerliğine göre sıralıyorum. Modeller "query: " ve "passage: " ön ekleriyle eğitildiği için bu ekleri koydum.
- **Hibrit:** BM25 ve e5-base sıralamalarını Reciprocal Rank Fusion ile birleştirdim (k = 60). Skorların ölçeği farklı olduğu için skorları değil sıraları topluyor.
- **Yeniden sıralama:** İlk 20 adayı [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) ile tekrar sıraladım. Bu bir cross-encoder: soru ve belgeyi birlikte okuyup puan veriyor. Daha doğru ama her aday için ayrı çalıştığı için yavaş. Adayları hem hibritten hem e5-base'den aldım.
- **e5-small ince ayarı (`ince_ayar.py`):** İnce ayar tarafındaki 635 soruyla soru-paragraf ve soru-cümle çiftleri kurdum (1.270 çift). Kayıp, gruptaki diğer metinleri negatif sayan kontrastif kayıp (MultipleNegativesRanking, ölçek 20). Aynı metin bir grupta iki kez olursa yanlış negatif olacağı için grupları buna göre kurdum.
  - AdamW 2e-5, %10 ısınma + lineer azalma, batch 16, FP16, gradyan kırpma, 3 epoch
  - Doğrulama seti ayırmadım, ayarları önceden sabitledim. Testte ayar seçimi yapmadım.
  - Eğitim 52 saniye sürdü (RTX 3050 Ti). Farklı seed ile ikinci kez eğittim.

## Sonuçlar

**Cümle düzeyi** (1.218 cümle, 555 test sorusu):

| Yöntem | R@1 | R@5 | R@10 | MRR@10 | Soru başına |
|---|---|---|---|---|---|
| BM25 | 0,598 | 0,762 | 0,813 | 0,671 | 1,2 ms (işlemci) |
| e5-small | 0,717 | 0,912 | 0,942 | 0,800 | 15 ms |
| e5-small ince ayar (seed 0) | 0,712 | 0,906 | 0,935 | 0,794 | 15 ms |
| e5-small ince ayar (seed 1) | 0,705 | 0,914 | 0,941 | 0,791 | 14 ms |
| e5-base | 0,741 | 0,910 | 0,950 | 0,815 | 18 ms |
| Hibrit (BM25 + e5-base) | 0,672 | 0,879 | 0,914 | 0,757 | 19 ms |
| Hibrit + yeniden sıralama | 0,840 | 0,933 | 0,941 | 0,880 | 121 ms |
| **e5-base + yeniden sıralama** | **0,841** | **0,948** | **0,960** | **0,887** | 124 ms |

**Paragraf düzeyi** (240 paragraf, 555 test sorusu):

| Yöntem | R@1 | R@5 | R@10 | MRR@10 | Soru başına |
|---|---|---|---|---|---|
| BM25 | 0,818 | 0,941 | 0,962 | 0,873 | 0,4 ms (işlemci) |
| e5-small | 0,888 | 0,980 | 0,991 | 0,928 | 12 ms |
| e5-small ince ayar (seed 0) | 0,861 | 0,973 | 0,986 | 0,910 | 12 ms |
| e5-small ince ayar (seed 1) | 0,863 | 0,977 | 0,991 | 0,912 | 12 ms |
| e5-base | 0,908 | 0,987 | 0,991 | 0,943 | 14 ms |
| Hibrit (BM25 + e5-base) | 0,905 | 0,975 | 0,980 | 0,936 | 14 ms |
| **Hibrit + yeniden sıralama** | **0,969** | **0,996** | **0,996** | **0,982** | 415 ms |
| e5-base + yeniden sıralama | 0,968 | 0,995 | 0,995 | 0,980 | 429 ms |

![yöntemlerin karşılaştırması](sonuclar/karsilastirma.png)

Bütün yöntemleri iki kez çalıştırdım (`sonuclar/` ve `sonuclar_s1/`). İnce ayar dışındaki bütün rakamlar iki çalıştırmada birebir aynı çıktı, sadece süreler oynadı (yeniden sıralamada 3-8 ms, diğerlerinde en çok 1 ms civarı).

Cümle düzeyinde, kelime örtüşmesine göre R@1 (sorudaki kelimelerin yüzde kaçı doğru cümlede birebir geçiyor):

| Örtüşme | Soru | BM25 | e5-small | e5-small ince ayar | e5-base | e5-base + yeniden sıralama |
|---|---|---|---|---|---|---|
| %0-30 | 200 | 0,185 | 0,450 | 0,495 | 0,505 | 0,650 |
| %30-50 | 153 | 0,686 | 0,817 | 0,778 | 0,797 | 0,902 |
| %50-70 | 151 | 0,921 | 0,907 | 0,868 | 0,921 | 0,987 |
| %70-100 | 51 | 1,000 | 0,902 | 0,902 | 0,961 | 0,980 |

Soru türüne göre R@1 (cümle düzeyi). Türleri soru kelimesine bakarak kabaca ayırdım, bazı gruplar çok küçük:

| Soru türü | Soru | BM25 | e5-base | e5-base + yeniden sıralama |
|---|---|---|---|---|
| ne / diğer | 184 | 0,554 | 0,750 | 0,815 |
| hangi | 110 | 0,609 | 0,709 | 0,800 |
| zaman / yıl geçen | 82 | 0,707 | 0,768 | 0,878 |
| kim | 68 | 0,529 | 0,706 | 0,794 |
| kaç / ne kadar | 66 | 0,591 | 0,788 | 0,924 |
| neden / nasıl | 27 | 0,593 | 0,667 | 0,889 |
| nerede / nereye | 18 | 0,778 | 0,778 | 1,000 |

## Çıkardığım sonuçlar

- **Kelime eşleşmesi, kelimeler tutmayınca çöküyor.** Sorudaki kelimelerin %30'undan azı doğru cümlede geçiyorsa BM25 sadece 0,185 doğru buluyor, e5-base 0,505. Örtüşme %70'in üstündeyse BM25 hepsini buluyor. Türkçe'de ekler yüzünden "çıkarmayı" ile "çıkartmayı" bile farklı kelime oluyor. Çeviri veri olduğu için soru ile metin farklı kelimelerle yazılmış olabiliyor; bu BM25'i daha da zorluyor olabilir (tahminim).
- **Hibrit burada işe yaramadı.** Genelde BM25 ve vektör aramanın birleşimi önerilir. Ama bu veride BM25 e5'ten çok zayıf. Cümle düzeyinde birleşim, e5-base'in ilk sırada bulduğu 65 soruyu bozdu, sadece 27'sini düzeltti. Ayrı ayrı bakınca da, ilk sırada sadece BM25'in bulduğu 28 soru varken sadece e5-base'in bulduğu 107 soru var. Birleşim iki yöntem yakın güçteyken işe yarıyor; burada zayıf olan güçlüyü aşağı çekti.
- **En büyük kazanç yeniden sıralamada.** Cümle düzeyinde R@1 0,741'den 0,841'e çıktı. 67 soruyu düzeltti, 11'ini bozdu. Bedeli süre: soru başına 18 ms'den 124 ms'ye çıktı. Paragraflar uzun olduğu için paragraf düzeyinde 400 ms'yi geçiyor.
- **Yeniden sıralama, aday listesinde olmayanı bulamaz.** Hibritin ilk 20'sinde doğru cümle olma oranı 0,946, e5-base'inkinde 0,971. Bu yüzden e5-base adaylarıyla R@10 daha yüksek (0,960'a karşı 0,941).
- **İnce ayar genel sonucu iyileştirmedi.** 635 soruyla iki farklı seed'de de e5-small biraz geriledi (cümle R@1 0,717 → 0,712 ve 0,705; paragrafta 0,888 → 0,861 ve 0,863). Cümle düzeyindeki fark küçük: seed 0'da 25 soruyu düzeltip 28'ini bozdu. Kelime örtüşmesi düşük sorularda biraz kazandırdı (0,450 → 0,495), orta örtüşmedeki sorularda kaybettirdi (0,817 → 0,778 ve 0,907 → 0,868). Benim tahminim: e5 zaten çok büyük soru-metin verisiyle eğitilmiş, 24 makalelik dar bir veri onu bu makalelere fazla uydurdu. Kayıp 0,43'ten 0,10'a indi, yani eğitim verisini iyi öğrendi ama bu teste taşınmadı.
- **e5-base, e5-small'dan biraz iyi** (cümle R@1 0,717 → 0,741), sorgu süresi neredeyse aynı. Belge sayısı az olduğu için süreyi asıl soru vektörünü çıkarmak belirliyor.
- **Test seti küçük.** 555 soruda 0,01'lik fark yaklaşık 5-6 soru demek. e5-small ile ince ayarlı hali arasındaki fark bu yüzden anlamlı değil; BM25 ile e5 arasındaki ve yeniden sıralamanın getirdiği fark ise çok daha büyük.

## Yaptığım hatalar

- **Yeniden sıralamayı önce sadece hibritin adaylarıyla kurdum.** İlk çalıştırmada hibritin e5-base'den kötü olduğunu ve aday listesinin yeniden sıralamayı sınırladığını gördüm, e5-base adaylarıyla ikinci bir satır ekledim. Bu satırı test sonuçlarını gördükten sonra eklediğim için tabloda iki satırı da bıraktım. İkisi R@1'de neredeyse aynı (0,840 ve 0,841).
- **İnce ayar betiği ilk çalıştırmada çöktü.** sentence-transformers'ın yeni sürümünde `tokenize` fonksiyonu değişmiş, `preprocess` ile düzelttim.
- **İnce ayarlı modeli önce daha kısa metinle test ettim.** Model 256 token sınırıyla kaydedilmişti, diğerleri testte 512'ye kadar okuyordu. 240 paragrafın 40'ı 256'dan uzun olduğu için sonları kesiliyordu. Sınırı eşitleyip paragraf düzeyini yeniden ölçtüm: R@1 0,859 → 0,861 ve 0,858 → 0,863. Sonuç değişmedi. En uzun cümle 177 token, cümle düzeyi etkilenmedi.
- **Soru türünü kelimeye bakarak ayırdım.** Örneğin "66 milyon yıl önce hangi olay gerçekleşmiştir?" sorusu "yıl" geçtiği için zaman grubuna düştü. Soru türü tablosu bu yüzden kaba bir döküm.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri_indir.py` | XQuAD Türkçe dosyasını indiriyor |
| `veri.py` | okuma, makaleye göre bölme, cümlelere ayırma, Türkçe küçük harf |
| `arama.py` | BM25, e5, hibrit, yeniden sıralama ve ölçüm |
| `ince_ayar.py` | e5-small ince ayarı (düz PyTorch döngüsü) |
| `analiz.py` | kelime örtüşmesi, soru türü, ayrışma, örnekler, grafik |
| `sonuclar/` | ilk çalıştırmanın sonuçları, her soru için doğru belgenin sırası, analiz |
| `sonuclar_s1/` | ikinci çalıştırma (ince ayar seed 1) |
| `sonuclar/ornekler.txt` | sadece BM25'in ya da sadece e5-base'in bulduğu ve hiçbirinin bulamadığı örnek sorular |

## Çalıştırma

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python veri_indir.py
python ince_ayar.py
python arama.py --duzey paragraf
python arama.py --duzey cumle
python ince_ayar.py --seed 1 --kayit model/e5_small_ince_ayar_s1
python arama.py --duzey paragraf --ince_ayar model/e5_small_ince_ayar_s1 --sonuc sonuclar_s1
python arama.py --duzey cumle --ince_ayar model/e5_small_ince_ayar_s1 --sonuc sonuclar_s1
python analiz.py
```

İlk satır PyTorch'un ekran kartı (CUDA) sürümünü kuruyor; Windows'ta sadece `requirements.txt` ile kurulunca işlemci sürümü geliyor. `arama.py` ve `ince_ayar.py` ekran kartı olmadan çalışmıyor.

Modeller ilk çalıştırmada Hugging Face'ten iniyor (e5-small yaklaşık 470 MB, e5-base 1,1 GB, bge-reranker-v2-m3 2,2 GB). Yeniden sıralama modeli FP16'da 4 GB'lık kartta sorunsuz çalıştı. İnce ayarlı modeller `model/` klasörüne kaydediliyor (her biri yaklaşık 470 MB, GitHub'a koymadım).

## Lisans

Kod MIT. XQuAD CC BY-SA 4.0; veriyi bu repoya koymadım, `veri_indir.py` ile indiriliyor. Sadece `sonuclar/ornekler.txt`'deki örnek soru, cevap ve cümleler XQuAD'dan alıntı, onlar da CC BY-SA 4.0. multilingual-e5 modelleri MIT, bge-reranker-v2-m3 Apache-2.0 lisanslı.
