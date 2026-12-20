# Karşılaştırmalı performans ve emisyon raporu

Trafik ışıksız kavşakta V2V ile haberleşen 8 otonom araç, sabit zamanlı trafik ışığıyla karşılaştırılmıştır. Bu dosya
`scripts/benchmark_report.py` ile sonuç dosyalarından üretilir; elle değiştirmeyin.

## Özet

| Hedef (tez önerisi) | Sonuç (yapay zekâ + güvenlik kuralları) | Durum |
|---|---|---|
| 8+ aracın geçişinde sıfır kaza | 1024 bölümde 0 kaza | sağlandı, yalnızca güvenlik kurallarıyla |
| %95+ başarılı geçiş | %100,0 | sağlandı |
| Beklemede %40+ azalma | %100,0 | sağlandı |
| Enerjide %20+ azalma | %20,0 (19,7–20,3) | **sınırda** |

Sonuçlar 40 s çevrimli ışığa göredir; denenen ışıklar içinde en az bekleten ve en az enerji harcatan budur.
Parantez içindeki değerler %95 güven aralığıdır. Enerji tasarrufu için "yaklaşık %20" denmelidir,
"%20'nin üzerinde" değil.

![Karşılaştırma](figures/benchmark.png)

## Yöntem

- **Senaryo:** Dört yolun her birinde iki araç vardır. İlk araç dur çizgisinden 140–160 m önce, ikincisi onun 20–35 m
  arkasında, 40–50 km/sa hızla başlar. Araçların %60'ı düz gider, %20'si sağa, %20'si sola döner.
- **Eşit koşullar:** Bütün sürücüler aynı 1024 bölümü sürer: aynı başlangıç konumları, hızlar ve yönler. Fizik,
  direksiyon ve viraj hızları da aynıdır.
- **Trafik ışığı:** Sürücüler IDM modelini, SUMO'nun varsayılan ivme ve fren değerleriyle (2,6 ve 4,5 m/s²) kullanır.
  Evreler arasında 3 s sarı ve 2 s herkese kırmızı vardır.
- **Bekleme:** 0,5 m/s'nin altında geçen süre.
- **Batarya enerjisi:** VT-CPEM modeli (Fiori vd., 2016). Frenlemede geri kazanılan enerji düşülür; varışta 50 km/sa
  hıza yeniden çıkma enerjisi eklenir.
- **Elektrikli araçta CO₂:** Türkiye dağıtım şebekesi, 0,474 kg/kWh (2022, ETKB-EVÇED-FRM-042).
- **Benzinli araç:** SUMO'nun HBEFA 3.1 verisine uydurduğu Euro 4 denklemleri (sınıf PC_G_EU4). Aynı sürüşün benzinli
  bir araçla yapıldığı varsayılır.

## Sürüş

| Sürücü | Kazalı bölüm | Tüm araçlar geçti | Bekleme (s) | Yolculuk (s) | 8 aracın geçişi (s) | Araç/saat | Ortalama sarsıntı (m/s³) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Yapay zekâ + kurallar | %0,0 | %100,0 | 0,0 | 19,8 | 25,6 | 1132 | 0,49 |
| Yapay zekâ, kuralsız | %2,1 | %97,9 | 0,0 | 19,7 | 25,5 | 1139 | 0,44 |
| Trafik ışığı, 40 s | %0,0 | %100,0 | 5,9 | 26,8 | 39,1 | 754 | 0,44 |
| Trafik ışığı, 60 s | %0,0 | %100,0 | 8,5 | 29,2 | 44,5 | 672 | 0,41 |
| Trafik ışığı, 80 s, yönler sırayla | %0,0 | %100,0 | 22,4 | 44,3 | 75,2 | 385 | 0,33 |

## Enerji ve emisyon (araç başına)

| Sürücü | Enerji (Wh) | Elektrikli CO₂ (g) | Benzinli CO₂ (g) | Benzinli CO₂, start-stop (g) | Yakıt (g) | NOx (mg) | PM (mg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Yapay zekâ + kurallar | 33,5 | 15,9 | 46,9 | 46,9 | 15,0 | 17,0 | 0,55 |
| Yapay zekâ, kuralsız | 32,9 | 15,6 | 46,5 | 46,5 | 14,8 | 16,8 | 0,53 |
| Trafik ışığı, 40 s | 41,8 | 19,8 | 71,4 | 55,9 | 22,8 | 28,4 | 1,18 |
| Trafik ışığı, 60 s | 42,0 | 19,9 | 77,9 | 55,7 | 24,8 | 31,4 | 1,34 |
| Trafik ışığı, 80 s, yönler sırayla | 46,2 | 21,9 | 116,8 | 58,1 | 37,2 | 49,3 | 2,32 |

Benzinli araç denklemleri duran bir araç için saniyede yaklaşık 2,6 g CO₂ verir. Bu yüksek bir değerdir ve ışıkta
bekleyen araçları olduğundan kötü gösterebilir. Bu nedenle motorun dururken kapandığı start-stop durumu da verilmiştir;
temkinli sonuç odur. PM yalnızca egzozdan çıkan parçacıkları kapsar, fren ve lastik aşınmasını kapsamaz.

## Trafik ışığına göre azalma

| Azalma | Trafik ışığı, 40 s | Trafik ışığı, 60 s | Trafik ışığı, 80 s, yönler sırayla |
| --- | --- | --- | --- |
| Bekleme süresi | %100,0 | %100,0 | %100,0 |
| Yolculuk süresi | %26,0 (25,6–26,5) | %32,2 (31,6–32,8) | %55,3 (55,0–55,6) |
| Batarya enerjisi | %20,0 (19,7–20,3) | %20,4 (20,0–20,7) | %27,6 (27,3–27,9) |
| Benzinli CO₂, start-stop sistemiyle | %16,0 (15,7–16,3) | %15,7 (15,4–16,0) | %19,2 (18,9–19,4) |
| Benzinli CO₂, motor rölantide | %34,3 (33,8–34,7) | %39,8 (39,3–40,3) | %59,8 (59,6–60,0) |
| NOx, motor rölantide | %40,1 (39,6–40,5) | %45,7 (45,2–46,2) | %65,5 (65,2–65,7) |
| PM, motor rölantide | %53,4 (52,8–53,9) | %58,9 (58,3–59,5) | %76,3 (76,0–76,6) |

## Sonuçlar tekrarlanabiliyor mu?

Eğitim, yeni rastgele tohumlarla iki kez baştan yapılmıştır. Her eğitimin son modeli aynı bölümlerde denenmiştir.

| Eğitim | Kazalı bölüm, kuralsız | Kazalı bölüm, kurallarla | Enerji tasarrufu (40 s ışığa göre) |
| --- | --- | --- | --- |
| Asıl model | %2,1 | %0,0 | %20,0 |
| Tekrar, tohum 43 | %0,6 | %0,0 | %21,1 |
| Tekrar, tohum 44 | %1,8 | %0,0 | %20,0 |

Ortalama tasarruf: %20,4. Tekrarlarda güvenlik kurallarının durma payı ikinci aşamada 0,5 m yerine
1,0 m idi.

## PhysX ile doğrulama

Model Newton fizik motorunda (MuJoCo Warp) eğitilmiştir. Aynı bölümler, model yeniden eğitilmeden, tez önerisinde adı
geçen PhysX motorunda da sürülmüştür.

| Fizik motoru | Sürücü | Kazalı bölüm | Tüm araçlar geçti | Bekleme (s) | Enerji (Wh) | Enerji tasarrufu (40 s ışığa göre) |
| --- | --- | --- | --- | --- | --- | --- |
| Newton | Yapay zekâ + kurallar | %0,0 | %100,0 | 0,0 | 33,5 | %20,0 (19,7–20,3) |
| Newton | Yapay zekâ, kuralsız | %2,1 | %97,9 | 0,0 | 32,9 | %21,4 (21,1–21,7) |
| Newton | Trafik ışığı, 40 s | %0,0 | %100,0 | 5,9 | 41,8 | – |
| PhysX | Yapay zekâ + kurallar | %0,0 | %100,0 | 0,0 | 33,3 | %20,2 (19,8–20,5) |
| PhysX | Yapay zekâ, kuralsız | %2,2 | %97,8 | 0,0 | 32,7 | %21,7 (21,4–22,0) |
| PhysX | Trafik ışığı, 40 s | %0,0 | %100,0 | 5,9 | 41,7 | – |

Sonuçlar neredeyse aynıdır; model tek bir fizik motoruna bağlı değildir. Yalnızca görüntüden oluşan yol çizimi PhysX
denemesinde kullanılmamıştır; araçlar ayrı bir zemin üzerinde gittiği için bu, sürüşü etkilemez. Eğitim, arıza testleri
ve ayar karşılaştırması yalnızca Newton ile yapılmıştır.

## Eğitim ayarlarının karşılaştırması

Her denemede tek bir ayar değiştirilip eğitimin birinci aşaması (600 güncelleme) baştan yapılmıştır. Her eğitimin son
modeli, yukarıdaki tekrarlarla aynı 1024 bölümde denenmiştir. Asıl model bundan sonra enerjiye ağırlık veren ikinci bir
aşamadan geçtiği için buradaki tasarruflar onunkinden düşüktür.

| Eğitim | Kazalı bölüm, kuralsız | Tamamlanamayan, kuralsız | Kazalı bölüm, kurallarla | Enerji değişimi, kurallarla (40 s ışığa göre) |
| --- | --- | --- | --- | --- |
| Normal ayarlar, tohum 42 | %2,1 | %0,0 | %0,0 | −%16,9 |
| Normal ayarlar, tohum 43 | %10,7 | %0,0 | %0,0 | −%15,0 |
| Normal ayarlar, tohum 44 | %6,7 | %6,6 | %0,0 | −%12,6 |
| Küçük ağ (256 yerine 128 nöronlu katmanlar) | %1,8 | %0,0 | %0,0 | −%16,1 |
| Büyük öğrenme adımları (KL eşiği 0,01 yerine 0,02) | %6,3 | %1,5 | %0,0 | −%13,3 |
| 512 yerine 128 paralel ortam | %20,5 | %0,0 | %0,0 | −%11,4 |
| Kısa planlama ufku (indirim katsayısı 0,995 yerine 0,99) | %4,6 | %0,0 | %0,0 | −%9,6 |
| Zaman aralığı ödülü yok | %33,4 | %0,0 | %0,0 | %1,1 |

- Denenen hiçbir ayar normal ayarlardan açıkça daha iyi değildir; bu nedenle normal ayarlar korunmuştur.
- Zaman aralığı ödülü gereklidir: onsuz kuralsız kazalar çok artar ve enerji tasarrufu kaybolur.
- 128 ortamlı eğitim üç normal eğitimin hepsinden kötüdür, ama deneyimin yalnızca dörtte birini görmüştür.
- Kısa planlama ufkunda enerji tasarrufu üç normal eğitimin hepsinden düşüktür; kaza oranı onların aralığındadır.
- Küçük ağ ve büyük adımların farkları rastgele tohumların yarattığı farktan ayırt edilemez.

Her değişiklik yalnızca bir kez (tohum 42) eğitilmiştir; bu, sınırlı bir karşılaştırmadır, tam bir hiperparametre
optimizasyonu değildir. Kısa ufuklu ilk eğitim, geçersiz sayı (NaN) üreten bir öğrenme adımıyla bozulmuş ve baştan
yapılmıştır. Nedeni bulunamamıştır. Eğitim programı artık böyle adımları atlar.

## Arıza testleri

Her satır 1024 bölümdür. Sürücü her satırda yapay zekâ + güvenlik kurallarıdır. "Önlemler" arızalara verilen
yanıtlardır: mesaj yaşının hesaba katılması, susan araçlar için anlaşılmış geçiş sırası, LiDAR ile mesafe ölçümü ve
konum doğruluğuna göre ek mesafe.

| Arıza | Kaza, önlemsiz | Kaza, önlemlerle | Tamamlanamayan, önlemsiz | Tamamlanamayan, önlemlerle |
| --- | --- | --- | --- | --- |
| arıza yok | %0,0 | %0,0 | %0,0 | %0,0 |
| mesaj kaybı %50 | %0,0 | %0,0 | %0,0 | %0,0 |
| mesaj kaybı %70 | %0,2 | %0,0 | %0,0 | %0,0 |
| mesaj kaybı %80 | %1,9 | %0,0 | %0,0 | %0,0 |
| mesaj kaybı %90 | %7,9 | %1,8 | %0,0 | %18,0 |
| mesajlar 0,2 s gecikmeli | %1,4 | %0,0 | %0,0 | %0,0 |
| mesajlar 0,5 s gecikmeli | %13,9 | %0,0 | %0,0 | %0,0 |
| 4 s boyunca hiç mesaj yok | %4,7 | %0,0 | %0,0 | %0,0 |
| 8 s boyunca hiç mesaj yok | %28,3 | %0,4 | %0,0 | %0,0 |
| bir aracın vericisi susuyor | %1,6 | %0,0 | %1,6 | %0,0 |
| tüm LiDAR'lar arızalı | %0,0 | %0,0 | %10,5 | %0,0 |
| bir aracın vericisi susuyor + tüm LiDAR'lar arızalı | %10,7 | %6,2 | %21,5 | %50,5 |
| ani fren (5 m/s²) | %0,0 | %0,0 | %0,0 | %0,0 |
| ani fren (6,5 m/s²) | %0,0 | %0,0 | %0,0 | %0,0 |
| mesaj kaybı %30 + mesajlar 0,1 s gecikmeli + ani fren (6,5 m/s²) | %0,0 | %0,2 | %0,0 | %0,0 |
| konum hatası 0,5 m | %0,0 | %0,0 | %0,0 | %0,0 |
| konum hatası 1,0 m | %0,2 | %0,0 | %0,0 | %0,0 |
| konum hatası 2,0 m | %1,8 | %0,5 | %0,0 | %0,0 |
| konum hatası 3,0 m | %8,7 | %2,1 | %0,0 | %0,3 |

![Konum hataları](figures/position_errors.png)

## Sınırlar

- 1024 bölümde sıfır kaza, gerçek kaza oranının sıfır olduğunu kanıtlamaz: %95 güvenle yaklaşık %0,3'ün
  altındadır.
- Sıfır kaza için güvenlik kuralları gereklidir. Yapay zekâ tek başınayken kazalı bölüm oranı: %2,1.
- Yapay zekâ yalnızca hızı belirler; direksiyonu klasik bir denetleyici (Stanley) kullanır.
- Enerji tasarrufu başlangıç mesafesine bağlıdır. Plan hesaplarına göre 80–100 m'den başlayan araçlarda en fazla
  %15–16 mümkündür; 140–160 m bu nedenle seçilmiştir.
- Her bölümde tam 8 araç vardır. Sürekli trafik akışı denenmemiştir; "araç/saat" kavşağın kapasitesi değildir.
- Trafik ışığı sabit zamanlıdır. Trafiğe uyum sağlayan akıllı ışıklarla karşılaştırma yapılmamıştır.
- Yanlış bilgi gönderen araçlar, iki susan araç ve ıslak yol denenmemiştir.
- Arıza testleri yalnızca Newton fizik motorunda yapılmıştır, PhysX ile tekrarlanmamıştır.
