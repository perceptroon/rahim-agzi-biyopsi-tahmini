# Değişiklik kaydı

Protokolde (ayarlar.py) sonuç görüldükten sonra yapılan her değişiklik burada, gerekçesiyle kayıtlıdır.

## 1. LR uygulaması düzeltildi (Faz 3 sonrasında)

- **Ne:** Lojistik regresyonun çözücüsü `liblinear` yerine `saga` yapıldı. Model, ayar alanı ve
  değerlendirme düzeni değişmedi.
- **Neden:** `liblinear`, standart lojistik regresyondan farklı olarak sabit terimi de cezalandırır.
  Ayar optimizasyonu 50 turun 47'sinde güçlü düzenlileştirme (C = 0,0001) seçince sabit terim sıfıra
  çekildi ve model bütün hastalara %49-50 kanser olasılığı verdi (gerçek oran %6,4). AUC etkilenmedi,
  ama olasılıklar (Brier 0,235) ve iç doğrulamada seçilen eşiğin yeni hastalara taşınması bozuldu
  (duyarlılık hedefi %80 iken %46). `saga` sabit terimi cezalandırmaz; aynı ayarla olasılıklar %6,4
  civarında çıkar.
- **Tür:** Uygulama hatası düzeltmesi; yöntem değişikliği değildir. Faz 3'te yalnızca LR yeniden
  hesaplandı (motor, modele sürüm numarası ekleyerek eski kayıtları kullanmaz).

## 2. SMOTE + Tomek kitaba uygun hâle getirildi (son denetimde)

- **Ne:** Tomek temizliği yalnızca çoğunluk sınıfını silecek şekilde ayarlandı
  (`TomekLinks(sampling_strategy='majority')`).
- **Neden:** Kitap 8.4.3'e göre Tomek bağlantısında yalnızca çoğunluk sınıfına ait nokta silinir,
  azınlık noktasına dokunulmaz; iki noktayı da silmek varsayılan davranış değildir. imbalanced-learn'ün
  `SMOTETomek` sınıfı ise varsayılan olarak iki noktayı da siler (`sampling_strategy='all'`); kod bu
  varsayılanı kullanıyordu. Denemede eski hâl 8 azınlık örneğini de siliyordu, yeni hâl hiçbirini silmiyor.
- **Tür:** Kitaba uygunluk düzeltmesi. Yalnızca Faz 4'teki SMOTE + Tomek (dört model) yeniden hesaplanır;
  motor, dengelemeye sürüm numarası ekleyerek eski kayıtları kullanmaz. Diğer bütün sonuçlar değişmez.

## 3. Yaş gruplarına göre alt grup performansı eklendi (tez yazımı aşamasında)

- **Ne:** `faz5_yas_gruplari.py` eklendi. Nihai modelin (V4, GAM, dengelemesiz) 10 tekrardaki çapraz
  doğrulama test tahminleri kayıtlardan okunur ve yaş gruplarına ayrılır: 21 yaş altı, 21-29 yaş,
  30 yaş ve üstü. Her grupta AUC (10 tekrarın ortalaması ve standart sapması), duyarlılık ve özgüllük
  hesaplanır; duyarlılık ve özgüllükte her hastaya kendi katının eşiği uygulanır. Çıktı:
  `sonuclar/faz5/Faz5_Yas_Gruplari.xlsx`.
- **Neden:** TRIPOD+AI, model performansının alt gruplarda da raporlanmasını ister. Grup sınırları
  sonuçlar görülmeden ABD Önleyici Hizmetler Görev Gücü'nün tarama önerisinden alındı (USPSTF, JAMA
  2018;320(7):674-686): 21 yaş altında tarama önerilmez, 21-29 yaşta sitoloji, 30 yaş ve üstünde HPV
  temelli tarama seçenekleri vardır.
- **Tür:** Ek raporlama. Hiçbir model yeniden eğitilmedi; mevcut kayıtlar kullanıldı ve diğer bütün
  sonuçlar değişmedi.

## 4. Şekil eksen yazıları düzeltildi (tez yazımı aşamasında)

- **Ne:** `faz5_nihai_model.py` (kalibrasyon şekli) ve `faz7_smear.py` (smear analizi şekli) içindeki
  "kanser oranı / kanser olasılığı / kanserli" eksen yazıları "biyopsi pozitif" olarak değiştirildi.
- **Neden:** Veri setinin açıklaması pozitif biyopsinin kanser mi öncül lezyon mu olduğunu söylemez;
  "kanserli" demek bulgunun söylediğinden fazlasını iddia eder.
- **Tür:** Yalnızca yazı değişikliği. Şekiller orijinal kayıtlardan yeniden çizildi; kalibrasyon grupları
  ve tahmin dağılımı orijinal çıktıyla birebir aynıdır.

## 5. Lojistik regresyon duyarlılık analizi eklendi (makale için)

- **Ne:** `faz5_lr_duyarlilik.py` eklendi. (A) Faz 3'te aynı protokolle (aynı bölmeler, iç içe ayar,
  dengelemesiz, V4) değerlendirilen lojistik regresyonun kayıtlarından birleşik ve kat ortalaması AUC,
  Brier, kalibrasyon eğimi, duyarlılık ve özgüllük; aynı ölçümler GAM için; GAM ile LR farkı için
  Nadeau-Bengio testi. (B) Nihai GAM'la aynı tarifle (doldurma, aynı sütunlar, iç CV ile Bayes ayarı)
  856 hastaya bir kez uygulanan nihai LR modelinde HIV ve hap kullanım süresi için olasılık oranları;
  %95 güven aralıkları ayarlar ve sütunlar sabit tutulan 200 bootstrap eğitiminden. Çıktı:
  `sonuclar/faz5/Faz5_LR_Duyarlilik.xlsx`.
- **Neden:** Nihai GAM'ın sonucunu okuyucunun bildiği bir modelle doğrulamak; LR kat ortalaması AUC'de
  GAM'la neredeyse eşittir ve aşırı öğrenme göstermez.
- **Tür:** Ek raporlama. Bölüm (A) yeniden eğitim yapmaz; bölüm (B) yalnızca ek bir LR modeli kurar.
  Nihai GAM ve diğer bütün sonuçlar değişmedi.
