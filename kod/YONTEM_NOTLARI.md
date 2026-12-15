# Yöntem notları (tez yöntem bölümü için)

Bu dosya, danışmanın istediği yöntem bilgilerini ve kısıtları toplar; Faz 9'da tez metnine aktarılacaktır.

## 1. Çıkarılan sütunlar ve gerekçeleri

| Sütun | Gerekçe |
|---|---|
| Hinselmann, Schiller | Kolposkopi bulguları. Biyopsi genellikle bu bulgulara bakılarak alınır; biyopsiyle ilişkileri çok güçlüdür (r = 0,55 ve 0,73). Hedef sızıntısı (Kitap 4.1). |
| Citology (smear) | Risk modeline girdi olarak alınmadı (danışman kararı: "doktor zaten bununla buluyoruz demesin"). Faz 7'de yalnızca modelin smear'i tamamlayıp tamamlamadığını sınamak için kullanılır. |
| Dx, Dx:Cancer, Dx:CIN, Dx:HPV | Aşağıda. |
| STDs: Time since first/last diagnosis | %91,7 boş; %70 kuralı (Kitap 6.1). |

**Dx sütunlarının çıkarılma gerekçesi.** Bu dört sütun hastanın bir tanısı olup olmadığını kaydeder: kanser, servikal intraepitelyal neoplazi (CIN), HPV ve herhangi bir tanı. Bunlar risk faktörü değil, tanı değişkenleridir (tez Ek-1). Kanser ve CIN tanısı kesin olarak dokunun histopatolojik incelemesiyle, yani biyopsiyle konur; veri setinde bu tanıların hedef değişken olan biyopsiden önce mi, yoksa onun sonucu olarak mı kaydedildiği belgelenmemiştir. Sütunlar biyopsiyle güçlü biçimde ilişkilidir: işaretli hastalarda biyopsi pozitifliği %29-33 (Dx:Cancer 18 hastanın 6'sı, Dx:CIN 9 hastanın 3'ü, Dx:HPV 18 hastanın 6'sı, Dx 24 hastanın 7'si), işaretsizlerde %5,8-6,1. Tanının kendisini ya da bir parçasını taşıma ihtimali hedef sızıntısı riski yarattığından (Kitap 4.1) ve modelin amacı biyopsiden önce risk faktörlerinden tahmin yapmak olduğundan, bu sütunlar ihtiyatlı olarak çıkarılmıştır.

## 2. Model: GAM

- **Kütüphane:** InterpretML, `interpret-core` 0.7.8, `ExplainableBoostingClassifier` (Nori ve ark., 2019, arXiv:1909.09223).
- **Etkileşim:** Yok. `interactions=0` ile saf genelleştirilmiş toplamsal model kurulmuştur: log-olasılık = sabit + f₁(x₁) + f₂(x₂) + … ; her risk faktörünün etkisi diğerlerinden bağımsız, ayrı bir eğridir. İkili etkileşim terimleri (GA²M) kullanılmamıştır.
- **Öğrenme:** Eğriler döngüsel gradyan güçlendirmeyle öğrenilir: her turda sırayla bir değişkene küçük bir ağaç (en fazla 2 yaprak) eklenir. MATLAB `fitcgam`'ın (her değişken için güçlendirilmiş ağaçlar) karşılığıdır.
- **Ayarlar:** Öğrenme hızı (0,001-1, logaritmik) ve tur sayısı (10-500, logaritmik) Bayes optimizasyonuyla seçilir. Torbalama yok (`outer_bags=1`, `inner_bags=0`), erken durdurma kapalı, ayrı doğrulama ayırması yok.
- **Diğer modeller (Faz 3):** Karar ağacı (`DecisionTreeClassifier`), lojistik regresyon (`LogisticRegression`, `saga` çözücü, L1/L2), güçlendirilmiş ağaç topluluğu (`HistGradientBoostingClassifier`); scikit-learn 1.8.0.
- **Diğer kütüphaneler:** Python 3.12; scikit-optimize 0.10.2 (Bayes optimizasyonu, Gauss süreci), imbalanced-learn 0.14.2 (SMOTE ailesi), scipy 1.17.1.

## 3. Değerlendirme ve istatistik

- **Dış değerlendirme:** Tabakalı 5 katlı çapraz doğrulama, 10 tekrar (her katta 11 kanserli).
- **Birincil başarı ölçütü:** AUC, 5 katın birleşik test tahminlerinden (55 kanserli). **İkincil:** 5 katın ayrı AUC'lerinin ortalaması (danışman; birleşik hesap, farklı modellerin olasılık ölçekleri birleştiği için sonucu biraz düşürebilir).
- **Nihai modelin kendi verisindeki başarısı raporlanmaz;** başarı yalnızca değerlendirme turlarından gelir.
- **Karşılaştırmalar:** Eşleştirilmiş Wilcoxon işaretli sıra testi (10 tekrarın birleşik AUC'leri), Holm düzeltmesi. Ek olarak Nadeau-Bengio düzeltmeli t-testi (Nadeau ve Bengio, 2003): 50 katın AUC farkları; eğitim setlerinin örtüşmesinden doğan bağımlılık varyansa (1/50 + n_test/n_eğitim ≈ 0,02 + 0,25) çarpanıyla katılır; serbestlik derecesi 49.
- **Eşik:** İç doğrulama tahminlerinde duyarlılık en az %80 olacak en yüksek eşik; dış teste aynen uygulanır.
- **Kalibrasyon:** CV test tahminlerinden: Brier skoru ve herkese eğitim kümesindeki ortalama riski söylemenin Brier'i; Brier beceri skoru; kalibrasyon kesişimi (eğim 1'e sabit) ve eğimi (lojistik yeniden kalibrasyon); 10 eşit grupta gözlenen oranlar (Wilson %95 güven aralığı).
- **Risk faktörü eğrileri:** Nihai modelden; diğer değişkenler medyanda, 856 hastadaki ortalama katkıya göre merkezlenmiş olasılık oranı. %95 güven bandı 200 bootstrap yeniden eğitiminden (ayarlar ve sütunlar sabit).

## 4. Ek analizler

- **Cevapsızlık bayrakları (Fisher kesin testi, iki yönlü):** Enfeksiyon sorularını cevaplamayanlarda kanser oranı %1,9 (105 hastada 2), cevaplayanlarda %7,1 (751 hastada 53); olasılık oranı 0,26, p = 0,053. Spiral/hap sorusunu cevaplamayanlarda %2,5 (119 hastada 3), cevaplayanlarda %7,1 (737 hastada 52); olasılık oranı 0,34, p = 0,069. Fark iki bayrakta da 0,05 düzeyinde anlamlı değildir.
- **Smear'i negatif kadınlar (Faz 7 öncesi):** 812 kadın, 37 kanserli (%4,6); smear'i pozitif 44 kadında 18 kanserli. Her test katına ortalama 7,4 (5-10) smear-negatif kanserli düştüğünden, bu grubun AUC'si 5 katın birleşik tahminlerinden hesaplanacaktır.

- **Testin seçimine duyarlılık (Nadeau-Bengio, danışman isteği):** Hiçbir karar değişmemiştir (V4, GAM ve dengelemesiz kalır; SMOTE + Tomek kitaba uygun hâle getirildikten sonra da); iki testte de hiçbir yöntem AUC'yi anlamlı biçimde artırmamıştır ve farkların yönü aynıdır. Ancak Wilcoxon testinde anlamlı çıkan bütün düşüşler (Faz 2'de V3 ve V5; Faz 4'te 20 karşılaştırmanın 10'u, GAM'da beşi de) Nadeau-Bengio testinde anlamlı değildir (Faz 4'te düzeltme öncesi en küçük p = 0,085; SMOTE + Tomek düzeltmesinden sonra). Wilcoxon, aynı 856 hastanın farklı karıştırmalarındaki tutarlılığı; Nadeau-Bengio, eğitim setlerinin örtüşmesini hesaba katarak yeni hastalara genellemeyi sınar. Tezde "dengeleme işe yaramadı" sağlam bir iddiadır; "dengeleme zarar verdi" yalnızca Wilcoxon'a göre geçerlidir ve öyle yazılmalıdır (Bouckaert ve Frank, 2004).
- **Birleşik ve kat ortalaması AUC:** Kat ortalaması bütün modellerde daha yüksektir (GAM 0,625, LR 0,624, DT 0,618, ENS 0,601). Fark en çok LR'de (0,023), çünkü LR'nin olasılık ölçeği katlar arasında daha çok değişir. Kat ortalamasıyla GAM ile LR neredeyse eşittir; GAM seçimi başarı üstünlüğüne değil yorumlanabilirlik ve kararlılığa dayanır.

- **Güven aralıkları (son denetim):** Tekrarlar arası standart sapma (örneğin AUC 0,613 ± 0,017) yalnızca aynı
  hastaların farklı karıştırmaları arasındaki oynaklıktır; yeni hastalara genellemedeki belirsizliği göstermez. Bu
  yüzden ayrıca Nadeau-Bengio düzeltmeli %95 güven aralığı verilir (50 katın AUC'si, varyans çarpanı 1/50 + 0,25,
  49 sd): nihai GAM kat ortalaması AUC 0,625 (0,552-0,698); birleşik AUC 0,613 için aynı genişlikle yaklaşık
  0,54-0,69; smear-negatif AUC 0,623 (0,529-0,718).
- **Ki-kare hesabı:** scikit-learn'ün `chi2` fonksiyonu, klasik 2×2 tablo testinden biraz farklı p değerleri verir
  (yalnızca "1" sayımlarını kullanır); bütün veride altı kategorik sütunun altısında da karar (p < 0,05) klasik
  testle aynıdır.
- **Korelasyon filtresi:** Kitap bu filtreyi iki sürekli sütun için tanımlar; kod evet/hayır sütunlarını da filtreye
  sokar (Pearson = phi katsayısı). Bütün veride etkilenen sütunlar: STDs (evet/hayır) ile STDs (number), r = 0,92;
  STDs:condylomatosis ile STDs:vulvo-perineal condylomatosis, r = 0,988 (birbirinin neredeyse kopyası). Kararı
  danışmana bırakılan bilinçli bir yorumdur.
- **Kesikli yuvarlama:** Sentetik hastalarda yalnızca en fazla 10 farklı değeri olan sütunlar gerçek değerlere
  yuvarlanır; gebelik sayısı ve ilk ilişki yaşı gibi daha çok değerli sütunlar sürekli kabul edilir.
- **İç doğrulamanın paylaştığı kararlar:** Doldurma ve sütun seçimi her dış turun eğitim kısmında bir kez yapılır;
  ayar ve eşik seçimindeki iç katmanlar bu kararları paylaşır. Dış test tahmini yansız kalır (standart iç içe
  uygulama); iç doğrulamadaki başarı ve seçilen eşik bir miktar iyimser olabilir, bu da yeni hastalarda duyarlılığın
  hedefin (%80) biraz altında kalmasına katkıda bulunabilir.

## 5. Kısıtlar

- **Özellik seçimi:** Kitabın filtre yöntemleri (9.2.1) kullanılmıştır. Kitabın rehberi küçük tıbbi veriler için sarıcı yöntemleri (9.2.2) önermektedir; sarıcı yöntemlerin denenmesi ileriki çalışmalara bırakılmıştır.
- **Duyarlılık:** Eşik iç doğrulamada %80 duyarlılık hedeflenerek seçilmiş, yeni hastalarda ortalama %75 gerçekleşmiştir. Her test katında yalnızca 11 kanserli bulunduğundan bu sapma beklenen düzeydedir; hedef sonuçlara bakılarak değiştirilmemiştir.
- **1000 kadın hesapları** bu verideki kanser oranına (%6,4) göredir; tarama yapılan genel nüfusta oran farklı olabilir.
- **Test sırası:** Veri setinde smear, kolposkopi ve biyopsinin uygulanma sırası belgelenmemiştir.
- **Tek merkez:** Veri tek bir hastaneden gelmektedir; dış doğrulama yapılamamıştır.
- **Güven bantları** ayar ve sütun seçimini sabit tutar; yalnızca modelin öğrenme oynaklığını yansıtır.
- **Kalibrasyon ve aşırı öğrenme (Faz 5):** Kalibrasyon eğimi 0,38'dir; tahminler fazla uçtur. Brier skoru (0,0615), herkese eğitimdeki ortalama riski söylemekten (0,0601) iyi değildir; olasılıklar risk yüzdesi olarak verilemez, model yalnızca sıralama ve eşikle sınıflama için kullanılmalıdır. Yaş, ilk ilişki yaşı ve gebelik sayısı eğrilerindeki dalgalanmalar da aşırı öğrenmeye işaret eder. Torbalama ve tıbbi bilgiye dayalı yön kısıtları gibi düzenlileştirme yollarının denenmesi ileriki çalışmalara bırakılmıştır.

## Kaynaklar

- Nadeau C, Bengio Y. Inference for the generalization error. *Machine Learning*. 2003;52:239–281.
- Bouckaert RR, Frank E. Evaluating the replicability of significance tests for comparing learning algorithms. *PAKDD 2004*, LNCS 3056:3–12.
- Nori H, Jenkins S, Koch P, Caruana R. InterpretML: A unified framework for machine learning interpretability. arXiv:1909.09223. 2019.
