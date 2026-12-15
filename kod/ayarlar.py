"""ARASTIRMA PROTOKOLU: butun kararlar burada, calistirmadan ONCE yazilmistir.
Hicbir faz bu dosyadaki bir karari sonuca bakarak degistirmez. Kaynak: S. B. Akben, Matrislerle Veri Bilimi.
"""
import os

KOK = os.path.dirname(os.path.abspath(__file__))
HAM_VERI = os.path.join(KOK, 'veri', 'Cervical_Cancer_Dataset.csv')
SONUC = os.path.join(KOK, 'sonuclar')

# ----------------------------------------------------------------------------- FAZ 1: VERI HAZIRLAMA (Bolum 6)
HEDEF = 'Biopsy'
SMEAR = 'Citology'                      # modele girmez; yalnizca Faz 7'de strateji icin kullanilir

# Bolmeden once yapilan, istatistik icermeyen temizlik (sizinti degildir):
#   Imkansiz kayit: ilk iliski yasi > mevcut yas (2 hasta).
IMKANSIZ_KURAL = 'First sexual intercourse > Age'

# Cevabi ele veren sutunlar (Kitap 4.1, hedef sizintisi): hicbir fazda girdi olarak kullanilmaz.
#   Hinselmann, Schiller: kolposkopi bulgulari; biyopsi bunlara bakilarak alinir.
#   Citology: smear sonucu; risk modeline girmez (Faz 7'de yalnizca tamamlayici analiz).
#   Dx ailesi: tani degiskenleri; tani biyopsiden once mi sonra mi bilinmiyor.
SIZINTI = ['Hinselmann', 'Schiller', 'Citology', 'Dx:Cancer', 'Dx:CIN', 'Dx:HPV', 'Dx']

# %70'ten fazlasi bos sutunlar silinir (Kitap 6.1). Oran hedefe bakmaz; Faz 1 her egitim kisminda da
# %70'in uzerinde oldugunu dogrular.
BOSLUK_ESIGI = 0.70

# Doldurma (Kitap 6.2 ve 6.6); degerler HER DIS TURUN ICINDE yalnizca egitim hastalarindan ogrenilir.
STD = ['STDs', 'STDs (number)', 'STDs:condylomatosis', 'STDs:cervical condylomatosis', 'STDs:vaginal condylomatosis',
       'STDs:vulvo-perineal condylomatosis', 'STDs:syphilis', 'STDs:pelvic inflammatory disease', 'STDs:genital herpes',
       'STDs:molluscum contagiosum', 'STDs:AIDS', 'STDs:HIV', 'STDs:Hepatitis B', 'STDs:HPV']
MOD = STD + ['IUD', 'Hormonal Contraceptives', 'Smokes']                                   # kategorik: mod (6.2)
MEDYAN = ['Number of sexual partners', 'First sexual intercourse', 'Num of pregnancies']  # carpik sayisal: medyan (6.2)
ZINCIR = {'IUD (years)': 'IUD', 'Hormonal Contraceptives (years)': 'Hormonal Contraceptives',
          'Smokes (years)': 'Smokes', 'Smokes (packs/year)': 'Smokes'}                     # kosullu doldurma (6.6)

# Cevapsizlik bayraklari (tezin "cevap vermemek bilgi tasir" hipotezi). Istatistik icermez.
BAYRAKLAR = {'MNAR_STD_FLAG': STD, 'MNAR_MEDICAL_FLAG': ['IUD', 'Hormonal Contraceptives']}

# ----------------------------------------------------------------------------- DEGERLENDIRME DUZENI (butun fazlar)
TOHUM = 1000
N_TEKRAR = 10          # danisman: 5 katli CV, farkli karistirmalarla 10 kez
K_DIS = 5              # her parcada 11 kanserli; AUC birlesik test tahminlerinden (55 kanserli)
K_IC = 10              # ic dogrulama: ayar ve esik secimi, yalnizca egitim kisminda
N_DENEME = 30          # Bayes optimizasyonu deneme sayisi; amac = 1 - (ic CV birlesik tahminlerinin AUC'si)
N_BASLANGIC = 4
HEDEF_DUYARLILIK = 0.80  # danisman: esik, ic dogrulamada duyarlilik >= %80 olacak sekilde secilir
                         # (yeni hastalarda gerceklesen duyarlilik oldugu gibi raporlanir; hedef sonradan degistirilmez)

# ----------------------------------------------------------------------------- FAZ 2: VARYASYONLAR (Kitap 9.2.1)
# Sirali suzgecler; HER DIS TURUN ICINDE yalnizca egitim hastalariyla (Kitap 9.2.4). Bayraklar suzgecten gecmez.
VARYANS_ESIGI = 0.01
KORELASYON_ESIGI = 0.90
KIKARE_P = 0.05
KB_TOHUM_SAYISI = 20   # karsilikli bilgi rastgelelik icerdigi icin 20 tohum, cogunluk karari (ekleme, gerekceli)
TTEST_P = 0.05

# ----------------------------------------------------------------------------- FAZ 3: MODELLER
MODELLER = ['DT', 'LR', 'GAM', 'ENS']

# ----------------------------------------------------------------------------- FAZ 4: SINIF DENGELEME (Kitap 8)
# Dengeleme yalnizca modelin egitildigi veriye; ic dogrulama ve dis test orijinal oranda (Kitap 8.5).
DENGELEME = ['Dengelemesiz', 'Sinif agirligi', 'SMOTE', 'Borderline-SMOTE', 'ADASYN', 'SMOTE + Tomek']
KOMSU = 5              # kitap sayi vermiyor; literatur standardi
# Rastgele alt ornekleme kucuk veri icin onerilmedigi icin disarida (Kitap 8.6).
# Literaturdeki 8 ek yontem ana analizde degil, ek analizde.

# ----------------------------------------------------------------------------- FAZ 5: NIHAI MODEL (danisman)
NIHAI_MODEL = 'GAM'
NIHAI_DENGELEME = 'Dengelemesiz'
NIHAI_VARYASYON = 'V4'
# Onceden yazilmis karar kurali: V4, Faz 2'de en iyi varyasyondan eslestirilmis testte (Holm duzeltmeli)
# anlamli bicimde kotu cikmadigi surece nihai varyasyon olarak kalir.
# Onceden yazilmis karar kurali (Faz 3 sonuclari gorulmeden eklendi): GAM, Faz 3'te en iyi modelden eslestirilmis
# testte (Holm duzeltmeli) anlamli bicimde kotu cikmadigi surece nihai model olarak kalir. Gerekce: yorumlanabilirlik
# (her risk faktorunun etkisi ayri bir egri olarak gosterilebilir).

# Danisman kararlari (Faz 1-4 raporu sonrasi, 18.10.2026):
#   * Torbali / yon kisitli GAM denemesi YAPILMAYACAK (beklenen kazanc cok kucuk); dogrudan Faz 5.
#   * Yeni hastalarda gerceklesen duyarlilik (%80 hedef, ~%75 gerceklesen) oldugu gibi raporlanir.
#   * Sarici yontemler (Kitap 9.2.2) kisitlar bolumune yazilir.
#   * Basari: birlesik AUC (birincil) + 5 katin AUC ortalamasi (ikincil). Nihai modelin kendi verisindeki basarisi yazilmaz.
#   * Karsilastirmalarda Wilcoxon + Holm'un yanina Nadeau-Bengio duzeltmeli t-testi (50 katin AUC farklari).
#   * Kalibrasyon ozellikle incelenir; risk faktoru egrileri guven bandiyla.
BOOTSTRAP = 200        # risk faktoru egrilerinin guven bandi icin

# ----------------------------------------------------------------------------- FAZ 6: OGRENME EGRISI
OGRENME_ORANLARI = [0.2, 0.4, 0.6, 0.8, 1.0]   # her dis turun egitim kisminin bu orani (tabakali), her sey ic ice
# Egri uzatmasi: AUC(n) = a - b * n^(-c); 10 tekrar bootstrap ile (1000 kez) guven araligi. Kaba tahmindir.
UZATMA_BOOTSTRAP = 1000
HEDEF_AUC = [0.65, 0.70]   # 0,70: "kabul edilebilir ayirt etme" alt siniri (Hosmer ve Lemeshow)
# Onceden yazilmis yorum kurallari:
#   "Daha fazla hasta" isareti: test AUC son aralikta (%80 -> %100) artiyor VE %100'de egitim-test farki >= 0,10.
#   "Yeni degisken" isareti: uzatilmis egrinin tavani (a) 0,70'in altinda; yani bu degiskenlerle hasta sayisi
#   artsa da kabul edilebilir ayirt etmeye ulasilamiyor.
#   Uzatma guvenilirligi (Faz 6 denemesinden sonra, gercek sonuc gorulmeden eklendi): tavan sinira dayanirsa
#   (a >= 0,99) ya da tavanin %95 guven araligi 0,20'den genisse uzatma GUVENILIR DEGIL sayilir; "yeni degisken"
#   isareti "belirlenemedi" olarak raporlanir ve soru Riley senaryolariyla (mevcut C ile C = 0,70) cevaplanir.
UZATMA_TAVAN_SINIRI = 0.99
UZATMA_GA_GENISLIGI = 0.20
# Riley orneklem hesabi (BMJ 2020; Stat Med 2019, 2021): kuculme S = 0,9; Nagelkerke iyimserligi 0,05;
# genel risk hassasiyeti +-0,05. Aday parametre sayisi P SECIM ONCESI sayilir (Riley): ana hesap 28
# (26 risk faktoru + 2 bayrak). Duyarlilik: 9 (V4'un son sutunlari, alt sinir) ve 56 (GAM'in egrisel terimleri
# icin degisken basina kabaca 2 serbestlik derecesi). C: Faz 5'teki birlesik AUC; ayrica 0,65 / 0,70 / 0,75.
RILEY_P = {'Ana: secim oncesi 28 aday': 28, 'Duyarlilik: V4 son 9 sutun': 9, 'Duyarlilik: GAM egrileri ~56': 56}
RILEY_C_SENARYO = [0.65, 0.70, 0.75]

# ----------------------------------------------------------------------------- FAZ 7: SMEAR (tamamlayici)
# Danisman: "Tibben sizinti degilse olabilir... doktor zaten bununla buluyoruz demesin." Smear modele GIRDI OLARAK
# GIRMEZ; risk modeli nihai tariftir (V4, GAM, dengelemesiz; Faz 5 kayitlari). Smear yalnizca stratejiyi tanimlar.
# Stratejiler (esikler HER TURDA YALNIZCA EGITIM hastalarinin ic dogrulama tahminlerinden):
#   Yalnizca smear; smear + smear-negatiflerin en riskli %q'su (q asagida); smear + toplam duyarlilik >= %80;
#   yalnizca risk modeli (duyarlilik >= %80, Faz 5 kurali).
SMEAR_DILIMLERI = [0.10, 0.20, 0.30]
# Birincil soru: smear'i negatif kadinlarda risk modelinin AUC'si 0,5'ten buyuk mu?
#   Onceden yazilmis kural: Nadeau-Bengio tek orneklem testi (50 kat, smear-negatif AUC - 0,5) p < 0,05 ise
#   "katki var". Wilcoxon (10 tekrarin birlesik AUC'si - 0,5) yaninda raporlanir.
# Karar egrisi: olasiliklar her turda YALNIZCA egitimin ic dogrulama tahminleriyle lojistik olarak yeniden
#   kalibre edilir (siralama, yani AUC degismez); birincil analiz bu. Ham olasiliklarla analiz duyarlilik analizi.
KARAR_EGRISI_ESIKLERI = [0.02, 0.03, 0.04, 0.05, 0.064, 0.08, 0.10, 0.12, 0.15, 0.20]

# ----------------------------------------------------------------------------- FAZ 8: YONTEMSEL GOSTERIMLER
# Danisman: "Ayni sistemde 3 hata: bolmeden once dengeleme, ayarlari hata oraniyla secme, sutun secimini tum veriyle
# yapma. Bulunacak: her hatanin AUC'yi ne kadar degistirdigi; AUC'nin 0,66'dan 0,61'e dusus aciklamasi."
#   Hata 1 - Bolmeden once dengeleme: doldurma, V4 secimi ve SMOTE 856 hastanin hepsine uygulanir, SONRA 5 katli
#     CV x 10 (GAM, AUC amacli ayar). Dogrusu: Faz 4'te GAM + SMOTE (dengeleme her turun icinde) ve dengelemesiz GAM.
#     Iki AUC raporlanir: sentetik hastalar dahil test ve yalnizca gercek test hastalari.
#   Hata 2 - Ayarlari hata oraniyla secmek: dort model, V4, dengelemesiz; ic dogrulamada 0,5 esigindeki hata orani
#     en dusuk ayar. Dogrusu: Faz 3 (AUC amacli). Ayrica butun hastalara ayni skoru veren tur sayisi.
#   Hata 3 - Sutun secimini tum veriyle yapmak (GAM, V4, dengelemesiz):
#     (a) doldurma da secim de 856 hastanin hepsiyle; (b) yalnizca secim 856 hastayla, doldurma her turun icinde.
#     Dogrusu: Faz 2-5 (her sey ic ice).
#   Eslestirilmis testler (Hata 2 ve 3; ayni bolmeler): Wilcoxon + Holm ve Nadeau-Bengio.
#   0,66 -> 0,61 koprusu (eski uygulamaya en yakin durumdan nihai sonuca):
#     A: tum veriyle secim + katlarin ortalamasi AUC (eski %20'lik test setlerinin ortalamasina en yakin hesap)
#     B: tum veriyle secim + birlesik AUC
#     C: ic ice secim + birlesik AUC (nihai, 0,613)
#     A -> B: AUC hesaplanis bicimi; B -> C: secim sizintisi. Ayrica tek bir %20'lik test setinin AUC oynakligi
#     (50 katin AUC dagilimi) eski tek-sayi sonuclarin ne kadar oynak oldugunu gosterir.

# ----------------------------------------------------------------------------- FAZ 7b: SMEAR'LI MODEL (IKINCIL ANALIZ)
# Kullanici istegi (Faz 9 sonrasi, sonuc gorulmeden): smear modele girdi olarak eklenirse AUC kac olur?
# Nihai modeli DEGISTIRMEZ; ikincil analiz olarak raporlanir. Tarif nihai tarifin aynisi (V4 + bayraklar, GAM,
# dengelemesiz, ayni bolmeler, her sey ic ice); smear (Citology) suzgecten gecmeden sabit bir sutun olarak eklenir.
# Karsilastirmalar (Wilcoxon + Nadeau-Bengio):
#   smear'li model - yalnizca smear (tek basina test)  -> risk faktorlerinin smear'e kattigi
#   smear'li model - yalnizca risk faktorleri (Faz 5)  -> smear'in risk faktorlerine kattigi
# Danismanin "doktor zaten bununla buluyoruz demesin" kaygisi icin artisin kaynagi bu iki farkla raporlanir.
SMEAR_GIRDI_SUTUN = 'Citology'

# ----------------------------------------------------------------------------- FAZ 8 EKI: DORDUNCU HATA (danisman, nihai rapor sonrasi)
# "Faz 8'e dorduncu hata olarak tani testlerinin (Hinselmann, Schiller, smear, Dx sutunlari) girdi yapilmasini ekle;
# literaturde en sik gorulen hata bu." Nihai tarif aynen (V4 + bayraklar, GAM, dengelemesiz, ayni bolmeler, her sey
# ic ice); tani sutunlari suzgecten gecmeden sabit sutun olarak eklenir (bos hucreleri yok). Uc bicimde olculur:
#   4a tumu (Hinselmann, Schiller, Citology, Dx ailesi) - asil hata
#   4b yalnizca kolposkopi bulgulari (Hinselmann, Schiller)
#   4c yalnizca Dx ailesi
# Dogrusu: nihai model (Faz 5). Eslestirilmis Wilcoxon + Nadeau-Bengio. (Yalnizca smear: Faz 7b; sizinti sayilmaz.)
TANI_GRUPLARI = {'tum': ['Hinselmann', 'Schiller', 'Citology', 'Dx:Cancer', 'Dx:CIN', 'Dx:HPV', 'Dx'],
                 'kolposkopi': ['Hinselmann', 'Schiller'],
                 'dx': ['Dx:Cancer', 'Dx:CIN', 'Dx:HPV', 'Dx']}
