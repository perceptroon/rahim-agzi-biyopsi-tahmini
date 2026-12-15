# Rahim ağzı kanseri risk faktörlerinden biyopsi sonucunun sızıntısız tahmini

Bu depo, Osmaniye Korkut Ata Üniversitesi Lisansüstü Eğitim Enstitüsü'nde hazırlanan
"Rahim Ağzı Kanseri Risk Faktörlerinden Biyopsi Sonucunun Makine Öğrenmesiyle Tahmini ve
Literatürdeki Değerlendirme Hatalarının İncelenmesi" başlıklı yüksek lisans tezinin (Mustafa Şahin, Elektrik-Elektronik Mühendisliği Anabilim Dalı, 2027) analiz kodunu,
sabit çapraz doğrulama bölmelerini ve literatür kodlama dosyalarını içerir.

- Danışman: Dr. Öğr. Üyesi Yavuz Selim İŞLER
- İkinci danışman: Prof. Dr. Selahaddin Batuhan AKBEN

## İçerik

| Klasör | İçerik |
|---|---|
| `kod/` | Protokol (`ayarlar.py`), ortak iç içe değerlendirme motoru, Faz 1–8 programları, değişiklik kaydı |
| `kod/veri/` | UCI Cervical cancer (Risk Factors) veri seti (Fernandes, Cardoso ve Fernandes, 2017; CC BY 4.0) |
| `kod/sonuclar/faz1/bolmeler.csv` | Bütün fazlarda kullanılan sabit bölmeler (tabakalı 5 kat × 10 tekrar) |
| `literatur/Literatur_Tablosu.xlsx` | Bölüm 2'deki 131 yayının ve çıkarılan 23 yayının kodlaması (Ek-D) |
| `literatur/sekil_2_2_veri.csv` | Şekil 2.2 için 84 yayının hata grubu ve bildirdiği biyopsi AUC'si |
| `sekiller/tez_sekilleri.py` | Şekil 2.1, 2.2 ve 3.1'i yeniden çizer |

## Çalıştırma

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd kod
python faz1_veri_hazirlama.py      # ardından faz2 ... faz8 (ayrıntılar: kod/OKU_BENI.txt)
```

Bütün kararlar çalıştırmadan önce `kod/ayarlar.py` dosyasına yazılmıştır; sonuç görüldükten sonra
yapılan değişiklikler gerekçeleriyle `kod/DEGISIKLIKLER.md` dosyasındadır. Bütün tohumlar sabittir.

## Lisans ve atıf

Kod MIT lisansıyla paylaşılmıştır (`LICENSE`). Veri seti UCI Machine Learning Repository'den
CC BY 4.0 lisansıyla alınmıştır: Fernandes, K., Cardoso, J., & Fernandes, J. (2017). Cervical cancer
(Risk Factors) [Dataset]. https://doi.org/10.24432/C5Z310. Bu depoya atıf için `CITATION.cff` dosyasına bakınız.

---
*English summary:* Analysis code, fixed cross-validation splits and literature coding for an M.Sc. thesis
on leakage-free prediction of cervical biopsy outcome from risk factors (UCI dataset) and on two common
evaluation errors (diagnostic tests used as inputs; class balancing before the train/test split).
