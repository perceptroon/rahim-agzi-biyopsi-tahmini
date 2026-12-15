"""FAZ 1: VERI HAZIRLAMA (Kitap Bolum 6)

Yapilanlar ve kontrolleri:
  1. Istatistik icermeyen temizlik: imkansiz kayitlar, sizinti sutunlari, %70'ten fazlasi bos sutunlar, bayraklar.
  2. Sabit dis bolmeler: 10 tekrar x 5 kat; butun fazlar bunlari kullanir (bolmeler.csv).
  3. Doldurma her dis turun egitim kisminda ogrenilir: 50 turun hepsinde ogrenilen degerler raporlanir.
  4. Mantik kontrolu: doldurmadan once ve 50 turun hepsinde doldurmadan sonra 10 kural.
Cikti: sonuclar/faz1/Faz1_Veri_Hazirlama.xlsx, sonuclar/faz1/bolmeler.csv

  python faz1_veri_hazirlama.py
"""
import os
import numpy as np
import pandas as pd
import ayarlar as A
from veri import hazirla, dis_bolmeler, egitim_test, ham_oku
from doldurma import Doldurucu, mantik_kontrolu, KURALLAR

CIKIS = os.path.join(A.SONUC, 'faz1')


def main():
    os.makedirs(CIKIS, exist_ok=True)
    X, y, smear, satir, bilgi = hazirla()
    kat = dis_bolmeler(y)
    kontroller = []
    def kontrol(ad, sonuc, aciklama):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if sonuc else 'KALDI', Aciklama=aciklama))

    # ---- 1. Temizlik
    tem = pd.DataFrame([
        dict(Adim='Ham veri', Hasta=bilgi['ham_hasta'], Aciklama=f"{bilgi['ham_sutun']} sutun"),
        dict(Adim='Imkansiz kayit silindi', Hasta=bilgi['hasta'],
             Aciklama=f"Ilk iliski yasi > yas: ham satir {bilgi['silinen_satirlar']} (istatistik icermez)"),
        dict(Adim='Sizinti sutunlari cikarildi', Hasta=bilgi['hasta'], Aciklama=', '.join(A.SIZINTI) + ' (Kitap 4.1)'),
        dict(Adim='%70 ten fazlasi bos sutunlar silindi', Hasta=bilgi['hasta'],
             Aciklama=', '.join(bilgi['silinen_bos_sutunlar']) + ' (Kitap 6.1)'),
        dict(Adim='Cevapsizlik bayraklari eklendi', Hasta=bilgi['hasta'], Aciklama=', '.join(A.BAYRAKLAR)),
        dict(Adim='Modele hazir (doldurma her turun icinde)', Hasta=bilgi['hasta'],
             Aciklama=f"{X.shape[1] - len(A.BAYRAKLAR)} risk faktoru + {len(A.BAYRAKLAR)} bayrak; {bilgi['kanserli']} kanserli"),
    ])
    kontrol('Hasta sayisi 856, kanserli 55', bilgi['hasta'] == 856 and bilgi['kanserli'] == 55, f"{bilgi['hasta']} / {bilgi['kanserli']}")
    kontrol('Silinen imkansiz kayitlar 312 ve 812', bilgi['silinen_satirlar'] == [312, 812], str(bilgi['silinen_satirlar']))

    # ---- 2. Eksik veri tablosu
    kural = {**{c: 'mod (6.2)' for c in A.MOD}, **{c: 'medyan (6.2)' for c in A.MEDYAN},
             **{c: f'kosullu: {b}=0 ise 0, {b}=1 ise kullananlarin medyani (6.6)' for c, b in A.ZINCIR.items()}}
    o = bilgi['bos_oran']
    eks = pd.DataFrame([dict(Sutun=c, Bos_hucre=int(round(o[c] * bilgi['hasta'])), Bos_yuzde=round(100 * o[c], 1),
                             Islem='silindi (6.1)' if c in bilgi['silinen_bos_sutunlar'] else kural.get(c, 'bos hucre yok'))
                        for c in o.index]).sort_values('Bos_yuzde', ascending=False)

    # ---- 3. Bolmeler
    bol = pd.DataFrame({'orijinal_satir': satir, A.HEDEF: y, **{f'Tekrar{r}': kat[r - 1] for r in range(1, A.N_TEKRAR + 1)}})
    bol.to_csv(os.path.join(CIKIS, 'bolmeler.csv'), index=False)
    ozb = pd.DataFrame([dict(Tekrar=r, Kat=k, Hasta=int((kat[r - 1] == k).sum()), Kanserli=int(y[kat[r - 1] == k].sum()))
                        for r in range(1, A.N_TEKRAR + 1) for k in range(1, A.K_DIS + 1)])
    kontrol('Her katta 11 kanserli', (ozb.Kanserli == 11).all(), f"min {ozb.Kanserli.min()}, maks {ozb.Kanserli.max()}")
    kontrol('Her tekrarda her hasta tam bir kez test', all(set(kat[r]) == set(range(1, A.K_DIS + 1)) and (kat[r] > 0).all()
                                                           for r in range(A.N_TEKRAR)), '10 tekrar x 856 hasta')
    kontrol('10 tekrarin bolmeleri birbirinden farkli', len({tuple(k) for k in kat}) == A.N_TEKRAR, 'karistirma calisiyor')

    # ---- 4. Doldurma her turun icinde + %70 kurali her egitim kisminda
    ham = ham_oku(); ham = ham[~(ham['First sexual intercourse'] > ham['Age'])].reset_index(drop=True)
    deg, ihlal_toplam, bos_min = [], {k: 0 for k in KURALLAR}, 1.0
    for r in range(1, A.N_TEKRAR + 1):
        for k in range(1, A.K_DIS + 1):
            tr, te = egitim_test(kat, r, k)
            D = Doldurucu().fit(X.iloc[tr])
            deg.append(dict(Tekrar=r, Kat=k, **D.degerler()))
            Xd = D.transform(X)                                            # test, egitimden ogrenilen degerlerle
            for kk, v in mantik_kontrolu(Xd).items():
                ihlal_toplam[kk] += v
            bos_min = min(bos_min, ham.iloc[tr][bilgi['silinen_bos_sutunlar']].isna().mean().min())
    deg = pd.DataFrame(deg)
    tum = Doldurucu().fit(X)
    dol_oz = pd.DataFrame([dict(Deger=c, Tum_hastalarla=tum.degerler()[c], Turlarda_en_kucuk=deg[c].min(),
                                Turlarda_en_buyuk=deg[c].max(), Farkli_deger_sayisi=deg[c].nunique()) for c in deg.columns[2:]])
    kontrol('%70 kurali her egitim kisminda da gecerli', bos_min > A.BOSLUK_ESIGI, f"egitim kisimlarinda en dusuk bosluk %{100 * bos_min:.1f}")

    # ---- 5. Mantik kontrolu
    once = mantik_kontrolu(X)
    mk = pd.DataFrame([dict(Kural=k, Doldurmadan_once_ihlal=once[k], Doldurmadan_sonra_ihlal_50_turda=ihlal_toplam[k]) for k in KURALLAR])
    kontrol('Doldurmadan once mantik ihlali yok (imkansiz kayitlar silindikten sonra)', sum(once.values()) == 0, str(sum(once.values())))
    kontrol('50 turun hicbirinde doldurma mantik ihlali yaratmadi', sum(ihlal_toplam.values()) == 0, str(sum(ihlal_toplam.values())))

    # ---- 6. Bayraklar (betimsel)
    bay = pd.DataFrame([dict(Bayrak=b, Bayrak_1_olan=int(X[b].sum()), Bunlarda_kanserli=int(y[X[b] == 1].sum()),
                             Bunlarda_kanser_orani_yuzde=round(100 * y[X[b] == 1].mean(), 1),
                             Bayrak_0_olanlarda_kanser_orani_yuzde=round(100 * y[X[b] == 0].mean(), 1)) for b in A.BAYRAKLAR])
    kontrol('Bayrak sayilari 105 ve 119', list(bay.Bayrak_1_olan) == [105, 119], str(list(bay.Bayrak_1_olan)))

    K = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(CIKIS, 'Faz1_Veri_Hazirlama.xlsx')) as w:
        K.to_excel(w, sheet_name='Kontroller', index=False)
        tem.to_excel(w, sheet_name='Temizlik', index=False)
        eks.to_excel(w, sheet_name='Eksik_Veri', index=False)
        dol_oz.to_excel(w, sheet_name='Doldurma_Ozet', index=False)
        deg.to_excel(w, sheet_name='Doldurma_50_Tur', index=False)
        mk.to_excel(w, sheet_name='Mantik_Kontrolu', index=False)
        bay.to_excel(w, sheet_name='Bayraklar', index=False)
        ozb.to_excel(w, sheet_name='Bolmeler_Ozet', index=False)
    print(K.to_string(index=False))
    print('\n==== FAZ 1', 'TAMAM: butun kontroller gecti' if (K.Sonuc == 'GECTI').all() else 'SORUNLU: KALAN kontrol var')


if __name__ == '__main__':
    main()
