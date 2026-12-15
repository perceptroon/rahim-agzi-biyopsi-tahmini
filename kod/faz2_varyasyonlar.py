"""FAZ 2: VARYASYONLAR (Kitap 9.2.1)

V0 (suzgecsiz) ve bes varyasyon (V1-V5) ayni duzenle karsilastirilir: dengelemesiz GAM, doldurma ve suzgecler
HER DIS TURUN ICINDE yalnizca egitim hastalariyla. Onceden yazilmis karar kurali (ayarlar.py) uygulanir:
V4, en iyi varyasyondan eslestirilmis testte (Holm duzeltmeli) anlamli bicimde kotu cikmadikca nihai varyasyondur.

  python faz2_varyasyonlar.py --deneme       (kisa deneme, birkac dakika; sonuclar/deneme)
  python faz2_varyasyonlar.py --is 12        (tam calistirma)
"""
import argparse, os
from collections import Counter
from datetime import datetime
import numpy as np
import pandas as pd
import ayarlar as A
import degerlendirme as D
from veri import hazirla
from doldurma import Doldurucu
from secim import sec, BAYRAK

VARY = ['V0', 'V1', 'V2', 'V3', 'V4', 'V5']
OLC = ['AUC', 'AUC_KatOrtalamasi', 'PRAUC', 'Duyarlilik', 'Ozgulluk', 'MCC', 'Brier', 'Sutun_sayisi']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz2'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz2_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, _, _, _ = hazirla()
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y), 'sonuclar/faz1/bolmeler.csv')

    log('==== FAZ 2 basladi')
    cfg = {v: dict(vary=v, model='GAM', denge='Dengelemesiz') for v in VARY}
    K = D.calistir(list(cfg.values()), S, a.isler, log)
    T = {v: D.tekrar_tablosu(K, D.anahtar(c), S, y) for v, c in cfg.items()}
    tam = all(len(T[v]) == S['N_TEKRAR'] for v in VARY)
    kontrol('Her varyasyonda butun tekrarlar tamam', tam, ', '.join(f'{v}: {len(T[v])}/{S["N_TEKRAR"]}' for v in VARY))
    kapsama = all(not np.isnan(s).any() for v in VARY for (s, *_ ) in D.birlesik(K, D.anahtar(cfg[v]), S, y).values())
    kontrol('Her tekrarda 856 hastanin hepsi test edildi', kapsama)
    if not tam:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return

    oz = pd.DataFrame([dict(Varyasyon=v, **D.ozet(T[v], OLC)) for v in VARY])
    en_iyi = oz.loc[oz.AUC_ort.idxmax(), 'Varyasyon']
    kars = []
    for v in VARY:
        if v == en_iyi:
            continue
        fark, p, iyi, n = D.eslestirilmis(T[v], T[en_iyi], 'AUC')
        _, nb_t, nb_p, nk = D.nadeau_bengio(K, D.anahtar(cfg[v]), D.anahtar(cfg[en_iyi]), S)
        kars.append(dict(Varyasyon=v, En_iyi=en_iyi, AUC_farki=fark, p=p, Varyasyonun_daha_iyi_oldugu_tekrar=iyi, Tekrar=n,
                         NB_t=nb_t, NB_p=nb_p))
    kars = pd.DataFrame(kars)
    if len(kars):
        kars['p_Holm'] = D.holm(kars.p.values); kars['Anlamli'] = np.where(kars.p_Holm < 0.05, 'evet', 'hayir')
        kars['NB_p_Holm'] = D.holm(kars.NB_p.values); kars['NB_Anlamli'] = np.where(kars.NB_p_Holm < 0.05, 'evet', 'hayir')
    if en_iyi == A.NIHAI_VARYASYON:
        karar = f'{A.NIHAI_VARYASYON} en yuksek AUCyi verdi; nihai varyasyon olarak kalir.'
        kalir = True
    else:
        s4 = kars[kars.Varyasyon == A.NIHAI_VARYASYON].iloc[0]
        kalir = not (s4.p_Holm < 0.05 and s4.AUC_farki < 0)
        karar = (f'En yuksek AUC {en_iyi}. {A.NIHAI_VARYASYON} bundan {s4.AUC_farki:+.3f} farkli, Holm duzeltmeli p = {s4.p_Holm:.3f}. '
                 + (f'Anlamli bicimde kotu degil; kural geregi nihai varyasyon {A.NIHAI_VARYASYON} olarak kalir.' if kalir
                    else f'Anlamli bicimde kotu; kural geregi nihai varyasyon {en_iyi} olmalidir.'))
    log('KARAR: ' + karar)

    say = []
    for v in VARY:
        ks = [r for r in K if r['anahtar'] == D.anahtar(cfg[v])]
        c = Counter(s for r in ks for s in r['sutunlar'] if s not in BAYRAK)
        say += [dict(Varyasyon=v, Sutun=s, Secildigi_tur=n, Toplam_tur=len(ks), Yuzde=round(100 * n / len(ks), 1)) for s, n in c.items()]
    say = pd.DataFrame(say).sort_values(['Varyasyon', 'Yuzde'], ascending=[True, False])
    Xd = Doldurucu().fit(X).transform(X); L = sec(Xd, y)
    tum = pd.DataFrame([dict(Varyasyon=v, Sutun_sayisi=len(L[v]), Sutunlar=', '.join(L[v])) for v in VARY])

    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz2_Varyasyonlar.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        oz.to_excel(w, sheet_name='Ozet', index=False)
        kars.to_excel(w, sheet_name='Karsilastirma', index=False)
        pd.DataFrame([dict(Kural='V4, en iyi varyasyondan Holm duzeltmeli eslestirilmis testte anlamli bicimde kotu cikmadikca kalir',
                           Sonuc=karar, Nihai_varyasyon=A.NIHAI_VARYASYON if kalir else en_iyi)]).to_excel(w, sheet_name='Karar', index=False)
        say.to_excel(w, sheet_name='Sutun_Sikligi', index=False)
        tum.to_excel(w, sheet_name='Tum_Veri_Listeleri', index=False)
        pd.concat([T[v].assign(Varyasyon=v) for v in VARY]).to_excel(w, sheet_name='Tekrarlar', index=False)
        pd.DataFrame([{**{x: r[x] for x in ['anahtar', 'r', 'k', 'icAUC', 'esik80', 'egitimAUC', 'testAUC', 'sure_dk']},
                       'ayar': str(r['ayar']), 'sutunlar': ', '.join(r['sutunlar'])} for r in K]).to_excel(w, sheet_name='Katmanlar', index=False)
    print(Kt.to_string(index=False))
    print(oz[['Varyasyon', 'Sutun_sayisi_ort', 'AUC_ort', 'AUC_ss', 'PRAUC_ort', 'Duyarlilik_ort', 'Ozgulluk_ort']].round(3).to_string(index=False))
    log('==== FAZ 2 ' + ('TAMAM' if (Kt.Sonuc == 'GECTI').all() else 'SORUNLU') + ' | ' + karar)


if __name__ == '__main__':
    main()
