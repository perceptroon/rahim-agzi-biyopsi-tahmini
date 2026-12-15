"""FAZ 3: MODEL KARSILASTIRMASI

V4 uzerinde dort model, dengelemesiz, ayni duzenle: DT (karar agaci), LR (lojistik regresyon), GAM, ENS
(guclendirilmis agac toplulugu). Ayar secimi ic dogrulamadaki AUC'ye gore. GAM'in sonucu Faz 2'den kayittan okunur.
Onceden yazilmis karar kurali (ayarlar.py): GAM, en iyi modelden anlamli bicimde kotu cikmadikca nihai modeldir.

  python faz3_modeller.py --deneme
  python faz3_modeller.py --is 12
"""
import argparse, itertools, os
from datetime import datetime
import numpy as np
import pandas as pd
import ayarlar as A
import degerlendirme as D
from veri import hazirla

AD = {'DT': 'Karar agaci', 'LR': 'Lojistik regresyon', 'GAM': 'GAM', 'ENS': 'Guclendirilmis agac toplulugu'}
OLC = ['AUC', 'AUC_KatOrtalamasi', 'PRAUC', 'Duyarlilik', 'Ozgulluk', 'MCC', 'Brier', 'Egitim_AUC', 'IcDogrulama_AUC']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz3'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz3_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, _, _, _ = hazirla()
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y), 'sonuclar/faz1/bolmeler.csv')

    log('==== FAZ 3 basladi')
    cfg = {m: dict(vary=A.NIHAI_VARYASYON, model=m, denge='Dengelemesiz') for m in A.MODELLER}
    K = D.calistir(list(cfg.values()), S, a.isler, log)
    T = {m: D.tekrar_tablosu(K, D.anahtar(c), S, y) for m, c in cfg.items()}
    tam = all(len(T[m]) == S['N_TEKRAR'] for m in A.MODELLER)
    kontrol('Her modelde butun tekrarlar tamam', tam, ', '.join(f'{m}: {len(T[m])}/{S["N_TEKRAR"]}' for m in A.MODELLER))
    kontrol('Her tekrarda 856 hastanin hepsi test edildi',
            all(not np.isnan(s).any() for m in A.MODELLER for (s, *_ ) in D.birlesik(K, D.anahtar(cfg[m]), S, y).values()))
    sabit = sum(1 for r in K if len(set(r['skor'])) == 1)
    kontroller.append(dict(Kontrol='Butun hastalara ayni skoru veren tur (bulgu, hata degil)', Sonuc='BILGI',
                           Aciklama=f'{sabit} / {len(K)} tur'))
    if not tam:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return

    oz = pd.DataFrame([dict(Model=m, Aciklama=AD[m], **D.ozet(T[m], OLC)) for m in A.MODELLER])
    oz['Egitim_test_farki'] = oz.Egitim_AUC_ort - oz.AUC_ort
    en_iyi = oz.loc[oz.AUC_ort.idxmax(), 'Model']
    ikili = []
    for m1, m2 in itertools.combinations(A.MODELLER, 2):
        for o in ['AUC', 'MCC']:
            fark, p, iyi, n = D.eslestirilmis(T[m1], T[m2], o)
            nb = D.nadeau_bengio(K, D.anahtar(cfg[m1]), D.anahtar(cfg[m2]), S) if o == 'AUC' else (np.nan,) * 4
            ikili.append(dict(Model_1=m1, Model_2=m2, Olcut=o, Fark_1_eksi_2=fark, p=p, Model_1_daha_iyi_tekrar=iyi, Tekrar=n,
                              NB_t=nb[1], NB_p=nb[2]))
    ikili = pd.DataFrame(ikili)
    for o in ['AUC', 'MCC']:
        i = ikili.Olcut == o
        ikili.loc[i, 'p_Holm'] = D.holm(ikili.loc[i, 'p'].values)
        if o == 'AUC':
            ikili.loc[i, 'NB_p_Holm'] = D.holm(ikili.loc[i, 'NB_p'].values)
    ikili['Anlamli'] = np.where(ikili.p_Holm < 0.05, 'evet', 'hayir')

    if en_iyi == A.NIHAI_MODEL:
        kalir, karar = True, f'{A.NIHAI_MODEL} en yuksek AUCyi verdi; nihai model olarak kalir.'
    else:
        r = ikili[(ikili.Olcut == 'AUC') & (((ikili.Model_1 == A.NIHAI_MODEL) & (ikili.Model_2 == en_iyi)) |
                                           ((ikili.Model_2 == A.NIHAI_MODEL) & (ikili.Model_1 == en_iyi)))].iloc[0]
        fark = r.Fark_1_eksi_2 if r.Model_1 == A.NIHAI_MODEL else -r.Fark_1_eksi_2
        kalir = not (r.p_Holm < 0.05 and fark < 0)
        karar = (f'En yuksek AUC {en_iyi}. {A.NIHAI_MODEL} bundan {fark:+.3f} farkli, Holm duzeltmeli p = {r.p_Holm:.3f}. '
                 + (f'Anlamli bicimde kotu degil; kural geregi nihai model {A.NIHAI_MODEL} olarak kalir.' if kalir
                    else f'Anlamli bicimde kotu; kural geregi nihai model gozden gecirilmelidir.'))
    log('KARAR: ' + karar)

    ayar = []
    for m in A.MODELLER:
        ks = [x for x in K if x['anahtar'] == D.anahtar(cfg[m])]
        for ad in ks[0]['ayar']:
            v = [x['ayar'][ad] for x in ks]
            if isinstance(v[0], str):
                ayar.append(dict(Model=m, Ayar=ad, Dagilim=pd.Series(v).value_counts().to_dict()))
            else:
                ayar.append(dict(Model=m, Ayar=ad, Medyan=np.median(v), En_kucuk=min(v), En_buyuk=max(v)))

    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz3_Modeller.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        oz.to_excel(w, sheet_name='Ozet', index=False)
        ikili.to_excel(w, sheet_name='Ikili_Karsilastirma', index=False)
        pd.DataFrame([dict(Kural='GAM, en iyi modelden Holm duzeltmeli eslestirilmis testte anlamli bicimde kotu cikmadikca kalir',
                           Sonuc=karar, Nihai_model=A.NIHAI_MODEL if kalir else en_iyi)]).to_excel(w, sheet_name='Karar', index=False)
        pd.DataFrame(ayar).to_excel(w, sheet_name='Secilen_Ayarlar', index=False)
        pd.concat([T[m].assign(Model=m) for m in A.MODELLER]).to_excel(w, sheet_name='Tekrarlar', index=False)
        pd.DataFrame([{**{x: r[x] for x in ['anahtar', 'r', 'k', 'icAUC', 'esik80', 'egitimAUC', 'testAUC', 'sure_dk']},
                       'ayar': str(r['ayar'])} for r in K]).to_excel(w, sheet_name='Katmanlar', index=False)
    print(Kt.to_string(index=False))
    print(oz[['Model', 'AUC_ort', 'AUC_ss', 'PRAUC_ort', 'Duyarlilik_ort', 'Ozgulluk_ort', 'MCC_ort', 'Egitim_test_farki']].round(3).to_string(index=False))
    log('==== FAZ 3 ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU') + ' | ' + karar)


if __name__ == '__main__':
    main()
