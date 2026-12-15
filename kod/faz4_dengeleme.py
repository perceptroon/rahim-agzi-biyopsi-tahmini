"""FAZ 4: SINIF DENGELEME (Kitap Bolum 8)

V4 uzerinde dort model x alti dengeleme secenegi (dengelemesiz + kitabin bes yontemi), ayni duzenle.
Dengeleme YALNIZCA modelin egitildigi veriye uygulanir: ayar secimindeki her ic egitim katmanina ayri ayri ve dis
egitim kismina. Ic dogrulama katmanlari ve dis test gercek hastalardir, orijinal orandadir (Kitap 8.5).
Dengelemesiz sonuclar Faz 3'ten kayittan okunur. Her yontem, ayni modelin dengelemesiz sonucuyla eslestirilmis
Wilcoxon testiyle karsilastirilir; her model ve olcut icin bes karsilastirmaya Holm duzeltmesi uygulanir.

  python faz4_dengeleme.py --deneme
  python faz4_dengeleme.py --is 12
"""
import argparse, os
from datetime import datetime
import numpy as np
import pandas as pd
import ayarlar as A
import degerlendirme as D
from veri import hazirla

KITAP = {'Dengelemesiz': '-', 'Sinif agirligi': '8.2.3', 'SMOTE': '8.3', 'Borderline-SMOTE': '8.4.1',
         'ADASYN': '8.4.2', 'SMOTE + Tomek': '8.4.3'}
OLC = ['AUC', 'AUC_KatOrtalamasi', 'PRAUC', 'Duyarlilik', 'Ozgulluk', 'MCC', 'GMean', 'Brier']
TEST = ['AUC', 'PRAUC', 'MCC', 'GMean', 'Duyarlilik']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz4'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz4_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, _, _, _ = hazirla()
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y), 'sonuclar/faz1/bolmeler.csv')

    log('==== FAZ 4 basladi')
    cfg = {(m, d): dict(vary=A.NIHAI_VARYASYON, model=m, denge=d) for m in A.MODELLER for d in A.DENGELEME}
    K = D.calistir(list(cfg.values()), S, a.isler, log)
    T = {key: D.tekrar_tablosu(K, D.anahtar(c), S, y) for key, c in cfg.items()}
    eksik = [f'{m}/{d}: {len(T[(m, d)])}' for (m, d) in cfg if len(T[(m, d)]) < S['N_TEKRAR']]
    kontrol('Butun model ve yontemlerde butun tekrarlar tamam', not eksik, 'eksik: ' + ', '.join(eksik) if eksik else f'{len(cfg)} yapilandirma')
    kontrol('Her tekrarda 856 hastanin hepsi test edildi',
            all(not np.isnan(s).any() for c in cfg.values() for (s, *_ ) in D.birlesik(K, D.anahtar(c), S, y).values()))
    kontrol('Test tahminleri yalnizca gercek test hastalarina ait (sentetik hasta teste girmedi)',
            all(len(r['skor']) == len(r['te']) and len(r['te']) in (171, 172) for r in K) if not a.deneme else
            all(len(r['skor']) == len(r['te']) for r in K), 'her turda test = 171 ya da 172 gercek hasta')
    if eksik:
        log('Eksik tur var; ayni komutu tekrar calistirin (hatali turlar yeniden denenir).'); return

    oz = pd.DataFrame([dict(Model=m, Yontem=d, Kitap=KITAP[d], **D.ozet(T[(m, d)], OLC)) for (m, d) in cfg])
    test = []
    for m in A.MODELLER:
        for o in TEST:
            sat = []
            for d in A.DENGELEME[1:]:
                fark, p, iyi, n = D.eslestirilmis(T[(m, d)], T[(m, 'Dengelemesiz')], o)
                nb = D.nadeau_bengio(K, D.anahtar(cfg[(m, d)]), D.anahtar(cfg[(m, 'Dengelemesiz')]), S) if o == 'AUC' else (np.nan,) * 4
                sat.append(dict(Model=m, Olcut=o, Yontem=d, Fark=fark, p=p, Dengelemesizden_iyi_tekrar=iyi, Tekrar=n,
                                NB_t=nb[1], NB_p=nb[2]))
            nbh = D.holm([s_['NB_p'] for s_ in sat]) if o == 'AUC' else [np.nan] * len(sat)
            for s_, ph, nh in zip(sat, D.holm([s_['p'] for s_ in sat]), nbh):
                s_['p_Holm'] = ph; s_['NB_p_Holm'] = nh
                s_['NB_Sonuc'] = (('anlamli ARTIS' if s_['Fark'] > 0 else 'anlamli DUSUS') if nh < 0.05 else 'fark yok') if o == 'AUC' else ''
                s_['Sonuc'] = ('anlamli ARTIS' if s_['Fark'] > 0 else 'anlamli DUSUS') if ph < 0.05 else 'fark yok'
            test += sat
    test = pd.DataFrame(test)
    say = test.groupby('Olcut').Sonuc.value_counts().unstack(fill_value=0).reindex(TEST)
    for c in ['anlamli ARTIS', 'anlamli DUSUS', 'fark yok']:
        if c not in say.columns:
            say[c] = 0
    say = say[['anlamli ARTIS', 'anlamli DUSUS', 'fark yok']].reset_index()
    log('Anlamli artis / dusus (AUC): ' + ' / '.join(str(int(v)) for v in say.loc[say.Olcut == 'AUC', ['anlamli ARTIS', 'anlamli DUSUS']].values[0]))

    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz4_Dengeleme.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        say.to_excel(w, sheet_name='Ozet_Sayim', index=False)
        oz.to_excel(w, sheet_name='Ozet', index=False)
        test.to_excel(w, sheet_name='Wilcoxon_Dengelemesize_karsi', index=False)
        oz.pivot(index='Model', columns='Yontem', values='AUC_ort')[A.DENGELEME].reset_index().to_excel(w, sheet_name='AUC_Tablosu', index=False)
        pd.concat([T[key].assign(Model=key[0], Yontem=key[1]) for key in cfg]).to_excel(w, sheet_name='Tekrarlar', index=False)
        pd.DataFrame([{**{x: r[x] for x in ['anahtar', 'r', 'k', 'icAUC', 'esik80', 'egitimAUC', 'testAUC', 'sure_dk']},
                       'ayar': str(r['ayar'])} for r in K]).to_excel(w, sheet_name='Katmanlar', index=False)
    print(Kt.to_string(index=False)); print(say.to_string(index=False))
    print(oz.pivot(index='Model', columns='Yontem', values='AUC_ort')[A.DENGELEME].round(3).to_string())
    log('==== FAZ 4 ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU'))


if __name__ == '__main__':
    main()
