"""FAZ 5 EK: LOJISTIK REGRESYON DUYARLILIK ANALIZI (makale icin; danisman maddesi 8)

Amac: nihai GAM'in sonucunu okuyucunun bildigi bir modelle dogrulamak.
  A) Faz 3'te ayni protokolle (ayni bolmeler, ic ice ayar, dengelemesiz, V4) calistirilmis LR'nin kayitlarindan:
     birlesik ve kat ortalamasi AUC, kalibrasyon (Brier, beceri, egim, kesisim), duyarlilik/ozgulluk;
     ayni olcumler GAM icin; GAM ile LR farki icin Nadeau-Bengio testi. YENIDEN EGITIM YOK.
  B) Nihai GAM'la AYNI tarif (doldurma, V4 secimi + bayraklar, ic CV ile Bayes ayari, AUC amaci) LR ile
     856 hastaya bir kez uygulanir; HIV ve hap suresi icin olasilik oranlari (orijinal birimlerde) ve
     200 bootstrap egitimiyle (ayarlar ve sutunlar sabit, GAM egrileriyle ayni yaklasim) %95 guven araligi.
Cikti: sonuclar/faz5/Faz5_LR_Duyarlilik.xlsx
"""
import os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from skopt import gp_minimize
import ayarlar as A, degerlendirme as D
from veri import hazirla
from doldurma import Doldurucu
from secim import sec, BAYRAK
from modeller import ALAN, egit, skor
import faz5_nihai_model as F5



def kayit_olcumleri(K, ank, S, y):
    satir = []
    for r, (s, e8, eY, ks) in D.birlesik(K, ank, S, y).items():
        p0 = np.full(len(y), np.nan)
        for x in ks: p0[x['te']] = x['egitimPoz'] / x['egitimN']
        kes, eg = F5.kalibrasyon_olc(y, s); B1, B0 = float(np.mean((s - y) ** 2)), float(np.mean((p0 - y) ** 2))
        t = s >= e8
        satir.append(dict(Tekrar=r, AUC_birlesik=roc_auc_score(y, s), AUC_kat_ort=np.mean([x['testAUC'] for x in ks]),
                          Brier=B1, Brier_beceri=1 - B1 / B0, Kalibrasyon_egimi=eg, Kalibrasyon_kesisimi=kes,
                          Duyarlilik=(t & (y == 1)).sum() / (y == 1).sum(), Ozgulluk=(~t & (y == 0)).sum() / (y == 0).sum()))
    return pd.DataFrame(satir)


def nihai_lr(X, y, S, bayrak):
    """faz5_nihai_model.nihai_kur ile ayni tarif; yalnizca model LR."""
    dol = Doldurucu().fit(X); Xd = dol.transform(X)
    sutun = sec(Xd, y)[A.NIHAI_VARYASYON] + bayrak
    Xm = Xd[sutun].values.astype(float)
    ts = S['TOHUM'] + 999
    ic = list(StratifiedKFold(S['K_IC'], shuffle=True, random_state=ts).split(Xm, y))
    def amac(p):
        oof = np.full(len(y), np.nan)
        for j, (a, b) in enumerate(ic):
            sc, m = egit('LR', p, Xm[a], y[a], 'Dengelemesiz', ts + j); oof[b] = skor(sc, m, Xm[b])
        return 1 - roc_auc_score(y, oof)
    r = gp_minimize(amac, ALAN['LR'], n_calls=S['N_DENEME'], n_initial_points=S['N_BASLANGIC'], acq_func='EI', random_state=ts)
    sc, m = egit('LR', r.x, Xm, y, 'Dengelemesiz', ts)
    return sutun, Xm, list(r.x), sc, m


def oranlar(sc, m, sutun):
    """Olceklenmis katsayilari orijinal birime cevirir: beta = katsayi / standart sapma."""
    b = m.coef_[0] / sc.scale_
    return dict(zip(sutun, b))


def main():
    S = D.ayar_seti(False); X, y, _, _, _ = hazirla()
    K = [json.loads(l) for l in open(os.path.join(S['KOK'], 'kayitlar.jsonl'), encoding='utf-8')]
    ank = {ad: D.anahtar(dict(vary=A.NIHAI_VARYASYON, model=ad, denge='Dengelemesiz')) for ad in ['GAM', 'LR']}
    print('anahtarlar:', ank)
    T = {ad: kayit_olcumleri(K, k, S, y) for ad, k in ank.items()}
    oz = pd.DataFrame({ad: T[ad].drop(columns='Tekrar').mean() for ad in T}).T
    ss = pd.DataFrame({ad: T[ad].drop(columns='Tekrar').std(ddof=1) for ad in T}).T.add_suffix('_SS')
    fark, t, p, n = D.nadeau_bengio(K, ank['GAM'], ank['LR'], S)
    print(oz.round(4).to_string()); print(ss[['AUC_birlesik_SS', 'AUC_kat_ort_SS']].round(4).to_string())
    print(f'Nadeau-Bengio (GAM - LR, kat AUC): fark {fark:.4f}, p {p:.3f}, kat {n}')

    sutun, Xm, ayar, sc, m = nihai_lr(X, y, S, BAYRAK)
    beta = oranlar(sc, m, sutun)
    print('sutunlar:', sutun); print('ayar (C, ceza):', ayar)
    rng0 = S['TOHUM'] + 5000; B = A.BOOTSTRAP; bs = []
    for b in range(B):
        rng = np.random.default_rng(rng0 + b); i = rng.integers(0, len(y), len(y))
        scb, mb = egit('LR', ayar, Xm[i], y[i], 'Dengelemesiz', rng0 + b); bs.append(oranlar(scb, mb, sutun))
    BS = pd.DataFrame(bs)
    hap = [c for c in sutun if 'Hormonal' in c and 'year' in c][0]; hiv = [c for c in sutun if c == 'STDs:HIV'][0]
    sat = []
    for ad, c, birim in [('HIV (var / yok)', hiv, 1.0), ('Hap kullanim suresi, yil basina', hap, 1.0), ('Hap kullanim suresi, 16 yil / 0 yil', hap, 16.0)]:
        lo, hi = np.percentile(np.exp(BS[c] * birim), [2.5, 97.5])
        sat.append(dict(Etki=ad, Olasilik_orani=float(np.exp(beta[c] * birim)), GA_alt=lo, GA_ust=hi))
    OR = pd.DataFrame(sat); print(OR.round(3).to_string(index=False))
    tum = pd.DataFrame(dict(Sutun=sutun, Beta_orijinal_birim=[beta[c] for c in sutun], OR_birim_basina=[np.exp(beta[c]) for c in sutun],
                            GA_alt=[np.percentile(np.exp(BS[c]), 2.5) for c in sutun], GA_ust=[np.percentile(np.exp(BS[c]), 97.5) for c in sutun]))
    cikis = os.path.join(S['KOK'], 'faz5')
    with pd.ExcelWriter(os.path.join(cikis, 'Faz5_LR_Duyarlilik.xlsx')) as w:
        pd.concat([oz, ss], axis=1).to_excel(w, sheet_name='Ozet')
        for ad in T: T[ad].to_excel(w, sheet_name=f'Tekrarlar_{ad}', index=False)
        pd.DataFrame([dict(Karsilastirma='GAM - LR (kat AUC)', Fark=fark, t=t, p=p, Kat=n)]).to_excel(w, sheet_name='Nadeau_Bengio', index=False)
        OR.to_excel(w, sheet_name='HIV_ve_Hap', index=False); tum.to_excel(w, sheet_name='Tum_Katsayilar', index=False)
        pd.DataFrame(dict(Ayar=['C', 'ceza'], Deger=ayar)).to_excel(w, sheet_name='Nihai_LR_Ayar', index=False)


if __name__ == '__main__':
    main()
