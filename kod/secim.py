"""Kitap 9.2.1 filtre yontemleri, sirali (V0 -> V5). YALNIZCA verilen egitim hastalariyla calisir (Kitap 9.2.4).
Bayraklar suzgecten gecmez; her varyasyona sabit eklenir."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import chi2, mutual_info_classif
import ayarlar as A

SUREKLI = ['Age', 'Number of sexual partners', 'First sexual intercourse', 'Num of pregnancies',
           'Smokes (years)', 'Smokes (packs/year)', 'Hormonal Contraceptives (years)',
           'IUD (years)', 'STDs (number)', 'STDs: Number of diagnosis']
BAYRAK = list(A.BAYRAKLAR)


def sec(Xd, y):
    """Xd: doldurulmus EGITIM verisi, y: biyopsi. Donus: {'V0': [...], ..., 'V5': [...]} (bayraksiz)."""
    X = Xd.drop(columns=[c for c in BAYRAK if c in Xd.columns])
    y = pd.Series(np.asarray(y), index=X.index)
    kateg = [c for c in X.columns if c not in SUREKLI]
    V = {'V0': list(X.columns)}
    var = X.var(ddof=0)                                                          # 1) varyans esigi
    kal = [c for c in X.columns if var[c] >= A.VARYANS_ESIGI]; V['V1'] = kal
    C = X[kal].corr().abs(); ort = C.mean(); sil = []                            # 2) korelasyon filtresi
    for r, a, b in sorted([(C.loc[a, b], a, b) for i, a in enumerate(kal) for b in kal[i + 1:]
                           if C.loc[a, b] > A.KORELASYON_ESIGI], reverse=True):
        if a not in sil and b not in sil:
            sil.append(a if ort[a] >= ort[b] else b)                             # digerleriyle daha iliskili olan gider
    kal = [c for c in kal if c not in sil]; V['V2'] = kal
    kk = [c for c in kal if c in kateg]                                          # 3) Ki-kare (kategorik)
    if kk:
        p = np.nan_to_num(chi2(X[kk], y)[1], nan=1.0)
        kal = [c for c in kal if not (c in kk and p[kk.index(c)] >= A.KIKARE_P)]
    V['V3'] = kal
    disk = [c in kateg for c in kal]                                             # 4) karsilikli bilgi, 20 tohum
    mi = np.array([mutual_info_classif(X[kal], y, discrete_features=disk, random_state=t) for t in range(A.KB_TOHUM_SAYISI)])
    kal = [c for c, s in zip(kal, (mi <= 0).sum(axis=0)) if s <= A.KB_TOHUM_SAYISI // 2]; V['V4'] = kal
    sil = [c for c in kal if c in SUREKLI and                                    # 5) t-testi (surekli)
           stats.ttest_ind(X.loc[y == 0, c], X.loc[y == 1, c]).pvalue >= A.TTEST_P]
    V['V5'] = [c for c in kal if c not in sil]
    return V
