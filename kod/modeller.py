"""Modeller (DT, LR, GAM, ENS), ayar alanlari ve sinif dengeleme (Kitap Bolum 8).
Her egitim su sirayla yapilir: olcekleme yalnizca egitimden -> (dengeleme yalnizca egitime) -> model."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import TomekLinks
from skopt.space import Real, Integer, Categorical
import ayarlar as A

# Model surumu: bir modelin uygulamasi duzeltilirse surumu artar; motor eski surumun kayitlarini kullanmaz.
SURUM = {'DT': 1, 'LR': 2, 'GAM': 1, 'ENS': 1}
# Dengeleme surumu: SMOTE + Tomek 2 -> Tomek baglantisinda yalnizca cogunluk sinifi silinir (Kitap 8.4.3; DEGISIKLIKLER.md)
DENGE_SURUM = {'SMOTE + Tomek': 2}

# Ayar alanlari (Bayes optimizasyonu bunlarin icinde arar)
ALAN = {'DT': [Integer(1, 300, prior='log-uniform', name='min_yaprak')],
        'LR': [Real(1e-4, 1e4, prior='log-uniform', name='C'), Categorical(['l1', 'l2'], name='ceza')],
        'GAM': [Real(1e-3, 1.0, prior='log-uniform', name='ogrenme_hizi'), Integer(10, 500, prior='log-uniform', name='tur_sayisi')],
        'ENS': [Real(1e-3, 1.0, prior='log-uniform', name='ogrenme_hizi'), Integer(10, 500, prior='log-uniform', name='agac_sayisi'),
                Integer(1, 50, prior='log-uniform', name='min_yaprak')]}


def model_kur(ad, p, tohum):
    if ad == 'DT':     # karar agaci
        return DecisionTreeClassifier(min_samples_leaf=int(p[0]), random_state=tohum)
    if ad == 'LR':     # lojistik regresyon
        # saga: standart lojistik regresyon gibi SABIT TERIMI CEZALANDIRMAZ (liblinear cezalandiriyordu; DEGISIKLIKLER.md)
        return LogisticRegression(C=float(p[0]), penalty=str(p[1]), solver='saga', max_iter=20000, tol=1e-4)
    if ad == 'GAM':    # her degisken icin ayri egri, etkilesimsiz (saf GAM)
        return ExplainableBoostingClassifier(interactions=0, learning_rate=float(p[0]), max_rounds=int(p[1]),
                                             early_stopping_rounds=0, validation_size=0, outer_bags=1, inner_bags=0,
                                             max_leaves=2, random_state=tohum, n_jobs=1)
    if ad == 'ENS':    # guclendirilmis agac toplulugu
        return HistGradientBoostingClassifier(learning_rate=float(p[0]), max_iter=int(p[1]), min_samples_leaf=int(p[2]),
                                              max_leaf_nodes=11, early_stopping=False, random_state=tohum)
    raise ValueError(ad)


def _kesikli_yuvarla(Xs, Xref):
    """En fazla 10 farkli degeri olan sutunlar (evet/hayir, kucuk sayimlar) sentetik hastada en yakin gercek
    degere yuvarlanir; gercek hastalar zaten gecerli degerdedir."""
    for j in range(Xs.shape[1]):
        v = np.unique(Xref[:, j])
        if len(v) <= 10:
            Xs[:, j] = v[np.abs(Xs[:, j][:, None] - v[None, :]).argmin(axis=1)]
    return Xs


def egit(ad, p, X, y, denge, tohum):
    """Olcekleme + (dengeleme) + model. Dengeleme YALNIZCA buraya verilen egitim verisine uygulanir (Kitap 8.5)."""
    sc = StandardScaler().fit(X)
    Xs, ys, w = sc.transform(X), y, None
    if denge == 'Sinif agirligi':                                              # Kitap 8.2.3: W_i = N / (K * N_i)
        n1 = y.sum(); n0 = len(y) - n1
        w = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))
    elif denge != 'Dengelemesiz':
        k = A.KOMSU
        ornekleyici = {'SMOTE': SMOTE(k_neighbors=k, random_state=tohum),                              # Kitap 8.3
                       'Borderline-SMOTE': BorderlineSMOTE(kind='borderline-1', k_neighbors=k, m_neighbors=k,
                                                           random_state=tohum),                         # Kitap 8.4.1
                       'ADASYN': ADASYN(n_neighbors=k, random_state=tohum),                             # Kitap 8.4.2
                       'SMOTE + Tomek': SMOTETomek(smote=SMOTE(k_neighbors=k, random_state=tohum),
                                                   tomek=TomekLinks(sampling_strategy='majority'),
                                                   random_state=tohum)}[denge]   # Kitap 8.4.3: YALNIZCA cogunluk silinir
        ref = Xs.copy()
        Xs, ys = ornekleyici.fit_resample(Xs, y)
        Xs = _kesikli_yuvarla(np.asarray(Xs, dtype=float), ref)
    m = model_kur(ad, p, tohum)
    m.fit(Xs, ys, sample_weight=w) if w is not None else m.fit(Xs, ys)
    return sc, m


def skor(sc, m, X):
    return m.predict_proba(sc.transform(X))[:, 1]
