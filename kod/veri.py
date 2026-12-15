"""Ham veriden modele hazir veriye: yalnizca ISTATISTIK ICERMEYEN adimlar (bolmeden once yapilabilir).
Doldurma ve sutun secimi gibi veriden ogrenen adimlar burada YAPILMAZ; her dis turun icinde yapilir."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import ayarlar as A


def ham_oku():
    return pd.read_csv(A.HAM_VERI, na_values='?')


def hazirla():
    """Donus: X (eksik hucreler BOS haliyle), y, smear, orijinal satir no, bilgi."""
    raw = ham_oku()
    bilgi = {'ham_hasta': len(raw), 'ham_sutun': raw.shape[1]}
    imk = raw['First sexual intercourse'] > raw['Age']                    # NaN karsilastirmasi False -> silinmez
    bilgi['silinen_satirlar'] = raw.index[imk].tolist()
    d = raw[~imk].copy()
    y = d[A.HEDEF].astype(int).values
    smear = d[A.SMEAR].astype(int).values
    X = d.drop(columns=A.SIZINTI + [A.HEDEF])
    oran = X.isna().mean()
    bilgi['bos_oran'] = oran
    bilgi['silinen_bos_sutunlar'] = oran.index[oran > A.BOSLUK_ESIGI].tolist()
    X = X.drop(columns=bilgi['silinen_bos_sutunlar'])
    for ad, sutunlar in A.BAYRAKLAR.items():                              # istatistik icermez
        X[ad] = d[sutunlar].isna().any(axis=1).astype(int)
    bilgi['hasta'] = len(y); bilgi['kanserli'] = int(y.sum())
    return X.reset_index(drop=True), y, smear, d.index.values, bilgi


def dis_bolmeler(y):
    """Butun fazlarin kullanacagi SABIT dis bolmeler: tekrar r icin her hastanin kat numarasi (1..K)."""
    kat = np.zeros((A.N_TEKRAR, len(y)), dtype=int)
    for r in range(1, A.N_TEKRAR + 1):
        skf = StratifiedKFold(A.K_DIS, shuffle=True, random_state=A.TOHUM + r)
        for k, (_, te) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
            kat[r - 1, te] = k
    return kat


def egitim_test(kat, r, k):
    te = np.where(kat[r - 1] == k)[0]
    tr = np.where(kat[r - 1] != k)[0]
    return tr, te


def tani_sutunlari():
    """Yalnizca Faz 8 gosterimi: sizinti sutunlari (tani testleri), temizlenmis hastalarla ayni sirada."""
    raw = ham_oku()
    raw = raw[~(raw['First sexual intercourse'] > raw['Age'])]
    return raw[A.SIZINTI].astype(float).reset_index(drop=True)
