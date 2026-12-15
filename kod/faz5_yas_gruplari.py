"""TRIPOD+AI alt grup performansi: Faz 5 nihai modelinin CV test tahminleri yas gruplarina gore.
Yas sinirlari (21 ve 30) USPSTF 2018 tarama onerisinden alinmistir (sonuclara bakilmadan secildi).
Model yeniden egitilmez; Faz 5 kayitlarindaki birlesik test tahminleri ve her hastanin kendi katinin esigi kullanilir."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import ayarlar as A, degerlendirme as D
from veri import hazirla

def main():
    S = D.ayar_seti(False)
    X, y, _, _, _ = hazirla(); yas = X['Age'].values
    c = dict(vary=A.NIHAI_VARYASYON, model=A.NIHAI_MODEL, denge=A.NIHAI_DENGELEME)
    K = D.calistir([c], S, 1, print); bir = D.birlesik(K, D.anahtar(c), S, y)
    assert len(bir) == S['N_TEKRAR']
    gruplar = [('21 yaş altı', yas < 21), ('21–29 yaş', (yas >= 21) & (yas < 30)), ('30 yaş ve üstü', yas >= 30), ('Tümü', np.ones(len(y), bool))]
    satir = []
    for ad, i in gruplar:
        auc, duy, ozg = [], [], []
        for r, (s, e8, eY, ks) in bir.items():
            t = s >= e8
            auc.append(roc_auc_score(y[i], s[i]))
            duy.append(((t & (y == 1))[i]).sum() / (y[i] == 1).sum()); ozg.append(((~t & (y == 0))[i]).sum() / (y[i] == 0).sum())
        satir.append(dict(Grup=ad, Kadin=int(i.sum()), Biyopsi_pozitif=int(y[i].sum()), AUC=np.mean(auc), AUC_SS=np.std(auc, ddof=1),
                          Duyarlilik=np.mean(duy), Ozgulluk=np.mean(ozg)))
    T = pd.DataFrame(satir); cikis = os.path.join(S['KOK'], 'faz5'); T.to_excel(os.path.join(cikis, 'Faz5_Yas_Gruplari.xlsx'), index=False)
    pd.set_option('display.width', 200); print(T.to_string(index=False))

if __name__ == '__main__':
    main()
