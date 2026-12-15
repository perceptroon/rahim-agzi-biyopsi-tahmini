"""Eksik veri doldurma (Kitap 6.2 ve 6.6), fit/transform yapisinda.
Degerler YALNIZCA fit'e verilen hastalardan (bir dis turun egitim kismi) ogrenilir; test hastalari
bu degerlerle doldurulur ama degerlerin hesabina hic katilmaz."""
import pandas as pd
import ayarlar as A


class Doldurucu:
    def fit(self, X):
        self.mod = {c: X[c].mode(dropna=True).iloc[0] for c in A.MOD}
        self.medyan = {c: X[c].median(skipna=True) for c in A.MEDYAN}
        self.kosullu = {s: X.loc[X[b] == 1, s].median(skipna=True) for s, b in A.ZINCIR.items()}
        return self

    def transform(self, X):
        X = X.copy()
        for c, v in self.mod.items():
            X[c] = X[c].fillna(v)
        for c, v in self.medyan.items():
            X[c] = X[c].fillna(v)
        for s, b in A.ZINCIR.items():                                   # once bayrak dolduruldu, sonra sure
            bos = X[s].isna()
            X.loc[bos & (X[b] == 0), s] = 0.0                            # kullanmiyorsa sure 0
            X.loc[bos & (X[b] == 1), s] = self.kosullu[s]                # kullaniyorsa kullananlarin medyani
        assert not X.isna().any().any(), 'doldurulmamis hucre kaldi'
        return X

    def degerler(self):
        return {**{f'mod: {k}': v for k, v in self.mod.items()}, **{f'medyan: {k}': v for k, v in self.medyan.items()},
                **{f'kosullu medyan: {k}': v for k, v in self.kosullu.items()}}


ALT_TUR = [c for c in A.STD if c.startswith('STDs:')]
KURALLAR = {
    '1 Ilk iliski yasi <= yas': (['First sexual intercourse', 'Age'], lambda d: d['First sexual intercourse'] <= d['Age']),
    '2 Spiral yok -> spiral yili 0': (['IUD', 'IUD (years)'], lambda d: ~((d['IUD'] == 0) & (d['IUD (years)'] > 0))),
    '3 Hap yok -> hap yili 0': (['Hormonal Contraceptives', 'Hormonal Contraceptives (years)'],
                                lambda d: ~((d['Hormonal Contraceptives'] == 0) & (d['Hormonal Contraceptives (years)'] > 0))),
    '4 Sigara yok -> sigara yili 0': (['Smokes', 'Smokes (years)'], lambda d: ~((d['Smokes'] == 0) & (d['Smokes (years)'] > 0))),
    '5 Sigara yok -> paket/yil 0': (['Smokes', 'Smokes (packs/year)'], lambda d: ~((d['Smokes'] == 0) & (d['Smokes (packs/year)'] > 0))),
    '6 Enfeksiyon yok -> enfeksiyon sayisi 0': (['STDs', 'STDs (number)'], lambda d: ~((d['STDs'] == 0) & (d['STDs (number)'] > 0))),
    '7 Enfeksiyon yok -> hicbir alt tur yok': (['STDs'] + ALT_TUR, lambda d: ~((d['STDs'] == 0) & (d[ALT_TUR].sum(axis=1) > 0))),
    '8 Hap yili <= yas': (['Hormonal Contraceptives (years)', 'Age'], lambda d: d['Hormonal Contraceptives (years)'] <= d['Age']),
    '9 Spiral yili <= yas': (['IUD (years)', 'Age'], lambda d: d['IUD (years)'] <= d['Age']),
    '10 Sigara yili <= yas': (['Smokes (years)', 'Age'], lambda d: d['Smokes (years)'] <= d['Age']),
}


def mantik_kontrolu(X):
    """Her kural icin: iki degerin de dolu oldugu hastalarda ihlal sayisi."""
    out = {}
    for ad, (sut, f) in KURALLAR.items():
        gozlenen = X[sut].notna().all(axis=1)
        out[ad] = int((gozlenen & ~f(X).fillna(True).astype(bool)).sum())
    return out
