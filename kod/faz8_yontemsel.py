"""FAZ 8: YONTEMSEL GOSTERIMLER (ayni sistemde dort hata)

Danisman: "Her hatanin AUC'yi ne kadar degistirdigi; AUC'nin 0,66'dan 0,61'e dusus aciklamasi.
Sutun secimini tum veriyle yapinca AUC'nin ne kadar sistigini goster."

  Hata 1: bolmeden once dengeleme (SMOTE butun veriye, sonra CV)       -> dogrusu Faz 4 (dengeleme turun icinde)
  Hata 2: ayarlari hata oraniyla secmek (dort model)                  -> dogrusu Faz 3 (AUC amacli)
  Hata 3: sutun secimini tum veriyle yapmak (doldurmayla ve doldurmasiz) -> dogrusu Faz 2-5 (ic ice)
  Hata 4: tani testlerini girdi yapmak (hepsi / yalnizca kolposkopi / yalnizca Dx) -> dogrusu Faz 5
  Kopru: 0,66 -> 0,61

  python faz8_yontemsel.py --deneme
  python faz8_yontemsel.py --is 12
"""
import argparse, json, os, time
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from skopt import gp_minimize
import ayarlar as A
import degerlendirme as D
from veri import hazirla
from doldurma import Doldurucu
from secim import sec, BAYRAK
from modeller import ALAN, egit, skor, _kesikli_yuvarla

virgul = lambda v, n=3: f'{v:.{n}f}'.replace('.', ',')


# ----------------------------------------------------------------------------- Hata 1: bolmeden once dengeleme
def artirilmis_veri():
    """Yanlis uygulama: doldurma, V4 secimi, olcekleme ve SMOTE 856 hastanin HEPSINE, bolmeden ONCE."""
    X, y, _, _, _ = hazirla()
    Xd = Doldurucu().fit(X).transform(X)
    sut = sec(Xd, y)[A.NIHAI_VARYASYON] + BAYRAK
    Z = StandardScaler().fit_transform(Xd[sut].values.astype(float))
    Zs, ys = SMOTE(k_neighbors=A.KOMSU, random_state=A.TOHUM).fit_resample(Z, y)
    assert np.allclose(Zs[:len(y)], Z), 'SMOTE gercek hastalari basa koymadi'
    Zs = _kesikli_yuvarla(np.asarray(Zs, float), Z)
    gercek = np.zeros(len(ys), bool); gercek[:len(y)] = True
    return Zs, np.asarray(ys), gercek


def gorev_bolme_oncesi(g):
    r, k, S = g['r'], g['k'], g['S']
    t0 = time.time()
    Z, y, gercek = artirilmis_veri()
    tr, te = list(StratifiedKFold(S['K_DIS'], shuffle=True, random_state=S['TOHUM'] + r).split(Z, y))[k - 1]
    ts = S['TOHUM'] + 1000 * r + k
    ic = list(StratifiedKFold(S['K_IC'], shuffle=True, random_state=ts).split(Z[tr], y[tr]))
    def amac(p):
        oof = np.full(len(tr), np.nan)
        for j, (a, b) in enumerate(ic):
            sc, m = egit('GAM', p, Z[tr][a], y[tr][a], 'Dengelemesiz', ts + j); oof[b] = skor(sc, m, Z[tr][b])
        return 1 - roc_auc_score(y[tr], oof)
    res = gp_minimize(amac, ALAN['GAM'], n_calls=S['N_DENEME'], n_initial_points=S['N_BASLANGIC'], acq_func='EI', random_state=ts)
    sc, m = egit('GAM', res.x, Z[tr], y[tr], 'Dengelemesiz', ts)
    return dict(r=r, k=k, te=te.tolist(), skor=[float(v) for v in skor(sc, m, Z[te])], sure_dk=(time.time() - t0) / 60)


def hata1(S, isler, log):
    kd = os.path.join(S['KOK'], 'faz8_bolme_oncesi.jsonl')
    K = [json.loads(l) for l in open(kd, encoding='utf-8')] if os.path.exists(kd) else []
    var = {(x['r'], x['k']) for x in K}
    bek = [dict(r=r, k=k, S=S) for r in range(1, S['N_TEKRAR'] + 1) for k in range(1, S['K_DIS'] + 1) if (r, k) not in var]
    log(f'Hata 1 (bolmeden once dengeleme): bekleyen tur {len(bek)}')
    if isler > 1 and bek:
        from joblib import Parallel, delayed
        yeni = Parallel(n_jobs=isler)(delayed(gorev_bolme_oncesi)(g) for g in bek)
    else:
        yeni = [gorev_bolme_oncesi(g) for g in bek]
    with open(kd, 'a', encoding='utf-8') as f:
        for x in yeni:
            f.write(json.dumps(x) + '\n')
    K += yeni
    Z, y, gercek = artirilmis_veri()
    sat = []
    for r in range(1, S['N_TEKRAR'] + 1):
        ks = [x for x in K if x['r'] == r]
        if len(ks) < S['K_DIS']:
            continue
        s = np.full(len(y), np.nan)
        for x in ks:
            s[x['te']] = x['skor']
        sat.append(dict(Tekrar=r, AUC_sentetik_dahil=roc_auc_score(y, s), AUC_yalnizca_gercek=roc_auc_score(y[gercek], s[gercek])))
    return pd.DataFrame(sat), int((~gercek).sum())


# ----------------------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz8'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz8_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, _, _, _ = hazirla()
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y))
    log('==== FAZ 8 basladi')

    dogru = {m: dict(vary=A.NIHAI_VARYASYON, model=m, denge='Dengelemesiz') for m in A.MODELLER}
    hata_amac = {m: dict(vary=A.NIHAI_VARYASYON, model=m, denge='Dengelemesiz', amac='Hata') for m in A.MODELLER}
    gam_smote = dict(vary=A.NIHAI_VARYASYON, model='GAM', denge='SMOTE')
    tum = dict(vary=A.NIHAI_VARYASYON, model='GAM', denge='Dengelemesiz', secim='tum')
    tum_secim = dict(vary=A.NIHAI_VARYASYON, model='GAM', denge='Dengelemesiz', secim='tum_secim')
    tani = {g: dict(vary=A.NIHAI_VARYASYON, model='GAM', denge='Dengelemesiz', tani=g) for g in A.TANI_GRUPLARI}
    hepsi = list(dogru.values()) + list(hata_amac.values()) + [gam_smote, tum, tum_secim] + list(tani.values())
    K = D.calistir(hepsi, S, a.isler, log)
    T = {D.anahtar(c): D.tekrar_tablosu(K, D.anahtar(c), S, y) for c in hepsi}
    eksik = [k for k, t in T.items() if len(t) < S['N_TEKRAR']]
    kontrol('Butun yapilandirmalarda butun tekrarlar tamam', not eksik, ', '.join(eksik) if eksik else f'{len(hepsi)} yapilandirma')
    if eksik:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return
    H1, n_sentetik = hata1(S, a.isler, log)
    kontrol('Hata 1 butun tekrarlar tamam', len(H1) == S['N_TEKRAR'], f'{len(H1)} tekrar; {n_sentetik} sentetik hasta')
    ank = D.anahtar
    def ozt(c):
        t = T[ank(c)]; return t.AUC.mean(), t.AUC.std(ddof=1) if len(t) > 1 else 0.0, t.AUC_KatOrtalamasi.mean()
    def test(cf, cd):
        f_, p, iyi, n_ = D.eslestirilmis(T[ank(cf)], T[ank(cd)], 'AUC'); _, nbt, nbp, _ = D.nadeau_bengio(K, ank(cf), ank(cd), S)
        return f_, p, nbp

    # ---- Ozet: uc hata
    gd, gd_ss, gd_kat = ozt(dogru['GAM'])
    oz = []
    h1 = H1.AUC_sentetik_dahil.mean(); h1g = H1.AUC_yalnizca_gercek.mean(); sm = ozt(gam_smote)[0]
    oz.append(dict(Hata='1. Bolmeden once dengeleme (SMOTE)', Model='GAM', Dogru_AUC=sm, Dogru_aciklama='SMOTE her turun icinde (Faz 4)',
                   Hatali_AUC=h1, Fark=h1 - sm, Yon='SISIRIR' if h1 > sm else 'DUSURUR', Wilcoxon_p=np.nan, NB_p=np.nan,
                   Not=f'Yalnizca gercek test hastalarinda {h1g:.3f}; dengelemesiz GAM {gd:.3f}. Bolmeler farkli oldugu icin eslestirilmis test yok.'))
    for m in A.MODELLER:
        f_, p, nbp = test(hata_amac[m], dogru[m])
        kh = [x for x in K if x['anahtar'] == ank(hata_amac[m])]; sab = sum(1 for x in kh if len(set(x['skor'])) == 1)
        oz.append(dict(Hata='2. Ayarlari hata oraniyla secmek', Model=m, Dogru_AUC=ozt(dogru[m])[0], Dogru_aciklama='AUC amacli (Faz 3)',
                       Hatali_AUC=ozt(hata_amac[m])[0], Fark=f_, Yon='SISIRIR' if f_ > 0 else 'DUSURUR', Wilcoxon_p=p, NB_p=nbp,
                       Not=f'Butun hastalara ayni skoru veren tur: {sab}/{len(kh)} (dogru duzende 0)'))
    for c, ad in [(tum, '3a. Doldurma ve secim tum veriyle'), (tum_secim, '3b. Yalnizca secim tum veriyle')]:
        f_, p, nbp = test(c, dogru['GAM'])
        oz.append(dict(Hata=ad, Model='GAM', Dogru_AUC=gd, Dogru_aciklama='Her sey ic ice (Faz 2-5)', Hatali_AUC=ozt(c)[0],
                       Fark=f_, Yon='SISIRIR' if f_ > 0 else 'DUSURUR', Wilcoxon_p=p, NB_p=nbp, Not=''))
    tani_ad = {'tum': '4a. Tani testleri girdi (hepsi)', 'kolposkopi': '4b. Yalnizca kolposkopi bulgulari girdi',
               'dx': '4c. Yalnizca Dx sutunlari girdi'}
    for g, c in tani.items():
        f_, p, nbp = test(c, dogru['GAM'])
        oz.append(dict(Hata=tani_ad[g], Model='GAM', Dogru_AUC=gd, Dogru_aciklama='Yalnizca risk faktorleri (Faz 5)',
                       Hatali_AUC=ozt(c)[0], Fark=f_, Yon='SISIRIR' if f_ > 0 else 'DUSURUR', Wilcoxon_p=p, NB_p=nbp,
                       Not='Eklenen sutunlar: ' + ', '.join(A.TANI_GRUPLARI[g])))
    oz = pd.DataFrame(oz)
    i4 = oz.Hata.str.startswith('4'); oz.loc[i4, 'Wilcoxon_p_Holm'] = D.holm(oz.loc[i4, 'Wilcoxon_p'].values); oz.loc[i4, 'NB_p_Holm'] = D.holm(oz.loc[i4, 'NB_p'].values)
    i2 = oz.Hata.str.startswith('2.'); oz.loc[i2, 'Wilcoxon_p_Holm'] = D.holm(oz.loc[i2, 'Wilcoxon_p'].values); oz.loc[i2, 'NB_p_Holm'] = D.holm(oz.loc[i2, 'NB_p'].values)

    # ---- Kopru: 0,66 -> 0,61
    tA = T[ank(tum)].AUC_KatOrtalamasi.mean(); tB = T[ank(tum)].AUC.mean(); tC = gd
    kop = pd.DataFrame([
        dict(Adim='A. Tum veriyle secim + katlarin ortalamasi AUC (eski uygulamaya en yakin)', AUC=tA, Degisim=np.nan),
        dict(Adim='B. Tum veriyle secim + birlesik AUC (AUC hesaplanis bicimi)', AUC=tB, Degisim=tB - tA),
        dict(Adim='C. Ic ice secim + birlesik AUC (NIHAI; secim sizintisi kaldirildi)', AUC=tC, Degisim=tC - tB),
        dict(Adim='Toplam degisim A -> C', AUC=np.nan, Degisim=tC - tA)])
    kat = np.array([x['testAUC'] for x in K if x['anahtar'] == ank(dogru['GAM'])])
    oyn = pd.DataFrame([dict(Bilgi='Tek bir %20 lik test setinin AUC si (nihai tarif, 50 kat)', Ortalama=kat.mean(), Standart_sapma=kat.std(ddof=1),
                             En_kucuk=kat.min(), En_buyuk=kat.max(), Yuzde_5=np.percentile(kat, 5), Yuzde_95=np.percentile(kat, 95),
                             Not='Eski duzende sonuc tek ya da birkac %20 lik test setinden geliyordu')])

    sekil(oz, kop, os.path.join(cikis, 'Yontemsel_Gosterimler.png'))
    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz8_Yontemsel.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        oz.to_excel(w, sheet_name='Dort_Hata', index=False)
        kop.to_excel(w, sheet_name='Kopru_066_061', index=False)
        oyn.to_excel(w, sheet_name='Tek_Test_Oynakligi', index=False)
        H1.to_excel(w, sheet_name='Hata1_Tekrarlar', index=False)
        pd.concat([T[ank(c)].assign(Yapilandirma=ank(c)) for c in hepsi]).to_excel(w, sheet_name='Tekrarlar', index=False)
    print(Kt.to_string(index=False)); print(oz[['Hata', 'Model', 'Dogru_AUC', 'Hatali_AUC', 'Fark', 'Yon', 'Wilcoxon_p', 'NB_p']].round(4).to_string(index=False))
    print(kop.round(4).to_string(index=False)); print(oyn.round(3).to_string(index=False))
    log('==== FAZ 8 ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU'))


def sekil(oz, kop, dosya):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 6.4), dpi=300, gridspec_kw=dict(width_ratios=[1.35, 1]))
    sat = oz.reset_index(drop=True); yy = np.arange(len(sat))[::-1]
    for yi, r in zip(yy, sat.itertuples()):
        renk = '#d0453a' if r.Yon == 'SISIRIR' else '#7a3fb0'
        ax.annotate('', xy=(r.Hatali_AUC, yi), xytext=(r.Dogru_AUC, yi), arrowprops=dict(arrowstyle='->', color=renk, lw=1.8))
        ax.plot(r.Dogru_AUC, yi, 'o', color='#2a6fdb', ms=7, zorder=3); ax.plot(r.Hatali_AUC, yi, 'o', color=renk, ms=7, zorder=3)
        ax.text(1.005, yi, f'{virgul(r.Dogru_AUC)} → {virgul(r.Hatali_AUC)}', va='center', fontsize=8, transform=ax.get_yaxis_transform())
    tr_ad = {'4a.': 'Tanı testleri girdi (hepsi)', '4b.': 'Yalnızca kolposkopi bulguları girdi', '4c.': 'Yalnızca Dx sütunları girdi',
             '1.': 'Bölmeden önce dengeleme (SMOTE)', '2.': 'Ayarları hata oranıyla seçmek', '3a.': 'Doldurma ve seçim tüm veriyle',
             '3b.': 'Yalnızca seçim tüm veriyle'}
    ax.set_yticks(yy); ax.set_yticklabels([tr_ad[r.Hata.split(' ', 1)[0]] + (f' ({r.Model})' if r.Hata.startswith('2.') else '') for r in sat.itertuples()], fontsize=8.5)
    ax.axvline(0.5, color='#999999', lw=1, ls=':'); ax.set_xlim(0.45, 1.0); ax.set_xlabel('AUC')
    ax.set_title('Dört hatanın etkisi (mavi: doğru düzen; kırmızı: şişirir, mor: düşürür)', loc='left', fontsize=10)
    for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
    v = kop.AUC.values[:3]; et = ['A. tüm veriyle seçim\n+ kat ortalaması', 'B. tüm veriyle seçim\n+ birleşik AUC', 'C. iç içe seçim\n+ birleşik AUC (nihai)']
    xs = np.arange(3)
    for i in range(2):
        bx.annotate('', xy=(xs[i + 1], v[i + 1]), xytext=(xs[i], v[i]), arrowprops=dict(arrowstyle='->', color='#d0453a', lw=1.8))
        bx.text((xs[i] + xs[i + 1]) / 2 + 0.05, (v[i] + v[i + 1]) / 2, f'{(v[i + 1] - v[i]):+.3f}'.replace('.', ','), fontsize=9, color='#d0453a')
    bx.plot(xs[:2], v[:2], 'o', color='#9a9a9a', ms=9, zorder=3); bx.plot(xs[2], v[2], 'o', color='#2a6fdb', ms=10, zorder=3)
    for i, val in enumerate(v):
        bx.text(xs[i], val + 0.004, virgul(val), ha='center', fontsize=9)
    bx.set_xticks(xs); bx.set_xticklabels(et, fontsize=8); bx.set_xlim(-0.5, 2.5)
    bx.set_ylim(min(v) - 0.02, max(v) + 0.02); bx.set_ylabel('AUC')
    bx.set_title('Eski sonuçtan nihai sonuca köprü', loc='left', fontsize=10)
    for s_ in ['top', 'right']: bx.spines[s_].set_visible(False)
    for a_ in (ax, bx):
        a_.xaxis.set_major_formatter(plt.FuncFormatter(lambda x_, _: f'{x_:.2f}'.replace('.', ','))) if a_ is ax else None
        a_.yaxis.set_major_formatter(plt.FuncFormatter(lambda x_, _: f'{x_:.2f}'.replace('.', ','))) if a_ is bx else None
    fig.tight_layout(); fig.savefig(dosya); plt.close(fig)


if __name__ == '__main__':
    main()
