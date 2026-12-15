"""FAZ 5: NIHAI MODEL (dengelemesiz GAM, V4)

Danismanin talimatlari:
  * Basari = degerlendirme turlarindan (5 katli CV x 10): birlesik AUC (birincil) ve 5 katin AUC ortalamasi (ikincil).
    Butun veriyle kurulan modelin KENDI VERISINDEKI basarisi hesaplanmaz ve yazilmaz.
  * Kalibrasyon ozellikle incelenir: CV test tahminlerinden kalibrasyon grafigi, egimi, kesisimi; Brier, "herkese
    egitim kumesindeki oran" tahmininin Brier'iyle karsilastirilir.
  * Esigin klinik karsiligi 1000 kadin uzerinden (bu verideki %6,4 oranla).
  * Tarif 856 hastanin hepsine bir kez uygulanir (nihai model); risk faktoru egrileri bootstrap guven bandiyla cizilir.

  python faz5_nihai_model.py --deneme
  python faz5_nihai_model.py --is 12
"""
import argparse, os, pickle
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, MaxNLocator
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from skopt import gp_minimize
import ayarlar as A
import degerlendirme as D
from veri import hazirla
from doldurma import Doldurucu
from secim import sec, BAYRAK
from modeller import ALAN, egit, skor

AD = {'Age': 'Yaş', 'First sexual intercourse': 'İlk ilişki yaşı', 'Num of pregnancies': 'Gebelik sayısı',
      'Hormonal Contraceptives (years)': 'Hap kullanım süresi (yıl)', 'STDs:vulvo-perineal condylomatosis': 'Dış bölge siğili',
      'STDs:HIV': 'HIV', 'STDs: Number of diagnosis': 'Enfeksiyon tanısı sayısı',
      'MNAR_STD_FLAG': 'Enfeksiyon sorularını cevaplamadı', 'MNAR_MEDICAL_FLAG': 'Spiral/hap sorusunu cevaplamadı'}
OLC = ['AUC', 'AUC_KatOrtalamasi', 'PRAUC', 'Duyarlilik', 'Ozgulluk', 'PPV', 'NPV', 'MCC', 'Brier']
virgul = lambda v, n=3: f'{v:.{n}f}'.replace('.', ',')


# ----------------------------------------------------------------------------- kalibrasyon
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def kalibrasyon_olc(y, p):
    """Kesisim (egim 1'e sabit; buyuk resimde kalibrasyon) ve egim (lojistik yeniden kalibrasyon)."""
    z = _logit(p)
    def nll(par, sabit_egim):
        a, b = (par[0], 1.0) if sabit_egim else (par[0], par[1])
        eta = a + b * z
        return np.sum(np.logaddexp(0, eta) - y * eta)
    a1 = minimize(nll, [0.0], args=(True,), method='BFGS').x[0]
    ab = minimize(nll, [0.0, 1.0], args=(False,), method='BFGS').x
    return float(a1), float(ab[1])


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; m = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return m - h, m + h


# ----------------------------------------------------------------------------- nihai model ve egriler
def nihai_kur(X, y, S):
    """Tarifi 856 hastanin hepsine bir kez uygular: doldurma, V4 secimi, ayar secimi (ic CV, AUC), esik."""
    dol = Doldurucu().fit(X); Xd = dol.transform(X)
    sutun = sec(Xd, y)[A.NIHAI_VARYASYON] + BAYRAK
    Xm = Xd[sutun].values.astype(float)
    ts = S['TOHUM'] + 999
    ic = list(StratifiedKFold(S['K_IC'], shuffle=True, random_state=ts).split(Xm, y))
    def amac(p):
        oof = np.full(len(y), np.nan)
        for j, (a, b) in enumerate(ic):
            sc, m = egit('GAM', p, Xm[a], y[a], 'Dengelemesiz', ts + j); oof[b] = skor(sc, m, Xm[b])
        return 1 - roc_auc_score(y, oof)
    r = gp_minimize(amac, ALAN['GAM'], n_calls=S['N_DENEME'], n_initial_points=S['N_BASLANGIC'], acq_func='EI', random_state=ts)
    oof = np.full(len(y), np.nan)
    for j, (a, b) in enumerate(ic):
        sc, m = egit('GAM', r.x, Xm[a], y[a], 'Dengelemesiz', ts + j); oof[b] = skor(sc, m, Xm[b])
    esik = D.duyarlilik_esigi(oof, y, S['HEDEF_DUYARLILIK'])
    sc, m = egit('GAM', r.x, Xm, y, 'Dengelemesiz', ts)
    return dict(doldurucu=dol, sutunlar=sutun, olcekleyici=sc, model=m, esik=esik,
                ayar={d.name: float(v) for d, v in zip(ALAN['GAM'], r.x)}), Xm


def izgara(Xm, sutun):
    out = {}
    for j, c in enumerate(sutun):
        v = np.unique(Xm[:, j])
        if len(v) <= 2:
            out[c] = v
        else:
            lo, hi = np.percentile(Xm[:, j], [1, 99]); v = v[(v >= lo) & (v <= hi)]
            out[c] = v if len(v) <= 60 else np.linspace(lo, hi, 60)
    return out


def egriler(sc, m, Xm, sutun, grid):
    """Her degiskenin katkisi (log-olasilik), digerleri medyanda; 856 hastadaki ortalama katkiya gore merkezlenir."""
    med = np.median(Xm, axis=0); tum = m.eval_terms(sc.transform(Xm)).mean(axis=0)
    out = {}
    for j, c in enumerate(sutun):
        G = np.tile(med, (len(grid[c]), 1)); G[:, j] = grid[c]
        out[c] = m.eval_terms(sc.transform(G))[:, j] - tum[j]
    return out


def _bootstrap_bir(b, Xm, y, ayar, sutun, grid, tohum):
    rng = np.random.default_rng(tohum + b)
    i = rng.integers(0, len(y), len(y))
    p = [ayar[d.name] for d in ALAN['GAM']]
    sc, m = egit('GAM', p, Xm[i], y[i], 'Dengelemesiz', tohum + b)
    return egriler(sc, m, Xm, sutun, grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme); B = 20 if a.deneme else A.BOOTSTRAP
    cikis = os.path.join(S['KOK'], 'faz5'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz5_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, _, _, _ = hazirla()
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y))

    log('==== FAZ 5 basladi')
    c = dict(vary=A.NIHAI_VARYASYON, model=A.NIHAI_MODEL, denge=A.NIHAI_DENGELEME)
    K = D.calistir([c], S, a.isler, log)
    ank = D.anahtar(c); T = D.tekrar_tablosu(K, ank, S, y); bir = D.birlesik(K, ank, S, y)
    kontrol('Butun tekrarlar tamam (onceki fazlardan okundu)', len(T) == S['N_TEKRAR'], f'{len(T)}/{S["N_TEKRAR"]}')
    if len(T) < S['N_TEKRAR']:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return

    # ---- 1) Basari (yalnizca degerlendirme turlarindan)
    bas = pd.DataFrame([dict(Olcut=o, Ortalama=T[o].mean(), Standart_sapma=T[o].std(ddof=1) if len(T) > 1 else 0.0,
                             Not={'AUC': 'BIRINCIL: 5 katin birlesik test tahminlerinden (55 kanserli)',
                                  'AUC_KatOrtalamasi': 'IKINCIL: 5 katin ayri AUC lerinin ortalamasi',
                                  'Duyarlilik': 'Esik ic dogrulamada %80 hedeflenerek secildi; yeni hastalarda gerceklesen deger'}.get(o, ''))
                        for o in OLC])

    # ---- 2) Kalibrasyon
    kal, ort_tahmin = [], np.zeros(len(y))
    for r, (s, e8, eY, ks) in bir.items():
        p0 = np.full(len(y), np.nan)
        for x in ks:
            p0[x['te']] = x['egitimPoz'] / x['egitimN']                  # "herkese egitim kumesindeki oran"
        kes, eg = kalibrasyon_olc(y, s)
        B1, B0 = float(np.mean((s - y) ** 2)), float(np.mean((p0 - y) ** 2))
        kal.append(dict(Tekrar=r, Brier=B1, Brier_herkese_ortalama=B0, Brier_beceri=1 - B1 / B0, Kalibrasyon_kesisimi=kes,
                        Kalibrasyon_egimi=eg, Gozlenen_bolu_beklenen=y.sum() / s.sum()))
        ort_tahmin += s / len(bir)
    kal = pd.DataFrame(kal)
    kal_oz = pd.DataFrame([dict(Olcut=k, Ortalama=kal[k].mean(), Standart_sapma=kal[k].std(ddof=1) if len(kal) > 1 else 0.0)
                           for k in kal.columns[1:]])
    B1, B0 = kal.Brier.mean(), kal.Brier_herkese_ortalama.mean()
    bss, egim = kal.Brier_beceri.mean(), kal.Kalibrasyon_egimi.mean()
    if bss < 0.05:     # beceri %5'in altinda: herkese ortalama riski soylemekten pratikte farksiz
        karar = (f'Brier {B1:.4f}, herkese egitimdeki ortalama riski soylemenin Brier i {B0:.4f}; beceri %{100 * bss:.1f}. '
                 'Modelin olasiliklari herkese ayni ortalama riski soylemekten anlamli olcude iyi degil; su haliyle risk yuzdesi '
                 'olarak verilemez. Model yalnizca hastalari siralamak ve esikle siniflamak icin kullanilmalidir.')
    else:
        karar = (f'Brier {B1:.4f}, herkese ortalama riskin Brier i {B0:.4f}; beceri %{100 * bss:.1f}. Olasiliklar kalibrasyon '
                 'grafigiyle birlikte yorumlanabilir.')
    karar += (f' Kalibrasyon egimi {egim:.2f}: ' + ('1 in altinda, tahminler fazla uc (asiri ogrenme isareti).' if egim < 0.9 else
              '1 in ustunde, tahminler fazla ortaya yigilmis.' if egim > 1.1 else 'yaklasik 1, tahminlerin yayilimi uygun.'))
    q = pd.qcut(ort_tahmin, 10, labels=False, duplicates='drop')
    grp = []
    for g in sorted(set(q)):
        i = q == g; lo, hi = wilson(y[i].sum(), i.sum())
        grp.append(dict(Grup=int(g) + 1, Hasta=int(i.sum()), Ortalama_tahmin=ort_tahmin[i].mean(), Gozlenen_oran=y[i].mean(),
                        Gozlenen_alt_95=lo, Gozlenen_ust_95=hi, Kanserli=int(y[i].sum())))
    grp = pd.DataFrame(grp)
    dag = pd.DataFrame([dict(Yuzdelik=k, Tahmin=v) for k, v in zip(['en kucuk', '%5', '%25', 'medyan', '%75', '%95', 'en buyuk'],
                                                                     np.percentile(ort_tahmin, [0, 5, 25, 50, 75, 95, 100]))])

    # ---- 3) 1000 kadinda esigin karsiligi (CV test tahminleri, her hasta kendi katinin esigiyle)
    cm = []
    for r, (s, e8, eY, ks) in bir.items():
        t = s >= e8
        cm.append([((t) & (y == 1)).sum(), ((~t) & (y == 1)).sum(), ((t) & (y == 0)).sum(), ((~t) & (y == 0)).sum()])
    TP, FN, FP, TN = np.mean(cm, axis=0); n = len(y); f = 1000 / n
    bin_k = pd.DataFrame([
        dict(Grup='Kanserli kadin', Bu_veride_856=TP + FN, Bin_kadinda=(TP + FN) * f),
        dict(Grup='  model yakaladi (dogru pozitif)', Bu_veride_856=TP, Bin_kadinda=TP * f),
        dict(Grup='  model kacirdi (yanlis negatif)', Bu_veride_856=FN, Bin_kadinda=FN * f),
        dict(Grup='Saglam kadin', Bu_veride_856=FP + TN, Bin_kadinda=(FP + TN) * f),
        dict(Grup='  yanlis alarm (yanlis pozitif)', Bu_veride_856=FP, Bin_kadinda=FP * f),
        dict(Grup='  dogru biçimde dusuk risk (dogru negatif)', Bu_veride_856=TN, Bin_kadinda=TN * f),
        dict(Grup='Model "yuksek risk" dediklerinde kanser orani', Bu_veride_856=TP / (TP + FP), Bin_kadinda=TP / (TP + FP)),
        dict(Grup='Model "dusuk risk" dediklerinde kanser orani', Bu_veride_856=FN / (FN + TN), Bin_kadinda=FN / (FN + TN))])

    # ---- 4) Nihai model (856 hastanin hepsiyle); kendi verisindeki basarisi HESAPLANMAZ
    log('Nihai model kuruluyor (856 hasta)...')
    N, Xm = nihai_kur(X, y, S)
    with open(os.path.join(cikis, 'Nihai_GAM_V4.pkl'), 'wb') as fh:
        pickle.dump(N, fh)
    nm = pd.DataFrame([dict(Bilgi='Sutunlar', Deger=', '.join(N['sutunlar'])), dict(Bilgi='Ayarlar', Deger=str(N['ayar'])),
                       dict(Bilgi='Esik (ic dogrulamada duyarlilik >= %80)', Deger=virgul(N['esik'], 4)),
                       dict(Bilgi='Model', Deger='InterpretML ExplainableBoostingClassifier: etkilesimsiz saf GAM (interactions=0), tek torba, erken durdurma kapali, 2 yaprakli agaclar'),
                       dict(Bilgi='Basari', Deger='Bu modelin kendi verisindeki basarisi raporlanmaz; tarifin basarisi degerlendirme turlarindan: Basari sayfasi')])

    # ---- 5) Risk faktoru egrileri + bootstrap guven bandi (ayarlar ve sutunlar sabit; yalnizca modelin oynakligi)
    grid = izgara(Xm, N['sutunlar'])
    ana = egriler(N['olcekleyici'], N['model'], Xm, N['sutunlar'], grid)
    log(f'Guven bandi icin {B} bootstrap egitimi...')
    if a.isler > 1:
        from joblib import Parallel, delayed
        bs = Parallel(n_jobs=a.isler)(delayed(_bootstrap_bir)(b, Xm, y, N['ayar'], N['sutunlar'], grid, S['TOHUM'] + 5000) for b in range(B))
    else:
        bs = [_bootstrap_bir(b, Xm, y, N['ayar'], N['sutunlar'], grid, S['TOHUM'] + 5000) for b in range(B)]
    eg = []
    for c_ in N['sutunlar']:
        M = np.array([b_[c_] for b_ in bs]); lo, hi = np.percentile(M, [2.5, 97.5], axis=0)
        for v, e, l, h in zip(grid[c_], ana[c_], lo, hi):
            eg.append(dict(Degisken=AD.get(c_, c_), Sutun=c_, Deger=v, LogOR=e, LogOR_alt=l, LogOR_ust=h,
                           Olasilik_orani=np.exp(e), OR_alt=np.exp(l), OR_ust=np.exp(h)))
    eg = pd.DataFrame(eg)

    # ---- sekiller
    sekil_kalibrasyon(grp, ort_tahmin, y, kal, os.path.join(cikis, 'Kalibrasyon.png'))
    sekil_egriler(eg, N['sutunlar'], Xm, os.path.join(cikis, 'Risk_Egrileri.png'))

    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz5_Nihai_Model.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        bas.to_excel(w, sheet_name='Basari', index=False)
        kal_oz.assign(Sonuc=karar).to_excel(w, sheet_name='Kalibrasyon', index=False)
        grp.to_excel(w, sheet_name='Kalibrasyon_Gruplari', index=False)
        dag.to_excel(w, sheet_name='Tahmin_Dagilimi', index=False)
        bin_k.to_excel(w, sheet_name='Bin_Kadinda', index=False)
        nm.to_excel(w, sheet_name='Nihai_Model', index=False)
        eg.to_excel(w, sheet_name='Risk_Egrileri', index=False)
        kal.to_excel(w, sheet_name='Kalibrasyon_Tekrarlar', index=False)
        T.to_excel(w, sheet_name='Tekrarlar', index=False)
    print(Kt.to_string(index=False)); print(bas.round(3).to_string(index=False)); print(kal_oz.round(4).to_string(index=False))
    print('KALIBRASYON:', karar); print(bin_k.round(1).to_string(index=False))
    log('==== FAZ 5 ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU'))


def sekil_kalibrasyon(grp, p, y, kal, dosya):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 7.6), dpi=300, gridspec_kw=dict(height_ratios=[3, 1]), sharex=True)
    ust = max(0.25, grp.Gozlenen_ust_95.max() * 1.05)
    ax.plot([0, ust], [0, ust], ls='--', color='#999999', lw=1, label='Mükemmel kalibrasyon')
    ax.axhline(y.mean(), color='#bbbbbb', lw=1, ls=':'); ax.text(ust * 0.99, y.mean() + 0.004, f'genel oran %{100 * y.mean():.1f}'.replace('.', ','), ha='right', fontsize=8, color='#777777')
    ax.errorbar(grp.Ortalama_tahmin, grp.Gozlenen_oran, yerr=[grp.Gozlenen_oran - grp.Gozlenen_alt_95, grp.Gozlenen_ust_95 - grp.Gozlenen_oran],
                fmt='o', color='#2a6fdb', ecolor='#9bbcf0', capsize=3, ms=6, label='Gözlenen oran (%95 GA), 10 eşit grup')
    ax.set_xlim(0, ust); ax.set_ylim(0, ust); ax.set_ylabel('Gözlenen biyopsi pozitif oranı')
    bss = kal.Brier_beceri.mean()
    fig.text(0.01, 0.985, ('Olasılıklar, herkese ortalama riski söylemekten iyi değil' if bss < 0.05 else 'Olasılıklar ortalama riskten daha bilgilendirici')
             + f' (Brier beceri %{100 * bss:.1f})'.replace('.', ','), fontsize=11, va='top')
    fig.text(0.01, 0.955, f"Brier {virgul(kal.Brier.mean(), 4)} · herkese ortalama risk {virgul(kal.Brier_herkese_ortalama.mean(), 4)} · "
             f"eğim {virgul(kal.Kalibrasyon_egimi.mean(), 2)} · kesişim {virgul(kal.Kalibrasyon_kesisimi.mean(), 2)} · 5 katlı CV test tahminleri",
             fontsize=8, color='#555555', va='top')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax2.hist(p, bins=40, range=(0, ust), color='#9a9a9a'); ax2.set_xlabel('Modelin tahmin ettiği biyopsi pozitif olasılığı (10 tekrarın ortalaması)'); ax2.set_ylabel('Hasta')
    for a_ in (ax, ax2):
        a_.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')))
        for s in ['top', 'right']: a_.spines[s].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(dosya); plt.close(fig)


def sekil_egriler(eg, sutun, Xm, dosya):
    n = len(sutun); sut = 3; sat = int(np.ceil(n / sut))
    fig, axs = plt.subplots(sat, sut, figsize=(10, 3.3 * sat), dpi=300)
    for i, c in enumerate(sutun):
        ax = axs.flat[i]; e = eg[eg.Sutun == c]
        if len(e) <= 2:
            x = np.arange(len(e))
            ax.errorbar(x, e.Olasilik_orani, yerr=[e.Olasilik_orani - e.OR_alt, e.OR_ust - e.Olasilik_orani], fmt='o', color='#2a6fdb', ecolor='#9bbcf0', capsize=4, ms=6)
            ikili = len(np.unique(Xm[:, i])) <= 2
            ax.set_xticks(x); ax.set_xticklabels(['Hayır', 'Evet'] if ikili else [f'{v:g}' for v in e.Deger]); ax.set_xlim(-0.6, len(e) - 0.4)
            if not ikili:
                ax.text(0.98, 0.03, 'uç değerler (%1) gösterilmedi', transform=ax.transAxes, ha='right', fontsize=7, color='#777777')
            for xi, (j, s) in enumerate(e.iterrows()):
                ax.text(xi + 0.12, s.Olasilik_orani, f'n={int((Xm[:, i] == s.Deger).sum())}', fontsize=7, color='#777777', va='center')
        else:
            ax.fill_between(e.Deger, e.OR_alt, e.OR_ust, color='#2a6fdb', alpha=0.15, lw=0)
            ax.plot(e.Deger, e.Olasilik_orani, color='#2a6fdb', lw=2)
            ax.plot(Xm[:, i], np.full(len(Xm), 0.14), '|', color='#999999', ms=5, alpha=0.4)
        ax.axhline(1, color='#999999', lw=0.8, ls='--'); ax.set_yscale('log'); ax.set_ylim(0.125, 16)
        ax.yaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2, 4, 8, 16]))
        if e.OR_ust.max() > 16 or e.OR_alt.min() < 0.125:
            ax.text(0.98, 0.97, 'bant eksen sınırında kesildi', transform=ax.transAxes, ha='right', va='top', fontsize=7, color='#777777')
        if len(e) > 2:                                        # yalnizca surekli degiskenler: tam sayi ve virgullu eksen
            if np.allclose(Xm[:, i], np.round(Xm[:, i])):
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.set_title(AD.get(c, c), fontsize=9.5, loc='left')
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for j in range(n, sat * sut):
        axs.flat[j].axis('off')
    fig.supylabel('Olasılık oranı (ortalama hastaya göre, log ölçek)', fontsize=9)
    fig.suptitle('Risk faktörlerinin etkisi: nihai GAM, gölge = %95 bootstrap güven bandı', fontsize=11, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(dosya); plt.close(fig)


if __name__ == '__main__':
    main()
