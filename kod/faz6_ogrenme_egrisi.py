"""FAZ 6: OGRENME EGRISI ve RILEY ORNEKLEM HESABI

Danisman: "Egitim verisinin %20'den %100'une kadari, ayni ic ice duzenle; Riley orneklem hesabi.
Bulunacak: gereken daha fazla hasta mi, yeni degisken mi; kac hasta gerekir."

  * Her dis turun egitim kisminin %20/40/60/80/100'u (tabakali) alinir; doldurma, V4 secimi, ayar ve esik secimi bu
    alt ornekle ic ice yapilir; test katlari degismez. %100 noktasi Faz 2-5'ten kayittan okunur.
  * Egri uzatmasi: AUC(n) = a - b n^(-c); 10 tekrarin bootstrap'iyla guven araligi (kaba tahmin).
  * Riley: aday parametre sayisi ve C senaryolariyla en az hasta sayisi; 856 hastada beklenen kuculme faktoru,
    Faz 5'te gozlenen kalibrasyon egimiyle karsilastirilir.

  python faz6_ogrenme_egrisi.py --deneme
  python faz6_ogrenme_egrisi.py --is 12
"""
import argparse, os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import curve_fit
import ayarlar as A
import degerlendirme as D
import riley as R
from veri import hazirla

virgul = lambda v, n=3: f'{v:.{n}f}'.replace('.', ',')


def egri(n, a, b, c):
    return a - b * np.power(n, -c)


def uzat(x, y):
    try:
        p, _ = curve_fit(egri, x, y, p0=[0.65, 2.0, 0.5], bounds=([0.5, 0.0, 0.01], [1.0, 100.0, 3.0]), maxfev=20000)
        return p
    except Exception:
        return np.array([np.nan] * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz6'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz6_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, _, _, _ = hazirla()
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y))

    log('==== FAZ 6 basladi')
    cfg = {o: dict(vary=A.NIHAI_VARYASYON, model=A.NIHAI_MODEL, denge=A.NIHAI_DENGELEME, oran=o) for o in A.OGRENME_ORANLARI}
    K = D.calistir(list(cfg.values()), S, a.isler, log)
    T = {o: D.tekrar_tablosu(K, D.anahtar(c), S, y) for o, c in cfg.items()}
    tam = all(len(T[o]) == S['N_TEKRAR'] for o in cfg)
    kontrol('Butun oranlarda butun tekrarlar tamam', tam, ', '.join(f'%{int(100 * o)}: {len(T[o])}' for o in cfg))
    if not tam:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return
    # her oranda egitim hasta ve kanserli sayisi
    nn = {o: np.mean([r['egitimN'] for r in K if r['anahtar'] == D.anahtar(c)]) for o, c in cfg.items()}
    pz = {o: np.mean([r['egitimPoz'] for r in K if r['anahtar'] == D.anahtar(c)]) for o, c in cfg.items()}
    kontrol('Test katlari her oranda ayni (yalnizca egitim kismi kuculuyor)',
            all(sorted(r['te']) == sorted(q['te']) for o in cfg for r in K if r['anahtar'] == D.anahtar(cfg[o])
                for q in K if q['anahtar'] == D.anahtar(cfg[1.0]) and q['r'] == r['r'] and q['k'] == r['k']))

    # ---- 1) Ogrenme egrisi tablosu
    oe = pd.DataFrame([dict(Egitim_yuzde=int(100 * o), Egitim_hasta=nn[o], Egitim_kanserli=pz[o],
                            Egitim_AUC=T[o].Egitim_AUC.mean(), IcDogrulama_AUC=T[o].IcDogrulama_AUC.mean(),
                            Test_AUC=T[o].AUC.mean(), Test_AUC_ss=T[o].AUC.std(ddof=1) if len(T[o]) > 1 else 0.0,
                            Test_AUC_KatOrtalamasi=T[o].AUC_KatOrtalamasi.mean(),
                            Egitim_test_farki=T[o].Egitim_AUC.mean() - T[o].AUC.mean()) for o in cfg])
    son_artis = oe.Test_AUC.iloc[-1] - oe.Test_AUC.iloc[-2]
    fark100 = oe.Egitim_test_farki.iloc[-1]

    # ---- 2) Uzatma: AUC(n) = a - b n^-c ; tekrarlarin bootstrap'i
    x = oe.Egitim_hasta.values
    Y = np.array([T[o].sort_values('Tekrar').AUC.values for o in cfg]).T          # tekrar x oran
    p_ana = uzat(x, Y.mean(axis=0))
    hedef_n = {f'{m} kat ({int(m * x[-1])} egitim hastasi)': m * x[-1] for m in (2, 5, 10)}
    def gerek_n(p, t):
        return (p[1] / (p[0] - t)) ** (1 / p[2]) if p[0] > t else np.inf
    bs_p = []
    if len(Y) > 1:
        rng = np.random.default_rng(A.TOHUM)
        for _ in range(A.UZATMA_BOOTSTRAP):
            bs_p.append(uzat(x, Y[rng.integers(0, len(Y), len(Y))].mean(axis=0)))
    bs_p = np.array([q for q in bs_p if not np.isnan(q).any()]) if bs_p else np.empty((0, 3))
    def ga(f):
        if len(bs_p) == 0:
            return np.nan, np.nan
        v = np.array([f(q) for q in bs_p]); v = v[np.isfinite(v)] if np.isfinite(v).any() else v
        return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.inf, np.inf)
    uz = [dict(Tahmin='Tavan (a): sinirsiz hastayla ulasilabilecek AUC', Deger=p_ana[0], GA_alt=ga(lambda q: q[0])[0], GA_ust=ga(lambda q: q[0])[1])]
    for ad, n_ in hedef_n.items():
        lo, hi = ga(lambda q: egri(n_, *q))
        uz.append(dict(Tahmin=f'AUC, {ad}', Deger=egri(n_, *p_ana), GA_alt=lo, GA_ust=hi))
    for t in A.HEDEF_AUC:
        oran_ulasilamaz = float(np.mean([q[0] <= t for q in bs_p])) if len(bs_p) else np.nan
        lo, hi = ga(lambda q: gerek_n(q, t))
        uz.append(dict(Tahmin=f'AUC {virgul(t, 2)} icin gereken egitim hastasi', Deger=gerek_n(p_ana, t), GA_alt=lo, GA_ust=hi,
                       Not=f'bootstrap orneklerinin %{100 * oran_ulasilamaz:.0f} inde tavan bu degerin altinda (ulasilamaz)'))
    uz = pd.DataFrame(uz)

    # ---- 3) Riley
    phi = y.mean(); C_ana = T[1.0].AUC.mean()
    Cs = [('Bu calisma (Faz 5 birlesik AUC)', C_ana)] + [(f'Senaryo C = {virgul(c, 2)}', c) for c in A.RILEY_C_SENARYO]
    r2 = {c: R.c_den_r2cs(c, phi)[0] for _, c in Cs}
    ri = []
    for pad, P in A.RILEY_P.items():
        for cad, c in Cs:
            o = R.orneklem(P, phi, r2[c])
            ri.append(dict(Aday_parametre=pad, P=P, C=c, C_aciklama=cad, R2_CoxSnell=r2[c], **o,
                           Bu_veriden_kat=o['Gereken_hasta'] / len(y)))
    ri = pd.DataFrame(ri)
    gozlenen_egim = np.nan
    f5 = os.path.join(S['KOK'], 'faz5', 'Faz5_Nihai_Model.xlsx')
    if os.path.exists(f5):
        k5 = pd.read_excel(f5, sheet_name='Kalibrasyon'); gozlenen_egim = float(k5.loc[k5.Olcut == 'Kalibrasyon_egimi', 'Ortalama'].iloc[0])
    kuc = pd.DataFrame([dict(Aday_parametre=pad, P=P, Hasta=n_, Beklenen_kuculme=R.beklenen_kuculme(P, n_, r2[C_ana]),
                             Faz5_gozlenen_kalibrasyon_egimi=gozlenen_egim)
                        for pad, P in A.RILEY_P.items() for n_ in (int(round(x[-1])), len(y))])

    # ---- 4) Onceden yazilmis yorum kurallari
    hasta = bool(son_artis > 0 and fark100 >= 0.10)
    ga_a = (uz.GA_alt.iloc[0], uz.GA_ust.iloc[0])
    guvenilir = bool(p_ana[0] < A.UZATMA_TAVAN_SINIRI and np.isfinite(ga_a[0]) and (ga_a[1] - ga_a[0]) <= A.UZATMA_GA_GENISLIGI)
    degisken = bool(p_ana[0] < 0.70) if guvenilir else None
    rana = ri[(ri.P == 28) & (ri.C == C_ana)].iloc[0]
    r70 = ri[(ri.P == 28) & (np.isclose(ri.C, 0.70))].iloc[0]
    yorum = pd.DataFrame([
        dict(Soru='Daha fazla hasta isareti', Kural='Test AUC %80->%100 artiyor VE %100de egitim-test farki >= 0,10',
             Bulgu=f'artis {son_artis:+.3f}, fark {fark100:.3f}', Sonuc='VAR' if hasta else 'YOK'),
        dict(Soru='Uzatma guvenilir mi', Kural='Tavan < 0,99 VE tavanin %95 GA genisligi <= 0,20',
             Bulgu=f'tavan {p_ana[0]:.3f} (%95 GA {ga_a[0]:.3f}-{ga_a[1]:.3f})', Sonuc='EVET' if guvenilir else 'HAYIR'),
        dict(Soru='Yeni degisken isareti', Kural='Uzatma guvenilirse: tavan 0,70in altinda',
             Bulgu=f'tavan {p_ana[0]:.3f}', Sonuc='BELIRLENEMEDI (uzatma guvenilir degil)' if degisken is None else ('VAR' if degisken else 'YOK')),
        dict(Soru='Riley: yeni degiskenler C yi 0,70e cikarsa (P=28)', Kural='Ayni olcutler, C = 0,70',
             Bulgu=f'{r70.Gereken_hasta} hasta ({r70.Gereken_olay} kanserli); bu verinin {r70.Bu_veriden_kat:.0f} kati', Sonuc=f'{r70.Gereken_hasta}'),
        dict(Soru='Kac hasta gerekir (Riley, P=28)', Kural='Kuculme >= 0,9 ve iyimserlik <= 0,05 icin en az hasta',
             Bulgu=f'{rana.Gereken_hasta} hasta ({rana.Gereken_olay} kanserli); bu verinin {rana.Bu_veriden_kat:.0f} kati',
             Sonuc=f'{rana.Gereken_hasta}')])
    log('YORUM: daha fazla hasta ' + ('VAR' if hasta else 'YOK') + ' | uzatma ' + ('guvenilir' if guvenilir else 'GUVENILIR DEGIL') +
        ' | yeni degisken ' + ('belirlenemedi' if degisken is None else ('VAR' if degisken else 'YOK')) +
        f' | Riley (P=28) {rana.Gereken_hasta} hasta')

    sekil(oe, x, Y, p_ana, bs_p, ri, C_ana, len(y), guvenilir, os.path.join(cikis, 'Ogrenme_Egrisi.png'))
    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz6_Ogrenme_Egrisi.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        yorum.to_excel(w, sheet_name='Yorum', index=False)
        oe.to_excel(w, sheet_name='Ogrenme_Egrisi', index=False)
        uz.to_excel(w, sheet_name='Uzatma', index=False)
        pd.DataFrame([dict(a=p_ana[0], b=p_ana[1], c=p_ana[2], Bootstrap_basarili=len(bs_p))]).to_excel(w, sheet_name='Uzatma_Parametreleri', index=False)
        ri.to_excel(w, sheet_name='Riley', index=False)
        kuc.to_excel(w, sheet_name='Riley_Kuculme', index=False)
        pd.concat([T[o].assign(Egitim_yuzde=int(100 * o)) for o in cfg]).to_excel(w, sheet_name='Tekrarlar', index=False)
    print(Kt.to_string(index=False)); print(oe.round(3).to_string(index=False)); print(uz.round(3).to_string(index=False))
    print(ri[['Aday_parametre', 'C', 'R2_CoxSnell', 'Gereken_hasta', 'Gereken_olay', 'Bu_veriden_kat']].round(4).to_string(index=False))
    print(kuc.round(3).to_string(index=False)); print(yorum.to_string(index=False))
    log('==== FAZ 6 ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU'))


def sekil(oe, x, Y, p, bs_p, ri, C_ana, n_tum, guvenilir, dosya):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300, gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax.plot(x, oe.Egitim_AUC, 'o--', color='#9a9a9a', lw=1.6, ms=5, label='Eğitim AUC')
    ax.plot(x, oe.IcDogrulama_AUC, 's-', color='#e08a2c', lw=1.8, ms=5, label='İç doğrulama AUC')
    ax.fill_between(x, oe.Test_AUC - oe.Test_AUC_ss, oe.Test_AUC + oe.Test_AUC_ss, color='#2a6fdb', alpha=0.15, lw=0)
    ax.plot(x, oe.Test_AUC, 'o-', color='#2a6fdb', lw=2.4, ms=6, label='Test AUC (± 1 ss)')
    for xi, v in zip(x, oe.Test_AUC):
        ax.annotate(virgul(v), (xi, v), textcoords='offset points', xytext=(0, -14), ha='center', fontsize=8, color='#2a6fdb')
    ax.axhline(0.5, color='#999999', lw=1, ls=':')
    ax.set_xticks(x); ax.set_xticklabels([f'{int(round(n))}\n({int(round(k))} poz.)' for n, k in zip(x, oe.Egitim_kanserli)], fontsize=8)
    ax.set_ylim(0.45, 1.0); ax.set_xlabel('Eğitimde kullanılan hasta sayısı'); ax.set_ylabel('AUC')
    ax.set_title('Öğrenme eğrisi (iç içe düzen)', loc='left', fontsize=11)
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    # sag panel: uzatma ve Riley
    g = np.logspace(np.log10(100), np.log10(200000), 200)
    if len(bs_p):
        E = np.array([egri(g, *q) for q in bs_p]); lo, hi = np.percentile(E, [2.5, 97.5], axis=0)
        bx.fill_between(g, lo, hi, color='#2a6fdb', alpha=0.12, lw=0, label='%95 güven bandı (bootstrap)')
    bx.plot(g, egri(g, *p), color='#2a6fdb', lw=2, ls='--', label='Uzatılmış eğri')
    bx.plot(x, Y.mean(axis=0), 'o', color='#2a6fdb', ms=6, label='Gözlenen test AUC')
    bx.axhline(0.70, color='#d0453a', lw=1, ls=':'); bx.text(110, 0.705, 'kabul edilebilir ayırt etme (0,70)', fontsize=8, color='#d0453a')
    bx.axvline(n_tum, color='#555555', lw=1); bx.text(n_tum * 1.08, 0.47, f'bu veri\n{n_tum} hasta', fontsize=8, color='#555555')
    r = ri[(ri.P == 28) & (np.isclose(ri.C, C_ana))].iloc[0]
    bx.axvline(r.Gereken_hasta, color='#7a3fb0', lw=1)
    bx.text(r.Gereken_hasta * 0.92, 0.47, f'Riley en az\n{int(r.Gereken_hasta):,} hasta'.replace(',', '.'), fontsize=8, color='#7a3fb0', ha='right')
    bx.set_xscale('log'); bx.set_ylim(0.45, 0.85); bx.set_xlim(100, 200000)
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{int(v):,}'.replace(',', '.')))
    bx.set_xlabel('Eğitim hasta sayısı (log ölçek)')
    bx.set_title(f'Uzatma: tavan ≈ {virgul(p[0])}' if guvenilir else 'Uzatma güvenilir değil: kesin tavan çıkarılamıyor', loc='left', fontsize=11,
                 color='#222222' if guvenilir else '#b23b30')
    bx.legend(loc='upper left', fontsize=8, frameon=False)
    for a_ in (ax, bx):
        a_.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')))
        for s in ['top', 'right']: a_.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(dosya); plt.close(fig)


if __name__ == '__main__':
    main()
