"""FAZ 7: SMEAR ANALIZI (risk modeli smear'in TAMAMLAYICISI olarak)

Danisman: "Smear'i negatif kadinlarda AUC; 'yalnizca smear' ile 'smear ve model birlikte' karsilastirmasi; karar
egrisi analizi. Bulunacak: model, smear'in kacirdigi kanserlileri bulmaya katki saglıyor mu."

  * Risk modeli nihai tariftir (V4, GAM, dengelemesiz); test tahminleri Faz 5 kayitlarindan okunur.
    Smear modele GIRDI OLARAK HIC GIRMEZ.
  * Strateji esikleri her turda YALNIZCA egitim hastalarinin ic dogrulama tahminlerinden secilir. Motor bu tahminleri
    kaydetmedigi icin ayni tohumlarla birebir yeniden hesaplanir; program yeniden hesaplanan esigin ve test
    tahminlerinin kayittakilerle ayni oldugunu dogrular.
  * Karar egrisinde olasiliklar her turda yalnizca egitimle yeniden kalibre edilir (birincil); ham hali duyarlilik.

  python faz7_smear.py --deneme
  python faz7_smear.py --is 12
"""
import argparse, math, os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import minimize
from scipy.stats import wilcoxon, t as tdag
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import ayarlar as A
import degerlendirme as D
from veri import hazirla, dis_bolmeler, egitim_test
from doldurma import Doldurucu
from secim import sec, BAYRAK
from modeller import ALAN, egit, skor

virgul = lambda v, n=3: f'{v:.{n}f}'.replace('.', ',')


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def yeniden_kalibre(oof, y):
    """Lojistik yeniden kalibrasyon: y ~ a + b logit(oof). Yalnizca egitimin ic dogrulama tahminleriyle."""
    z = _logit(oof)
    nll = lambda q: np.sum(np.logaddexp(0, q[0] + q[1] * z) - y * (q[0] + q[1] * z))
    return minimize(nll, [0.0, 1.0], method='BFGS').x


def tur(g):
    """Bir dis turu motorla AYNI adimlar ve tohumlarla yeniden kurar; egitimin ic tahminlerinden esikleri secer."""
    r, k, S, x = g['r'], g['k'], g['S'], g['kayit']
    X, y, smear, _, _ = hazirla()
    tr, te = egitim_test(dis_bolmeler(y), r, k)
    Xd = Doldurucu().fit(X.iloc[tr]).transform(X)
    sutun = sec(Xd.iloc[tr], y[tr])[A.NIHAI_VARYASYON] + BAYRAK
    Xm = Xd[sutun].values.astype(float); Xtr, ytr, smtr = Xm[tr], y[tr], smear[tr]
    ts = S['TOHUM'] + 1000 * r + k
    ic = list(StratifiedKFold(S['K_IC'], shuffle=True, random_state=ts).split(Xtr, ytr))
    p = [x['ayar'][d.name] for d in ALAN['GAM']]
    oof = np.full(len(ytr), np.nan)
    for j, (a, b) in enumerate(ic):
        sc, m = egit('GAM', p, Xtr[a], ytr[a], A.NIHAI_DENGELEME, ts + j); oof[b] = skor(sc, m, Xtr[b])
    sc, m = egit('GAM', p, Xtr, ytr, A.NIHAI_DENGELEME, ts)
    s_test = skor(sc, m, Xm[te])
    esik = {f'dilim{int(round(100 * q))}': float(np.quantile(oof[smtr == 0], 1 - q)) for q in A.SMEAR_DILIMLERI}
    gerek = math.ceil(A.HEDEF_DUYARLILIK * ytr.sum()) - int(((smtr == 1) & (ytr == 1)).sum())
    kacan = np.sort(oof[(smtr == 0) & (ytr == 1)])[::-1]
    esik['birlesik80'] = float(kacan[gerek - 1]) if gerek > 0 else float('inf')
    esik['risk80'] = D.duyarlilik_esigi(oof, ytr, S['HEDEF_DUYARLILIK'])
    kal = yeniden_kalibre(oof, ytr)
    return dict(r=r, k=k, te=te.tolist(), esik=esik, kal=[float(v) for v in kal], sutunlar=sutun,
                ayni_esik=abs(esik['risk80'] - x['esik80']) < 1e-6, ayni_skor=bool(np.allclose(s_test, x['skor'], atol=1e-6)),
                ayni_test=te.tolist() == x['te'])


def nb_tek(d, oran):
    """Nadeau-Bengio tek orneklem: 50 katin (deger - 0,5) farklari."""
    d = np.asarray(d, float); v = d.var(ddof=1) * (1 / len(d) + oran)
    t = d.mean() / np.sqrt(v) if v > 0 else np.nan
    return float(t), float(2 * tdag.sf(abs(t), len(d) - 1)) if np.isfinite(t) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz7'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz7_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, smear, _, _ = hazirla(); n = len(y); neg = smear == 0
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y))

    log('==== FAZ 7 basladi')
    c = dict(vary=A.NIHAI_VARYASYON, model=A.NIHAI_MODEL, denge=A.NIHAI_DENGELEME)
    K = D.calistir([c], S, a.isler, log); ank = D.anahtar(c)
    kay = {(x['r'], x['k']): x for x in K if x['anahtar'] == ank}
    tam = len(kay) == S['N_TEKRAR'] * S['K_DIS']
    kontrol('Nihai tarifin butun turlari kayitta', tam, f'{len(kay)} tur')
    if not tam:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return
    log('Egitim tahminleri ve strateji esikleri yeniden hesaplaniyor...')
    isler = [dict(r=r, k=k, S=S, kayit=kay[(r, k)]) for (r, k) in sorted(kay)]
    if a.isler > 1:
        from joblib import Parallel, delayed
        Tu = Parallel(n_jobs=a.isler)(delayed(tur)(g) for g in isler)
    else:
        Tu = [tur(g) for g in isler]
    Tu = {(t['r'], t['k']): t for t in Tu}
    kontrol('Yeniden kurulan turlar kayittakiyle birebir ayni (test hastalari, test tahminleri, %80 esigi)',
            all(t['ayni_test'] and t['ayni_skor'] and t['ayni_esik'] for t in Tu.values()),
            f"{sum(t['ayni_test'] and t['ayni_skor'] and t['ayni_esik'] for t in Tu.values())} / {len(Tu)} tur")
    kontrol('Smear (Citology) hicbir turda modele girdi olarak girmedi', all('Citology' not in t['sutunlar'] for t in Tu.values()))
    kontrol('Smear-negatif kanserli her test katinda var', min(int(y[np.array(t['te'])][neg[np.array(t['te'])]].sum()) for t in Tu.values()) > 0)

    # ---- tekrar bazinda birlesik tahminler, esikler, yeniden kalibre olasiliklar
    rows_auc, rows_str, rows_dca, kat_auc = [], [], [], []
    TP0, FP0 = int(((smear == 1) & (y == 1)).sum()), int(((smear == 1) & (y == 0)).sum())
    oran_tr = np.mean([len(t['te']) / (n - len(t['te'])) for t in Tu.values()])
    for r in range(1, S['N_TEKRAR'] + 1):
        s = np.full(n, np.nan); pk = np.full(n, np.nan); E = {}
        for k in range(1, S['K_DIS'] + 1):
            t = Tu[(r, k)]; te = np.array(t['te']); sc_ = np.array(kay[(r, k)]['skor'])
            s[te] = sc_; pk[te] = 1 / (1 + np.exp(-(t['kal'][0] + t['kal'][1] * _logit(sc_))))
            for key, v in t['esik'].items():
                E.setdefault(key, np.full(n, np.nan))[te] = v
            m = neg[te]
            kat_auc.append(dict(Tekrar=r, Kat=k, AUC_smear_negatif=roc_auc_score(y[te][m], sc_[m]), Kanserli=int(y[te][m].sum())))
        rows_auc.append(dict(Tekrar=r, AUC_tum=roc_auc_score(y, s), AUC_smear_negatif=roc_auc_score(y[neg], s[neg]),
                             AUC_smear_pozitif=roc_auc_score(y[~neg], s[~neg])))
        strat = {'Yalnizca smear': smear == 1}
        for q in A.SMEAR_DILIMLERI:
            key = f'dilim{int(round(100 * q))}'
            strat[f'Smear + en riskli %{int(round(100 * q))}'] = (smear == 1) | (neg & (s >= E[key]))
        strat['Smear + toplam duyarlilik >= %80'] = (smear == 1) | (neg & (s >= E['birlesik80']))
        strat['Yalnizca risk modeli (duyarlilik >= %80)'] = s >= E['risk80']
        for ad, kr in strat.items():
            TP = int((kr & (y == 1)).sum()); FP = int((kr & (y == 0)).sum()); ek = kr & neg if ad.startswith('Smear +') else None
            d = dict(Tekrar=r, Strateji=ad, Yakalanan_kanserli=TP, Duyarlilik=TP / y.sum(), Ozgulluk=1 - FP / (n - y.sum()),
                     Yanlis_alarm=FP, Biyopsi=int(kr.sum()))
            if ek is not None:
                d.update(Ek_yakalanan=TP - TP0, Ek_yanlis_alarm=FP - FP0, Isaretlenen_smear_negatif=int(ek.sum()),
                         Isaretlenenlerde_kanser_orani=y[ek].mean() if ek.sum() else np.nan,
                         Lift=(y[ek].mean() / y[neg].mean()) if ek.sum() else np.nan)
            rows_str.append(d)
        for pt in A.KARAR_EGRISI_ESIKLERI:
            w = pt / (1 - pt); nb = lambda kr: (((kr) & (y == 1)).sum() - ((kr) & (y == 0)).sum() * w) / n
            rows_dca.append(dict(Tekrar=r, Risk_esigi=pt, Herkese=y.mean() - (1 - y.mean()) * w, Hicbirine=0.0,
                                 Yalnizca_smear=nb(smear == 1),
                                 Yalnizca_model=nb(pk >= pt), Smear_arti_model=nb((smear == 1) | (pk >= pt)),
                                 Yalnizca_model_ham=nb(s >= pt), Smear_arti_model_ham=nb((smear == 1) | (s >= pt))))
    Ta, Ts, Td, Tk = pd.DataFrame(rows_auc), pd.DataFrame(rows_str), pd.DataFrame(rows_dca), pd.DataFrame(kat_auc)

    # ---- 1) ayirt etme ve onceden yazilmis kural
    ae = []
    for grp, kol in [('Butun hastalar', 'AUC_tum'), ('Smear negatif (BIRINCIL)', 'AUC_smear_negatif'), ('Smear pozitif', 'AUC_smear_pozitif')]:
        w_p = wilcoxon(Ta[kol] - 0.5).pvalue if len(Ta) > 1 else np.nan
        ae.append(dict(Grup=grp, AUC_ort=Ta[kol].mean(), AUC_ss=Ta[kol].std(ddof=1) if len(Ta) > 1 else 0.0,
                       Tesadufun_ustunde_tekrar=int((Ta[kol] > 0.5).sum()), Wilcoxon_p_05e_karsi=w_p))
    nb_t, nb_p = nb_tek(Tk.AUC_smear_negatif - 0.5, oran_tr)
    ae[1].update(AUC_KatOrtalamasi=Tk.AUC_smear_negatif.mean(), NB_t=nb_t, NB_p_05e_karsi=nb_p)
    katki = bool(nb_p < 0.05 and Tk.AUC_smear_negatif.mean() > 0.5)
    karar = (f'Smear-negatif kadinlarda AUC {Ta.AUC_smear_negatif.mean():.3f} (kat ortalamasi {Tk.AUC_smear_negatif.mean():.3f}); '
             f'Nadeau-Bengio p = {nb_p:.4f}, Wilcoxon p = {ae[1]["Wilcoxon_p_05e_karsi"]:.4f}. Onceden yazilmis kurala gore: '
             + ('model, smear in kacirdigi kanserlileri ayirt etmeye ANLAMLI KATKI SAGLIYOR.' if katki else
                'katki 0,5 ten anlamli bicimde farkli DEGIL.'))
    log('KARAR: ' + karar)

    # ---- 2) stratejiler ozet + 1000 kadin
    sira = list(dict.fromkeys(Ts.Strateji))
    st = Ts.drop(columns='Tekrar').groupby('Strateji', sort=False).agg(['mean', 'std'])
    st.columns = [f'{a_}_{"ort" if b == "mean" else "ss"}' for a_, b in st.columns]; st = st.loc[sira].reset_index()
    st['Ek_kanserli_basina_ek_biyopsi'] = st.Ek_yanlis_alarm_ort / st.Ek_yakalanan_ort
    f1000 = 1000 / n
    bin_ = pd.DataFrame([dict(Strateji=r_.Strateji, Yakalanan_kanserli_1000de=r_.Yakalanan_kanserli_ort * f1000,
                              Kacan_kanserli_1000de=(y.sum() - r_.Yakalanan_kanserli_ort) * f1000,
                              Yanlis_alarm_1000de=r_.Yanlis_alarm_ort * f1000, Biyopsi_1000de=r_.Biyopsi_ort * f1000) for r_ in st.itertuples()])

    # ---- 3) karar egrisi
    dk = Td.groupby('Risk_esigi').mean().drop(columns='Tekrar').reset_index()
    for ad, kol in [('Kalibre', 'Smear_arti_model'), ('Ham', 'Smear_arti_model_ham')]:
        f_ = Td.assign(F=Td[kol] - Td.Yalnizca_smear).groupby('Risk_esigi').F
        dk[f'{ad}_smear_arti_model_eksi_smear'] = f_.mean().values
        dk[f'{ad}_model_daha_iyi_tekrar'] = f_.apply(lambda v: int((v > 1e-12).sum())).values

    sekil(st, dk, TP0, FP0, int(y[neg].sum()), int(neg.sum()), os.path.join(cikis, 'Smear_Analizi.png'))
    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz7_Smear.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        pd.DataFrame([dict(Kural='Nadeau-Bengio tek orneklem p < 0,05 (smear-negatif AUC > 0,5) ise katki var', Sonuc=karar)]).to_excel(w, sheet_name='Karar', index=False)
        pd.DataFrame(ae).to_excel(w, sheet_name='Ayirt_Etme', index=False)
        st.to_excel(w, sheet_name='Stratejiler', index=False)
        bin_.to_excel(w, sheet_name='Bin_Kadinda', index=False)
        dk.to_excel(w, sheet_name='Karar_Egrisi', index=False)
        Ta.to_excel(w, sheet_name='Tekrarlar_AUC', index=False); Tk.to_excel(w, sheet_name='Katlar_AUC', index=False)
        Ts.to_excel(w, sheet_name='Tekrarlar_Strateji', index=False)
        pd.DataFrame([dict(Tekrar=t['r'], Kat=t['k'], **{f'esik_{a_}': b for a_, b in t['esik'].items()},
                           kalibrasyon_kesisim=t['kal'][0], kalibrasyon_egim=t['kal'][1]) for t in Tu.values()]).to_excel(w, sheet_name='Katmanlar', index=False)
    print(Kt.to_string(index=False)); print(pd.DataFrame(ae).round(4).to_string(index=False))
    print(st[['Strateji', 'Yakalanan_kanserli_ort', 'Ozgulluk_ort', 'Ek_yakalanan_ort', 'Ek_yanlis_alarm_ort', 'Ek_kanserli_basina_ek_biyopsi',
              'Isaretlenenlerde_kanser_orani_ort', 'Lift_ort']].round(3).to_string(index=False))
    print(dk[['Risk_esigi', 'Herkese', 'Yalnizca_smear', 'Smear_arti_model', 'Kalibre_smear_arti_model_eksi_smear', 'Kalibre_model_daha_iyi_tekrar']].round(4).to_string(index=False))
    log('==== FAZ 7 ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU') + ' | ' + karar)


def sekil(st, dk, TP0, FP0, neg_kanser, neg_n, dosya):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    # sol: strateji takasi + rastgele secim cizgisi
    s0 = st[st.Strateji == 'Yalnizca smear'].iloc[0]
    ek = st[st.Strateji.str.startswith('Smear + en riskli')]
    x_max = max(ek.Ek_yanlis_alarm_ort.max() * 1.15, 50)
    xx = np.linspace(0, x_max, 50); oran = neg_kanser / (neg_n - neg_kanser)
    ax.plot(FP0 + xx, TP0 + xx * oran, color='#999999', ls='--', lw=1.2, label='Smear + rastgele seçilen smear-negatif kadınlar')
    ax.plot([FP0] + list(FP0 + ek.Ek_yanlis_alarm_ort), [TP0] + list(TP0 + ek.Ek_yakalanan_ort), 'o-', color='#2a6fdb', lw=2, ms=6,
            label='Smear + risk modelinin en riskli dilimi')
    ax.plot([FP0], [TP0], 'o', color='#555555', ms=8)
    ax.annotate('yalnızca smear', (FP0, TP0), textcoords='offset points', xytext=(6, -12), fontsize=8, color='#555555')
    for r_ in ek.itertuples():
        ax.annotate(r_.Strateji.replace('Smear + en riskli ', ''), (FP0 + r_.Ek_yanlis_alarm_ort, TP0 + r_.Ek_yakalanan_ort),
                    textcoords='offset points', xytext=(-6, 8), fontsize=8, color='#2a6fdb', ha='right')
    ax.set_xlabel('Yanlış alarm (gereksiz biyopsi), 856 kadında'); ax.set_ylabel('Yakalanan biyopsi pozitif (55 içinde)')
    ax.set_title('Model, smear\u2019in kaçırdıklarını rastgele seçimden iyi buluyor mu?', loc='left', fontsize=10.5)
    ax.legend(loc='lower right', fontsize=8, frameon=False)
    # sag: karar egrisi (yeniden kalibre)
    x = dk.Risk_esigi * 100
    bx.plot(x, dk.Herkese, color='#bbbbbb', lw=1.2, label='Herkese biyopsi')
    bx.axhline(0, color='#888888', lw=1, label='Hiç kimseye')
    bx.plot(x, dk.Yalnizca_smear, color='#555555', lw=2, label='Yalnızca smear')
    bx.plot(x, dk.Smear_arti_model, color='#2a6fdb', lw=2.4, label='Smear + risk modeli')
    bx.plot(x, dk.Yalnizca_model, color='#2a6fdb', lw=1.2, ls=':', label='Yalnızca risk modeli')
    lo = min(-0.01, dk[['Yalnizca_smear', 'Smear_arti_model', 'Yalnizca_model']].min().min() - 0.005)
    bx.set_ylim(lo, max(0.06, dk.Herkese.max() + 0.005)); bx.set_xlabel('Biyopsi için risk eşiği (%)'); bx.set_ylabel('Net fayda')
    bx.set_title('Karar eğrisi (olasılıklar eğitimle yeniden kalibre)', loc='left', fontsize=10.5)
    bx.legend(loc='upper right', fontsize=8, frameon=False)
    for a_ in (ax, bx):
        for s_ in ['top', 'right']: a_.spines[s_].set_visible(False)
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.3f}'.replace('.', ',')))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
    fig.tight_layout(); fig.savefig(dosya); plt.close(fig)


if __name__ == '__main__':
    main()
