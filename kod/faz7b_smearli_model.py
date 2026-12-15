"""FAZ 7b: SMEAR'LI MODEL (ikincil analiz; nihai modeli degistirmez)

Nihai tarifin aynisi (V4 + bayraklar, GAM, dengelemesiz, ayni bolmeler, her sey ic ice); smear (Citology) suzgecten
gecmeden sabit bir sutun olarak eklenir. Uc strateji ayni bolmelerle karsilastirilir:
  Yalnizca smear (tek basina test) | Yalnizca risk faktorleri (nihai model) | Risk faktorleri + smear
Artisin kaynagi iki farkla raporlanir: (smear'li - yalnizca smear) ve (smear'li - yalnizca risk faktorleri).

  python faz7b_smearli_model.py --deneme
  python faz7b_smearli_model.py --is 12
"""
import argparse, os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, t as tdag
from sklearn.metrics import roc_auc_score, average_precision_score
import ayarlar as A
import degerlendirme as D
from veri import hazirla

virgul = lambda v, n=3: f'{v:.{n}f}'.replace('.', ',')


def nb(d, oran):
    d = np.asarray(d, float); v = d.var(ddof=1) * (1 / len(d) + oran)
    t = d.mean() / np.sqrt(v) if v > 0 else np.nan
    return float(d.mean()), float(t), float(2 * tdag.sf(abs(t), len(d) - 1)) if np.isfinite(t) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--is', dest='isler', type=int, default=1)
    ap.add_argument('--deneme', action='store_true')
    a = ap.parse_args()
    S = D.ayar_seti(a.deneme)
    cikis = os.path.join(S['KOK'], 'faz7b'); os.makedirs(cikis, exist_ok=True)
    gl = open(os.path.join(cikis, 'faz7b_gunlugu.txt'), 'a', encoding='utf-8')
    def log(t):
        s = f'{datetime.now():%Y-%m-%d %H:%M:%S} | {t}'; print(s, flush=True); gl.write(s + '\n'); gl.flush()
    X, y, smear, _, _ = hazirla(); n = len(y)
    kontroller = []
    def kontrol(ad, ok, acik=''):
        kontroller.append(dict(Kontrol=ad, Sonuc='GECTI' if ok else 'KALDI', Aciklama=acik))
    kontrol('Bolmeler Faz 1 ile birebir ayni', D.bolme_kontrolu(S, y))
    log('==== FAZ 7b basladi')
    risk = dict(vary=A.NIHAI_VARYASYON, model=A.NIHAI_MODEL, denge=A.NIHAI_DENGELEME)
    sml = dict(risk, smear=True)
    K = D.calistir([risk, sml], S, a.isler, log)
    Tr, Ts = D.tekrar_tablosu(K, D.anahtar(risk), S, y), D.tekrar_tablosu(K, D.anahtar(sml), S, y)
    tam = len(Tr) == S['N_TEKRAR'] and len(Ts) == S['N_TEKRAR']
    kontrol('Iki modelde butun tekrarlar tamam', tam, f'risk {len(Tr)}, smearli {len(Ts)}')
    ks = [x for x in K if x['anahtar'] == D.anahtar(sml)]
    kontrol('Smear her turda modele sabit sutun olarak girdi', all(x['sutunlar'][-1] == A.SMEAR_GIRDI_SUTUN for x in ks))
    if not tam:
        log('Eksik tur var; ayni komutu tekrar calistirin.'); return

    # ---- yalnizca smear: tekrar ve kat bazinda (ayni bolmeler)
    sm_rep, sm_kat = [], {}
    for r, (s, e8, eY, kk) in D.birlesik(K, D.anahtar(risk), S, y).items():
        sm_rep.append(dict(Tekrar=r, AUC=roc_auc_score(y, smear), PRAUC=average_precision_score(y, smear)))
        for x in kk:
            te = np.array(x['te']); sm_kat[(x['r'], x['k'])] = roc_auc_score(y[te], smear[te])
    Tsm = pd.DataFrame(sm_rep)

    # ---- Brier ve beceri (herkese egitimdeki ortalama risk)
    def brier_beceri(ank):
        out = []
        for r, (s, e8, eY, kk) in D.birlesik(K, ank, S, y).items():
            p0 = np.full(n, np.nan)
            for x in kk:
                p0[x['te']] = x['egitimPoz'] / x['egitimN']
            out.append(1 - np.mean((s - y) ** 2) / np.mean((p0 - y) ** 2))
        return float(np.mean(out))
    oz = pd.DataFrame([
        dict(Strateji='Yalnizca smear (tek basina test)', AUC_birlesik=Tsm.AUC.mean(), AUC_ss=0.0,
             AUC_kat_ort=np.mean(list(sm_kat.values())), PRAUC=Tsm.PRAUC.mean(),
             Duyarlilik=(smear[y == 1] == 1).mean(), Ozgulluk=(smear[y == 0] == 0).mean(), Brier_beceri=np.nan),
        dict(Strateji='Yalnizca risk faktorleri (nihai model)', AUC_birlesik=Tr.AUC.mean(), AUC_ss=Tr.AUC.std(ddof=1),
             AUC_kat_ort=Tr.AUC_KatOrtalamasi.mean(), PRAUC=Tr.PRAUC.mean(), Duyarlilik=Tr.Duyarlilik.mean(),
             Ozgulluk=Tr.Ozgulluk.mean(), Brier_beceri=brier_beceri(D.anahtar(risk))),
        dict(Strateji='Risk faktorleri + smear', AUC_birlesik=Ts.AUC.mean(), AUC_ss=Ts.AUC.std(ddof=1),
             AUC_kat_ort=Ts.AUC_KatOrtalamasi.mean(), PRAUC=Ts.PRAUC.mean(), Duyarlilik=Ts.Duyarlilik.mean(),
             Ozgulluk=Ts.Ozgulluk.mean(), Brier_beceri=brier_beceri(D.anahtar(sml)))])

    # ---- karsilastirmalar
    oran = np.mean([len(x['te']) / x['egitimN'] for x in ks])
    ksd = {(x['r'], x['k']): x['testAUC'] for x in ks}
    krd = {(x['r'], x['k']): x['testAUC'] for x in K if x['anahtar'] == D.anahtar(risk)}
    ort = sorted(set(ksd) & set(krd) & set(sm_kat))
    d1 = Ts.set_index('Tekrar').AUC - Tsm.set_index('Tekrar').AUC
    f1, t1, p1 = nb([ksd[i] - sm_kat[i] for i in ort], oran)
    f2, p2w, _, _ = D.eslestirilmis(Ts, Tr, 'AUC'); _, t2, p2, _ = D.nadeau_bengio(K, D.anahtar(sml), D.anahtar(risk), S)
    kars = pd.DataFrame([
        dict(Karsilastirma='Risk faktorleri + smear  -  yalnizca smear', Anlami='Risk faktorlerinin smear e kattigi',
             AUC_farki=float(d1.mean()), Daha_iyi_tekrar=int((d1 > 1e-12).sum()),
             Wilcoxon_p=wilcoxon(d1).pvalue if len(d1) > 1 and np.any(np.abs(d1) > 1e-12) else np.nan, NB_t=t1, NB_p=p1),
        dict(Karsilastirma='Risk faktorleri + smear  -  yalnizca risk faktorleri', Anlami='Smear in risk faktorlerine kattigi',
             AUC_farki=f2, Daha_iyi_tekrar=int(((Ts.set_index('Tekrar').AUC - Tr.set_index('Tekrar').AUC) > 1e-12).sum()),
             Wilcoxon_p=p2w, NB_t=t2, NB_p=p2)])
    sonuc = (f"Smear li model AUC {Ts.AUC.mean():.3f} (kat ort {Ts.AUC_KatOrtalamasi.mean():.3f}); yalnizca smear {Tsm.AUC.mean():.3f}, "
             f"yalnizca risk faktorleri {Tr.AUC.mean():.3f}. Risk faktorlerinin smear e kattigi {d1.mean():+.3f} (NB p = {p1:.3f}); "
             f"smear in risk faktorlerine kattigi {f2:+.3f} (NB p = {p2:.3f}).")
    log('SONUC: ' + sonuc)

    sekil(oz, os.path.join(cikis, 'Smearli_Model.png'))
    Kt = pd.DataFrame(kontroller)
    with pd.ExcelWriter(os.path.join(cikis, 'Faz7b_Smearli_Model.xlsx')) as w:
        Kt.to_excel(w, sheet_name='Kontroller', index=False)
        pd.DataFrame([dict(Sonuc=sonuc, Not='Ikincil analiz; nihai model (yalnizca risk faktorleri) degismez.')]).to_excel(w, sheet_name='Sonuc', index=False)
        oz.to_excel(w, sheet_name='Ozet', index=False)
        kars.to_excel(w, sheet_name='Karsilastirma', index=False)
        pd.concat([Tr.assign(Strateji='Yalnizca risk faktorleri'), Ts.assign(Strateji='Risk faktorleri + smear')]).to_excel(w, sheet_name='Tekrarlar', index=False)
    print(Kt.to_string(index=False)); print(oz.round(3).to_string(index=False)); print(kars.round(4).to_string(index=False))
    log('==== FAZ 7b ' + ('TAMAM' if (Kt.Sonuc != 'KALDI').all() else 'SORUNLU'))


def sekil(oz, dosya):
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=300)
    ad = ['Yalnızca smear\n(tek başına test)', 'Yalnızca risk faktörleri\n(nihai model)', 'Risk faktörleri\n+ smear']
    renk = ['#555555', '#9a9a9a', '#2a6fdb']; yy = np.arange(3)[::-1]
    for yi, r, a_, c in zip(yy, oz.itertuples(), ad, renk):
        ax.errorbar(r.AUC_birlesik, yi, xerr=r.AUC_ss if r.AUC_ss > 0 else None, fmt='o', color=c, ecolor=c, capsize=4, ms=8)
        ax.text(r.AUC_birlesik, yi + 0.22, virgul(r.AUC_birlesik), ha='center', fontsize=9, color=c)
    ax.set_yticks(yy); ax.set_yticklabels(ad, fontsize=9); ax.set_ylim(-0.6, 2.7)
    ax.axvline(0.5, color='#999999', lw=1, ls=':'); ax.set_xlim(0.5, 0.8); ax.set_xlabel('AUC (birleşik, ± 1 ss)')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')))
    ax.set_title('Smear eklenince AUC: artışın kaynağı', loc='left', fontsize=10.5)
    for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(dosya); plt.close(fig)


if __name__ == '__main__':
    main()
