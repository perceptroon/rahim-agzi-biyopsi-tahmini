"""Ortak degerlendirme motoru (danismanin duzeni). Bir "yapilandirma" = varyasyon + model + dengeleme + ayar amaci
+ egitim orani + secim bicimi. Her (yapilandirma, tekrar, kat) bir kez hesaplanir ve sonuclar/kayitlar.jsonl'a yazilir;
ayni hesap tekrar istenirse kayittan okunur. Boylece butun fazlar AYNI sonuclari paylasir.

Bir dis turda sira:
  1. Bolme: sonuclar/faz1/bolmeler.csv ile ayni sabit bolmeler.
  2. Doldurma: yalnizca egitim hastalarindan ogrenilir (Kitap 6), test bu degerlerle doldurulur.
  3. Sutun secimi: suzgecler yalnizca egitim hastalariyla (Kitap 9.2.1, 9.2.4).
  4. Ayar secimi: ic 10 katli CV, Bayes optimizasyonu 30 deneme; amac 1 - (birlesik ic tahminlerin AUC'si).
     Dengeleme varsa her ic egitim katmanina ayri uygulanir; ic dogrulama katmanlari gercek hastalardir (Kitap 8.5).
  5. Esik: ic tahminlerden; duyarlilik >= %80 (danisman) ve Youden (bilgi icin).
  6. Son model egitim kismiyla egitilir, test hastalari sinanir.
"""
import json, math, os, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from skopt import gp_minimize
import ayarlar as A
from veri import hazirla, dis_bolmeler, egitim_test, tani_sutunlari
from doldurma import Doldurucu
from secim import sec, BAYRAK
from modeller import ALAN, SURUM, DENGE_SURUM, egit, skor


def ayar_seti(deneme=False):
    S = dict(N_TEKRAR=A.N_TEKRAR, K_DIS=A.K_DIS, K_IC=A.K_IC, N_DENEME=A.N_DENEME, N_BASLANGIC=A.N_BASLANGIC,
             TOHUM=A.TOHUM, HEDEF_DUYARLILIK=A.HEDEF_DUYARLILIK, KOK=os.path.join(A.SONUC, 'deneme') if deneme else A.SONUC)
    if deneme:
        S.update(N_TEKRAR=1, K_IC=3, N_DENEME=4)
    return S


def anahtar(c):
    s = SURUM.get(c['model'], 1)
    model = c['model'] if s == 1 else f"{c['model']}@{s}"          # duzeltilen modelin eski kayitlari kullanilmaz
    ds = DENGE_SURUM.get(c['denge'], 1)
    denge = c['denge'] if ds == 1 else f"{c['denge']}@{ds}"           # duzeltilen dengelemenin eski kayitlari kullanilmaz
    k = f"{c['vary']}|{model}|{denge}|{c.get('amac', 'AUC')}|{c.get('oran', 1.0)}|{c.get('secim', 'icice')}"
    k = k + '|smear' if c.get('smear') else k                     # yalnizca Faz 7b: smear sabit girdi sutunu
    return k + f"|tani:{c['tani']}" if c.get('tani') else k        # yalnizca Faz 8: tani testleri girdi (sizinti)


# ----------------------------------------------------------------------------- tek dis tur
def _ic_oof(model, p, X, y, ic, denge, tohum):
    oof = np.full(len(y), np.nan)
    for j, (a, b) in enumerate(ic):
        sc, m = egit(model, p, X[a], y[a], denge, tohum + j)
        oof[b] = skor(sc, m, X[b])
    return oof


def _amac(model, p, X, y, ic, denge, tohum, amac):
    oof = _ic_oof(model, p, X, y, ic, denge, tohum)
    if amac == 'Hata':                                    # yalnizca Faz 8 gosterimi: eski duzen (hata orani)
        return float(np.mean((oof >= 0.5) != y))
    return 1.0 - roc_auc_score(y, oof)


def duyarlilik_esigi(oof, y, hedef):
    poz = np.sort(oof[(y == 1) & ~np.isnan(oof)])[::-1]
    return float(poz[math.ceil(hedef * len(poz)) - 1])   # hedefi saglayan en yuksek esik


def youden_esigi(oof, y):
    fpr, tpr, thr = roc_curve(y, oof)
    j = int(np.argmax(tpr[1:] - fpr[1:])) + 1
    return float(thr[j])


def tabakali_alt_ornek(idx, y, oran, tohum):
    rng = np.random.default_rng(tohum); sec_ = []
    for c in (0, 1):
        ic = idx[y[idx] == c]
        sec_.append(rng.choice(ic, max(2, round(oran * len(ic))), replace=False))
    return np.sort(np.concatenate(sec_))


def gorev(g):
    c, r, k, S = g['c'], g['r'], g['k'], g['S']
    t0 = time.time()
    X, y, smear, _, _ = hazirla()
    kat = dis_bolmeler(y)
    tr, te = egitim_test(kat, r, k)
    if c.get('oran', 1.0) < 1:
        tr = tabakali_alt_ornek(tr, y, c['oran'], S['TOHUM'] + 100 * r + k)
    if c.get('secim', 'icice') == 'icice':
        D = Doldurucu().fit(X.iloc[tr]); Xd = D.transform(X)
        sutun = sec(Xd.iloc[tr], y[tr])[c['vary']]
    elif c.get('secim') == 'tum_secim':                  # yalnizca Faz 8: doldurma ic ice, SECIM butun hastalarla (sizintili)
        D = Doldurucu().fit(X.iloc[tr]); Xd = D.transform(X)
        sutun = sec(Xd, y)[c['vary']]
    else:                                                 # yalnizca Faz 8: doldurma VE secim butun hastalarla (sizintili)
        D = Doldurucu().fit(X); Xd = D.transform(X)
        sutun = sec(Xd, y)[c['vary']]
    sutun = sutun + BAYRAK
    Xm = Xd[sutun].values.astype(float)
    if c.get('smear'):                                    # yalnizca Faz 7b: smear suzgecsiz, sabit sutun (bos hucresi yok)
        Xm = np.column_stack([Xm, smear.astype(float)]); sutun = sutun + [A.SMEAR_GIRDI_SUTUN]
    if c.get('tani'):                                     # yalnizca Faz 8: tani sutunlari sabit girdi (SIZINTI gosterimi)
        ts_ = A.TANI_GRUPLARI[c['tani']]
        Xm = np.column_stack([Xm, tani_sutunlari()[ts_].values]); sutun = sutun + ts_
    Xtr, ytr = Xm[tr], y[tr]
    ts = S['TOHUM'] + 1000 * r + k
    ic = list(StratifiedKFold(S['K_IC'], shuffle=True, random_state=ts).split(Xtr, ytr))
    res = gp_minimize(lambda p: _amac(c['model'], p, Xtr, ytr, ic, c['denge'], ts, c.get('amac', 'AUC')), ALAN[c['model']],
                      n_calls=S['N_DENEME'], n_initial_points=S['N_BASLANGIC'], acq_func='EI', random_state=ts)
    p = res.x
    oof = _ic_oof(c['model'], p, Xtr, ytr, ic, c['denge'], ts)
    sc, m = egit(c['model'], p, Xtr, ytr, c['denge'], ts)
    s = skor(sc, m, Xm[te])
    return dict(anahtar=anahtar(c), r=r, k=k, sutunlar=sutun,
                ayar={d.name: (v if isinstance(v, str) else float(v)) for d, v in zip(ALAN[c['model']], p)},
                icAUC=float(roc_auc_score(ytr, oof)), esik80=duyarlilik_esigi(oof, ytr, S['HEDEF_DUYARLILIK']),
                esikYouden=youden_esigi(oof, ytr), egitimAUC=float(roc_auc_score(ytr, skor(sc, m, Xtr))),
                egitimN=int(len(tr)), egitimPoz=int(ytr.sum()), testAUC=float(roc_auc_score(y[te], s)),
                te=te.tolist(), skor=[float(v) for v in s], sure_dk=(time.time() - t0) / 60)


def guvenli_gorev(g):
    try:
        return gorev(g)
    except Exception as e:
        return dict(anahtar=anahtar(g['c']), r=g['r'], k=g['k'], hata=f'{type(e).__name__}: {e}')


# ----------------------------------------------------------------------------- calistirma (kayit + paralel)
def calistir(yapilandirmalar, S, isler=1, log=print):
    os.makedirs(S['KOK'], exist_ok=True)
    kd = os.path.join(S['KOK'], 'kayitlar.jsonl')
    K = [json.loads(l) for l in open(kd, encoding='utf-8')] if os.path.exists(kd) else []
    var = {(r['anahtar'], r['r'], r['k']) for r in K}
    bek = [dict(c=c, r=r, k=k, S=S) for c in yapilandirmalar for r in range(1, S['N_TEKRAR'] + 1)
           for k in range(1, S['K_DIS'] + 1) if (anahtar(c), r, k) not in var]
    log(f'bekleyen dis tur: {len(bek)} (kayittan okunan: {sum(1 for c in yapilandirmalar for r in K if r["anahtar"] == anahtar(c))})')
    t0 = time.time(); n = 0
    def kaydet(r):
        nonlocal n
        n += 1; K.append(r)
        with open(kd, 'a', encoding='utf-8') as f:
            f.write(json.dumps(r) + '\n')
        kalan = (time.time() - t0) / n * (len(bek) - n) / 60
        log(f"[{n}/{len(bek)}] {r['anahtar']} | tekrar {r['r']} kat {r['k']} | ic AUC {r['icAUC']:.3f} | test AUC {r['testAUC']:.3f} | kalan ~{kalan:.0f} dk")
    hd = os.path.join(S['KOK'], 'hatalar.jsonl')
    def isle(r):
        if r.get('hata'):                               # hatali tur kayda girmez; sonraki calistirmada yeniden denenir
            with open(hd, 'a', encoding='utf-8') as f:
                f.write(json.dumps(r) + '\n')
            log(f"HATA {r['anahtar']} | tekrar {r['r']} kat {r['k']} | {r['hata']}")
        else:
            kaydet(r)
    if isler > 1 and bek:
        from joblib import Parallel, delayed
        for r in Parallel(n_jobs=isler, return_as='generator_unordered')(delayed(guvenli_gorev)(g) for g in bek):
            isle(r)
    else:
        for g in bek:
            isle(guvenli_gorev(g))
    istenen = {anahtar(c) for c in yapilandirmalar}
    return [r for r in K if r['anahtar'] in istenen]


# ----------------------------------------------------------------------------- olcutler ve testler
def siniflama(y, karar):
    y = y.astype(bool); t = karar.astype(bool)
    TP = int((t & y).sum()); TN = int((~t & ~y).sum()); FP = int((t & ~y).sum()); FN = int((~t & y).sum())
    d = TP / max(TP + FN, 1); o = TN / max(TN + FP, 1)
    payda = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return dict(Duyarlilik=d, Ozgulluk=o, PPV=TP / max(TP + FP, 1), NPV=TN / max(TN + FN, 1),
                F1=2 * TP / max(2 * TP + FP + FN, 1), MCC=(TP * TN - FP * FN) / payda if payda > 0 else 0.0, GMean=math.sqrt(d * o))


def birlesik(K, ank, S, y):
    """Her tekrar icin 5 katin birlesik test tahminleri ve her hastanin kendi katinin esikleri."""
    n = len(y); out = {}
    for r in range(1, S['N_TEKRAR'] + 1):
        ks = [x for x in K if x['anahtar'] == ank and x['r'] == r]
        if len(ks) < S['K_DIS']:
            continue
        s = np.full(n, np.nan); e8 = np.full(n, np.nan); eY = np.full(n, np.nan)
        for x in ks:
            s[x['te']] = x['skor']; e8[x['te']] = x['esik80']; eY[x['te']] = x['esikYouden']
        out[r] = (s, e8, eY, ks)
    return out


def tekrar_tablosu(K, ank, S, y):
    satir = []
    for r, (s, e8, eY, ks) in birlesik(K, ank, S, y).items():
        d = dict(Tekrar=r, AUC=roc_auc_score(y, s), PRAUC=average_precision_score(y, s), Brier=float(np.mean((s - y) ** 2)))
        d.update({k: v for k, v in siniflama(y, s >= e8).items()})
        d.update({f'{k}_Youden': v for k, v in siniflama(y, s >= eY).items() if k in ('Duyarlilik', 'Ozgulluk', 'MCC')})
        d.update(AUC_KatOrtalamasi=float(np.mean([x['testAUC'] for x in ks])))   # ikincil: 5 katin ayri AUC'lerinin ortalamasi
        d.update(Egitim_AUC=np.mean([x['egitimAUC'] for x in ks]), IcDogrulama_AUC=np.mean([x['icAUC'] for x in ks]),
                 Sutun_sayisi=np.mean([len(x['sutunlar']) - len(BAYRAK) for x in ks]))
        satir.append(d)
    return pd.DataFrame(satir)


def ozet(T, olcutler):
    return {**{f'{o}_ort': T[o].mean() for o in olcutler}, **{f'{o}_ss': T[o].std(ddof=1) if len(T) > 1 else 0.0 for o in olcutler}}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); en = 0.0
    for i, j in enumerate(o):
        en = max(en, (len(p) - i) * p[j]); adj[j] = min(1.0, en)
    return adj


def eslestirilmis(Ta, Tb, olcut):
    """Ayni bolmelerde a - b farki ve Wilcoxon p (tekrar bazinda)."""
    a = Ta.set_index('Tekrar')[olcut]; b = Tb.set_index('Tekrar')[olcut]; o = a.index.intersection(b.index)
    d = a[o] - b[o]
    p = wilcoxon(a[o], b[o]).pvalue if len(o) > 1 and np.any(np.abs(d) > 1e-12) else 1.0
    return float(d.mean()), float(p), int((d > 1e-12).sum()), len(o)


def nadeau_bengio(K, ank_a, ank_b, S):
    """Nadeau-Bengio duzeltmeli t-testi (tekrarli k katli CV): 50 katin AUC farklari; egitim setlerinin
    ortusmesinden dogan bagimliligi varyansa (1/n + n_test/n_egitim) carpaniyla katar. Donus: fark, t, p, kat sayisi."""
    from scipy.stats import t as tdag
    a = {(x['r'], x['k']): x for x in K if x['anahtar'] == ank_a}
    b = {(x['r'], x['k']): x for x in K if x['anahtar'] == ank_b}
    ortak = sorted(set(a) & set(b))
    if len(ortak) < 2:
        return np.nan, np.nan, np.nan, len(ortak)
    d = np.array([a[i]['testAUC'] - b[i]['testAUC'] for i in ortak])
    oran = np.mean([len(a[i]['te']) / a[i]['egitimN'] for i in ortak])
    v = d.var(ddof=1) * (1 / len(d) + oran)
    if v <= 0:
        return float(d.mean()), np.nan, 1.0, len(d)
    t = d.mean() / np.sqrt(v)
    return float(d.mean()), float(t), float(2 * tdag.sf(abs(t), len(d) - 1)), len(d)


def bolme_kontrolu(S, y):
    """Motorun kullandigi bolmeler Faz 1'in bolmeler.csv'si ile ayni mi?"""
    f = os.path.join(A.SONUC, 'faz1', 'bolmeler.csv')
    if not os.path.exists(f):
        return False
    b = pd.read_csv(f); kat = dis_bolmeler(y)
    return all((b[f'Tekrar{r}'].values == kat[r - 1]).all() for r in range(1, A.N_TEKRAR + 1))
