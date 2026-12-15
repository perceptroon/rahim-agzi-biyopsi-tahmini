"""Riley ve ark. ikili sonuc icin en kucuk orneklem hesabi.

Riley RD ve ark. Calculating the sample size required for developing a clinical prediction model. BMJ 2020;368:m441.
Riley RD ve ark. Minimum sample size for developing a multivariable prediction model: Part II - binary and
  time-to-event outcomes. Stat Med 2019;38:1276-1296.
Riley RD, Van Calster B, Collins GS. A note on estimating the Cox-Snell R2 from a reported C statistic (AUROC) to
  inform sample size calculations for developing a prediction model with a binary outcome. Stat Med 2021;40:859-864.

Uc olcut, en buyugu gerekir:
  1) Beklenen kuculme (shrinkage) en az S = 0,9:          n = P / ((S - 1) ln(1 - R2cs / S))
  2) Gorunur ve duzeltilmis Nagelkerke R2 farki <= 0,05:  S2 = R2cs / (R2cs + 0,05 max R2cs), ayni formul
  3) Genel riskin +-0,05 hassasiyetle tahmini:            n = (1,96 / 0,05)^2 phi (1 - phi)
"""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def max_r2cs(phi):
    lnL0_n = phi * math.log(phi) + (1 - phi) * math.log(1 - phi)
    return 1 - math.exp(2 * lnL0_n)


def _n_kuculme(P, r2, S):
    return P / ((S - 1) * math.log(1 - r2 / S))


def orneklem(P, phi, r2cs, S=0.9, delta=0.05, hassasiyet=0.05):
    n1 = _n_kuculme(P, r2cs, S)
    S2 = r2cs / (r2cs + delta * max_r2cs(phi))
    n2 = _n_kuculme(P, r2cs, S2)
    n3 = (1.96 / hassasiyet) ** 2 * phi * (1 - phi)
    n = math.ceil(max(n1, n2, n3))
    return dict(Olcut1_kuculme=math.ceil(n1), Olcut2_iyimserlik=math.ceil(n2), Olcut3_genel_risk=math.ceil(n3),
                Gereken_hasta=n, Gereken_olay=math.ceil(n * phi), Degisken_basina_olay=n * phi / P, S2=S2)


def beklenen_kuculme(P, n, r2cs):
    """Verilen n icin olcut 1 formulunu S icin cozer: bu orneklemde beklenen kuculme faktoru."""
    f = lambda S: _n_kuculme(P, r2cs, S) - n
    try:
        return brentq(f, r2cs + 1e-9, 1 - 1e-9)
    except ValueError:
        return float('nan')


def c_den_r2cs(C, phi, N=1_000_000, tohum=1):
    """C istatistiginden Cox-Snell R2 (Riley, Van Calster, Collins 2021): olaylarda dogrusal yordayici N(mu,1),
    olay olmayanlarda N(0,1), mu = sqrt(2) * Phi^-1(C); lojistik regresyonun olabilirlik orani -> R2cs.
    Donus: R2cs ve benzetilen verinin AUC'si (kendi kendine kontrol icin)."""
    rng = np.random.default_rng(tohum)
    n1 = int(round(N * phi)); n0 = N - n1
    mu = math.sqrt(2) * norm.ppf(C)
    x = np.concatenate([rng.normal(mu, 1, n1), rng.normal(0, 1, n0)])
    y = np.concatenate([np.ones(n1), np.zeros(n0)])
    a, b = math.log(phi / (1 - phi)), 0.0                         # Newton-Raphson ile tek degiskenli lojistik regresyon
    for _ in range(50):
        p = 1 / (1 + np.exp(-(a + b * x)))
        g = np.array([np.sum(y - p), np.sum((y - p) * x)])
        w = p * (1 - p)
        H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
        d = np.linalg.solve(H, g); a, b = a + d[0], b + d[1]
        if np.abs(d).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-(a + b * x)))
    lnL = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    lnL0 = n1 * math.log(phi) + n0 * math.log(1 - phi)
    r2 = 1 - math.exp(-2 * (lnL - lnL0) / N)
    from sklearn.metrics import roc_auc_score
    i = rng.choice(N, 200_000, replace=False)
    return r2, float(roc_auc_score(y[i], x[i]))
