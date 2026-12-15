"""Tezdeki Şekil 2.1 (PRISMA 2020 akış şeması), Şekil 2.2 (literatürdeki AUC'ler ve bu tez) ve
Şekil 3.1 (çalışma akışı) şekillerini yeniden çizer.

Kullanım:  python tez_sekilleri.py        (çıktılar bu klasöre PNG olarak yazılır)
Girdi:     ../literatur/sekil_2_2_veri.csv  (88 yayının hata grubu ve bildirdiği biyopsi AUC'si)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

BURA = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
KEN, FAZ, GRB, GRI, MAVI = '#4D4D4D', '#E8EEF8', '#9A9A9A', '#6B6B6B', '#1f5fbf'


def ok(ax, x1, y1, x2, y2, renk=KEN):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=renk, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))


# ------------------------------------------------------------------ Şekil 2.1 PRISMA 2020
def sekil_2_1():
    fig = plt.figure(figsize=(5.7, 5.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.axis('off')
    LH = 3.3

    def kutu(x, ytop, w, metin, nbold=1):
        sat = metin.split('\n'); h = 2.0 + LH * len(sat) + 1.0
        ax.add_patch(FancyBboxPatch((x, ytop - h), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc='white', ec=KEN, lw=0.9))
        yy = ytop - 2.0
        for i, s in enumerate(sat):
            ax.text(x + 1.8, yy, s, ha='left', va='top', fontsize=7.5, fontweight='bold' if i < nbold else 'normal'); yy -= LH
        return ytop - h, ytop
    X1, W1, X2, W2 = 9, 50, 63, 36.5
    A = kutu(X1, 98, W1, "Veri tabanlarından belirlenen\nkayıtlar (n = 402)\nScopus, anahtar sözcük araması\n  (n = 47 + 99)\n"
             "Scopus, veri setini tanıtan çalışmaya\n  atıf yapanlar (n = 200)\nWeb of Science, anahtar sözcük\n  araması (n = 19 + 37)", 2)
    Ar = kutu(X2, 90, W2, "Taramadan önce çıkarılan\nTekrarlanan kayıtlar (n = 121)")
    ok(ax, X1 + W1, sum(Ar) / 2, X2, sum(Ar) / 2)
    B = kutu(X1, A[0] - 6, W1, "Başlık ve özeti taranan kayıtlar\n(n = 281)", 0); ok(ax, X1 + W1 / 2, A[0], X1 + W1 / 2, B[1])
    kutu(X2, B[1] + 2, W2, "Çıkarılan kayıtlar (n = 126)\nKonu dışı (n = 121)\nDerleme, ayrı tutuldu (n = 5)")
    ok(ax, X1 + W1, sum(B) / 2, X2, sum(B) / 2)
    C = kutu(X1, B[0] - 7, W1, "Uygunluğu değerlendirilen yayınlar\n(n = 155; tam metinden ya da\nulaşılamadıysa özetten)", 0)
    ok(ax, X1 + W1 / 2, B[0], X1 + W1 / 2, C[1])
    kutu(X2, C[1] + 1.5, W2, "Çıkarılan yayınlar (n = 26)\n2017 öncesi yayın (n = 1)\nFarklı veri seti (n = 10)\nBiyopsi tahmin edilmemiş (n = 15)")
    ok(ax, X1 + W1, sum(C) / 2, X2, sum(C) / 2)
    D = kutu(X1, C[0] - 7, W1, "İncelemeye alınan yayınlar (n = 129)\nTam metinden incelenen (n = 89)\nYalnızca özetten incelenen (n = 40;\n"
             "  tam metne ulaşılamadı; 1'i sonradan\n  geri çekilmiş)")
    ok(ax, X1 + W1 / 2, C[0], X1 + W1 / 2, D[1])
    E = kutu(X1, D[0] - 5, W1, "Hata sayımına alınan (n = 88)\nTam metinden, referans çalışma dışında")
    ok(ax, X1 + W1 / 2, D[0], X1 + W1 / 2, E[1])
    for y0, y1, ad in [(A[0] - 3, 99, 'Belirleme'), (C[0] - 3.5, A[0] - 3, 'Tarama'), (E[0] - 1, C[0] - 3.5, 'Dahil etme')]:
        ax.add_patch(FancyBboxPatch((0.5, y0 + 0.4), 6.5, y1 - y0 - 0.8, boxstyle='round,pad=0,rounding_size=1', fc=FAZ, ec='none', zorder=0))
        ax.text(3.75, (y0 + y1) / 2, ad, rotation=90, ha='center', va='center', fontsize=8, fontweight='bold', color='#1f3f7a')
    ax.set_ylim(E[0] - 2, 100)
    fig.savefig(BURA / 'sekil_2_1_prisma.png'); plt.close(fig)


# ------------------------------------------------------------------ Şekil 2.2 literatür ve bu tez
def sekil_2_2():
    K = pd.read_csv(BURA.parent / 'literatur' / 'sekil_2_2_veri.csv')
    satirlar = [('iki', 'İki hata birlikte'), ('T', 'Yalnızca tanı testleri\ngirdi'), ('D', 'Yalnızca bölmeden\nönce dengeleme'),
                ('belirsiz', 'Bildirilmemiş,\nhata görülmedi'), ('yok', 'İki hata da yok')]
    oz = K.groupby('grup').agg(n=('AUC', 'size'), k=('AUC', 'count'))
    tr = lambda x: f'{x:.1f}'.replace('.', ',')
    fig, ax = plt.subplots(figsize=(5.55, 3.3)); rng = np.random.default_rng(7)
    ypos = {g: len(satirlar) - 1 - i for i, (g, _) in enumerate(satirlar)}
    for g, _ in satirlar:
        v = K[(K.grup == g) & K.AUC.notna()].AUC.values
        ax.scatter(v, ypos[g] + 0.12 + rng.uniform(-0.09, 0.09, len(v)), s=16, facecolor=GRI, edgecolor='white', linewidth=0.4, alpha=0.85, zorder=3)
        if len(v) >= 3:
            m = np.median(v); ax.plot([m, m], [ypos[g] - 0.02, ypos[g] + 0.26], color='black', lw=1.4, zorder=4)
    # Moldovan (2020): yalnızca "dört hedefte 0,70'in altında"
    ax.scatter([0.70], [ypos['yok'] + 0.12], marker='<', s=26, facecolor='white', edgecolor=GRI, linewidth=1, zorder=3)
    for g, v, lo, hi, lab in [('yok', 0.613, 0.54, 0.69, 'Bu tez, sızıntısız: 0,613'), ('T', 0.922, None, None, 'Bu tez, aynı hatayla: 0,922'),
                              ('D', 0.972, None, None, 'Bu tez, aynı hatayla: 0,972')]:
        yy = ypos[g] - 0.2
        if lo is not None: ax.plot([lo, hi], [yy, yy], color=MAVI, lw=1.6, zorder=4)
        ax.scatter([v], [yy], marker='D', s=30, color=MAVI, zorder=5)
        if g != 'yok':
            ax.annotate(lab, (v, yy), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=7, color=MAVI)
        else:
            ax.annotate(lab, (hi, yy), xytext=(5, 0), textcoords='offset points', ha='left', va='center', fontsize=7, color=MAVI)
    ax.axvline(0.5, color='#BBBBBB', lw=0.8, ls=':', zorder=1)
    ax.set_yticks([ypos[g] for g, _ in satirlar])
    ax.set_yticklabels([f"{lab} ({int(oz.loc[g, 'k'])}/{int(oz.loc[g, 'n'])})" for g, lab in satirlar], fontsize=7)
    ax.set_xlim(0.48, 1.02); ax.set_ylim(-0.55, len(satirlar) - 0.45)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_xticklabels([tr(x) for x in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    ax.set_xlabel('Biyopsi için AUC (0,5 = tesadüf)')
    h = [Line2D([], [], marker='o', ls='', color=GRI, markersize=4.5, label='Literatürde bildirilen AUC'),
         Line2D([], [], marker='|', ls='', color='black', markersize=8, markeredgewidth=1.4, label='Literatür ortancası (en az 3 değer)'),
         Line2D([], [], marker='<', ls='', markerfacecolor='white', markeredgecolor=GRI, markersize=5, label='Yalnızca "< 0,70" bildirilmiş'),
         Line2D([], [], marker='D', ls='-', color=MAVI, markersize=4.5, label='Bu tezde aynı veride ölçülen (%95 GA)')]
    ax.legend(handles=h, loc='upper left', fontsize=7, handletextpad=0.4, borderaxespad=0.2)
    fig.savefig(BURA / 'sekil_2_2_literatur_auc.png'); plt.close(fig)


# ------------------------------------------------------------------ Şekil 3.1 çalışma akışı
def sekil_3_1():
    fig = plt.figure(figsize=(5.7, 5.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.axis('off')
    LH2, G = 3.2, 2.4

    def adim(x, ytop, w, bas, satir, fc='white', ec=GRB, ls='-', lw=0.9):
        h = 5.6 + LH2 * len(satir) + 1.0
        ax.add_patch(FancyBboxPatch((x, ytop - h), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=fc, ec=ec, lw=lw, ls=ls))
        ax.text(x + 1.6, ytop - 1.6, bas, ha='left', va='top', fontsize=8, fontweight='bold')
        yy = ytop - 5.6
        for s in satir:
            ax.text(x + 1.6, yy, s, ha='left', va='top', fontsize=7); yy -= LH2
        return ytop - h

    L1 = [('1 · Veri hazırlama', ['856 kadın, 55 biyopsi pozitif', 'Tanı testleri girdi değil', 'Doldurma her turda yalnızca eğitimle'], {}),
          ('2 · Sütun setleri', ['Filtreler başarıyı artırmadı', 'V4 kaldı: en iyi setten anlamlı', 'biçimde kötü değil'], {}),
          ('3 · Modeller', ['Modeller arasında üstünlük gösterilemedi', 'GAM kaldı: en iyi modelden anlamlı', 'biçimde kötü değil'], {}),
          ('4 · Sınıf dengeleme', ["Beş yöntemin hiçbiri AUC'yi artırmadı", 'Nihai model dengelemesiz'], {})]
    R1 = [('5 · Nihai model', ['AUC 0,613 (%95 GA 0,54–0,69)', 'Olasılıklar risk yüzdesi olarak', 'kullanılamaz'], {}),
          ('6 · Öğrenme eğrisi', ['Daha fazla hasta işareti var', 'Tavan belirsiz; Riley: en az 26.836 kadın'], {}),
          ('7 · Smear analizi', ['Smear-negatiflerde katkı var (p = 0,012)', "En riskli %10'da biyopsi pozitif", 'oranı 2,2 kat'],
           dict(fc='#E3ECF9', ec=MAVI, lw=1.4)),
          ("7b · Smear'li model (keşifsel)", ["AUC 0,675; artışın çoğu smear'den", 'Risk faktörlerinin katkısı +0,028;', 'GA sıfırı içeriyor'],
           dict(ls=(0, (3, 2)))),
          ('8 · Yöntemsel hatalar', ['Bölmeden önce dengeleme 0,97', 'Tanı testleri girdi 0,92', 'Tüm veriyle seçim 0,637; GA sıfırı içeriyor'], {})]

    def kolon(liste, x, w):
        y = 94; kut = []
        for i, (b, s, kw) in enumerate(liste):
            yb = adim(x, y, w, b, s, **kw); kut.append((y, yb))
            if i < len(liste) - 1: ok(ax, x + w / 2, yb, x + w / 2, yb - G, GRB)
            y = yb - G
        return kut
    xl, wl, xr, wr = 3, 44, 53, 44
    kl, kr = kolon(L1, xl, wl), kolon(R1, xr, wr)
    altl, altr = kl[-1][1] - 2, kr[-1][1] - 2
    ax.add_patch(FancyBboxPatch((1, altl), 48, 99.5 - altl, boxstyle='round,pad=0,rounding_size=1.2', fc='none', ec='#DDDDDD', lw=0.9, zorder=0))
    ax.add_patch(FancyBboxPatch((51, altr), 48, 99.5 - altr, boxstyle='round,pad=0,rounding_size=1.2', fc='none', ec='#DDDDDD', lw=0.9, zorder=0))
    ax.text(3, 98.4, 'Kararlar: model neyle kurulacak?', fontsize=8, fontweight='bold', color='#444444', va='top')
    ax.text(53, 98.4, 'Sorular: ne işe yarar, sınırı nerede?', fontsize=8, fontweight='bold', color='#444444', va='top')
    y4, y5 = sum(kl[3]) / 2, sum(kr[0]) / 2
    ax.plot([xl + wl, 50], [y4, y4], color=GRB, lw=0.9); ax.plot([50, 50], [y4, y5], color=GRB, lw=0.9)
    ok(ax, 50, y5, xr, y5, GRB)
    ax.set_ylim(min(altl, altr) - 0.5, 100)
    fig.savefig(BURA / 'sekil_3_1_akis.png'); plt.close(fig)


if __name__ == '__main__':
    sekil_2_1(); sekil_2_2(); sekil_3_1()
    print('Şekiller yazıldı:', BURA)
