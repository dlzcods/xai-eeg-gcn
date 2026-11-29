"""Gambar 4.24 v15 dipecah jadi dua gambar (berbasis partisipan dan intra-subject), 4 kepala per gambar.
Pakai: python bab4_v16_pasangan.py <ekspor_A> <ekspor_B> <keluaran>
Hanya membaca class_pair_frequency.csv. Skala warna sama di kedua gambar."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.collections import LineCollection
from matplotlib import cm, colors

A, B, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
SCHEMES = [('berbasis_partisipan', A), ('intra_subject', B)]
CID = {'active': 'Aktif', 'reflective': 'Reflektif', 'verbal': 'Verbal', 'visual': 'Visual'}
order = ['active', 'reflective', 'verbal', 'visual']
POS = {'Fp1': (-0.3, 0.74), 'Fp2': (0.3, 0.74), 'F3': (-0.42, 0.36), 'F4': (0.42, 0.36),
       'C3': (-0.62, 0.0), 'C4': (0.62, 0.0), 'O1': (-0.3, -0.74), 'O2': (0.3, -0.74)}
W = 15 / 2.54; LAB = 8.6
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans'})
koma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
f3 = lambda v: f'{v:.3f}'.replace('.', ',')


def head(ax):
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, lw=1.0, color='0.3')); ax.plot([-0.1, 0, 0.1], [0.99, 1.1, 0.99], color='0.3', lw=1.0)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.15, 1.2); ax.set_aspect('equal'); ax.axis('off')


def edge_path(a, b, n=30):
    p, q = np.array(POS[a]), np.array(POS[b]); d = q - p; L = np.linalg.norm(d); perp = np.array([-d[1], d[0]]) / L; hit = None
    for kk, r in POS.items():
        if kk in (a, b): continue
        t = np.clip(np.dot(np.array(r) - p, d) / L**2, 0, 1)
        if np.linalg.norm(p + t * d - r) < 0.17: hit = np.array(r); break
    if hit is None: return [tuple(p), tuple(q)]
    side = -np.sign(np.dot(hit - (p + q) / 2, perp)) or 1.0; ctrl = (p + q) / 2 + side * perp * 0.45 * L * 0.5
    t = np.linspace(0, 1, n)[:, None]; return [tuple(x) for x in (1 - t)**2 * p + 2 * (1 - t) * t * ctrl + t**2 * q]


def draw_edges(ax, pv, norm, cmap, wmin=0.8, wmax=4.5):
    segs, cols, ws = [], [], []
    for pair, v in sorted(pv, key=lambda t: t[1]):
        a, b = pair.split('-'); segs.append(edge_path(a, b)); cols.append(cmap(norm(v))); ws.append(wmin + (wmax - wmin) * norm(v))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=ws, zorder=2, capstyle='round'))
    for n, (x, y) in POS.items():
        ax.add_patch(plt.Circle((x, y), 0.15, color='white', ec='0.2', lw=0.8, zorder=3)); ax.text(x, y, n, ha='center', va='center', fontsize=6.3, zorder=4)


fr = {s: pd.read_csv(E / '06_xai' / 'class_pair_frequency.csv') for s, E in SCHEMES}; kk = 7
allv = pd.concat([x[x['rank'] <= kk] for x in fr.values()]).frequency
norm = colors.Normalize(min(allv.min(), kk / 28), allv.max()); cmap = plt.get_cmap('magma_r')
S = {}
for sname, _ in SCHEMES:
    x = fr[sname]; fig, axs = plt.subplots(1, 4, figsize=(W, 3.5)); S[sname] = {}
    for ax, cls, l in zip(axs, order, 'abcd'):
        s_ = x[(x['class'] == cls) & (x['rank'] <= kk)].sort_values('rank'); head(ax)
        draw_edges(ax, zip(s_.pair, s_.frequency), norm, cmap)
        ax.annotate(f'({l}) {CID[cls]}', (0.5, 0), xycoords='axes fraction', xytext=(0, -2), textcoords='offset points', ha='center', va='top', fontsize=LAB)
        for i, (p, v) in enumerate(zip(s_.pair, s_.frequency)):
            yo = -(22 + i * 9.0)
            ax.annotate(p.replace('-', '–'), (0.1, 0), xycoords='axes fraction', xytext=(0, yo), textcoords='offset points', ha='left', va='top', fontsize=6.6)
            ax.annotate(f3(v), (0.9, 0), xycoords='axes fraction', xytext=(0, yo), textcoords='offset points', ha='right', va='top', fontsize=6.6)
        S[sname][cls] = s_[['pair', 'frequency']].values.tolist()
    fig.subplots_adjust(wspace=0.08, bottom=0.42)
    cax = fig.add_axes([0.25, 0.10, 0.5, 0.025])
    cb = fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal')
    cb.set_label(f'Frekuensi masuk {kk} pasangan teratas (pilihan acak = 0,25)', fontsize=7); cb.ax.xaxis.set_major_formatter(koma); cb.ax.tick_params(labelsize=6.5)
    fig.savefig(OUT / f'g4_pasangan_teratas_{sname}.png', dpi=300, bbox_inches='tight', pad_inches=0.03, facecolor='white'); plt.close(fig)
S['norm'] = [float(norm.vmin), float(norm.vmax)]
json.dump(S, open(OUT / 'angka_pasangan_v16.json', 'w'), indent=1); print('ok')
