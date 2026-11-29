"""Gambar Bab II–IV yang memakai label panel (a), (b), ... dengan ukuran label seragam.
Ukuran label pada halaman disamakan dengan label Gambar 2.1 (HMT-S), yaitu sekitar 8,6 pt.
Pakai: python bab4_label.py <ekspor_A> <ekspor_B> <ekspor_v5> <keluaran>"""
import sys, json, io
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from scipy.signal import hilbert
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.collections import LineCollection
from matplotlib import cm, colors
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon
import matplotlib.colors as mc
from PIL import Image

A, B, V5, OUT = map(Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
TARGET_PT = 8.6
DPI = 200
SCHEMES = [('Berbasis partisipan', A), ('Intra-subject', B)]
TASKS = {'AR': 'Aktif–reflektif', 'VV': 'Verbal–visual'}
CLS = {'AR': ['active', 'reflective'], 'VV': ['verbal', 'visual']}
CID = {'active': 'Aktif', 'reflective': 'Reflektif', 'verbal': 'Verbal', 'visual': 'Visual'}
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'O1', 'O2']
order = ['active', 'reflective', 'verbal', 'visual']
C1, C2 = '#3A78B5', '#E69F00'
POS = {'Fp1': (-0.3, 0.74), 'Fp2': (0.3, 0.74), 'F3': (-0.42, 0.36), 'F4': (0.42, 0.36),
       'C3': (-0.62, 0.0), 'C4': (0.62, 0.0), 'O1': (-0.3, -0.74), 'O2': (0.3, -0.74)}
plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
koma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
f2 = lambda v, n=2: f'{v:.{n}f}'.replace('.', ',')


def labels_below(fig, items, fs, pad_pt=5):
    """items: list (ax, teks). Label diletakkan di bawah batas bawah ax (termasuk label sumbu), di tengah ax."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); low = 1
    for ax, t in items:
        bb = ax.get_tightbbox(r).transformed(inv); pos = ax.get_position()
        y = bb.y0 - pad_pt / 72 / fig.get_figheight()
        fig.text((pos.x0 + pos.x1) / 2, y, t, ha='center', va='top', fontsize=fs, linespacing=1.15)
        low = min(low, y - fs * 1.25 * (t.count('\n') + 1) / 72 / fig.get_figheight())
    return low


def render(name, build, disp_cm):
    """Dua kali gambar: hitung lebar akhir, lalu atur ukuran label agar sama dengan TARGET_PT di halaman."""
    fs = 12.0
    for _ in range(3):
        fig = build(fs); buf = io.BytesIO(); fig.savefig(buf, dpi=DPI, bbox_inches='tight', facecolor='white'); plt.close(fig)
        w = Image.open(buf).size[0]; disp_in = disp_cm / 2.54
        new = TARGET_PT * (w / DPI) / disp_in
        if abs(new - fs) < 0.15: break
        fs = new
    (OUT / f'{name}.png').write_bytes(buf.getvalue()); print('ok', name, f'label {fs:.1f} pt-mpl, lebar {w}px, tampil {disp_cm} cm')


# ---------- Gambar 2.2
def g22(fs):
    d = np.load(V5 / '02_preprocessing_and_graphs' / 'example_segment.npz')
    raw = d['raw'].astype(float); flt = d['filtered'].astype(float); fsamp = float(d['fs']); ch = list(d['channel_names'])
    t = np.arange(raw.shape[1]) / fsamp; Cc = plt.cm.tab10(np.arange(8))
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, sig in [(axs[0], raw - raw.mean(1, keepdims=True)), (axs[1], flt)]:
        for i in range(8):
            sd = sig[i].std() or 1; ax.plot(t, sig[i] / (6 * sd) - i, color=Cc[i], lw=0.7)
        ax.set_yticks(-np.arange(8)); ax.set_yticklabels(ch); ax.set_ylim(-7.8, 0.8)
        ax.set_xlim(0, 5); ax.set_xlabel('Waktu (detik)'); ax.xaxis.set_major_formatter(koma)
        for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    labels_below(fig, [(axs[0], '(a) Sinyal sebelum filter'), (axs[1], '(b) Sinyal setelah filter 8–30 Hz')], fs)
    return fig


# ---------- Gambar 2.3
def g23(fs):
    L = ['Ch1', 'Ch2', 'Ch3', 'Ch4']
    P = np.array([[0, .80, .30, .55], [.80, 0, .45, .15], [.30, .45, 0, .85], [.55, .15, .85, 0]]); S = P.sum(1)
    norm = colors.Normalize(0, 1); cmap = plt.get_cmap('viridis')
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={'width_ratios': [1, 1.15]})
    Pm = np.ma.masked_where(np.eye(4, dtype=bool), P); cm2 = cmap.copy(); cm2.set_bad('#e2e8f0')
    im = a.imshow(Pm, cmap=cm2, norm=norm)
    for i in range(4):
        for j in range(4):
            a.text(j, i, '–' if i == j else f2(P[i, j]), ha='center', va='center', color='#4a5568' if i == j else ('white' if P[i, j] < 0.6 else 'black'), fontsize=11)
    a.set_xticks(range(4)); a.set_xticklabels(L); a.set_yticks(range(4)); a.set_yticklabels(L)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04); cb.set_label('PLV'); cb.ax.yaxis.set_major_formatter(koma)
    pos = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (0, 0)}
    for i in range(4):
        for j in range(i + 1, 4):
            (x1, y1), (x2, y2) = pos[i], pos[j]
            b.plot([x1, x2], [y1, y2], color=cmap(norm(P[i, j])), lw=1 + 9 * P[i, j], zorder=1, solid_capstyle='round')
            tt = 0.28 if (i, j) in [(0, 2), (1, 3)] else 0.5
            b.text(x1 + tt * (x2 - x1), y1 + tt * (y2 - y1), f2(P[i, j]), ha='center', va='center', fontsize=9, bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none'), zorder=3)
    for i, (x, y) in pos.items():
        rr = 0.09 + 0.05 * S[i]
        b.add_patch(plt.Circle((x, y), rr, fc='#fde9c9', ec='#2d3748', lw=1.4, zorder=2))
        b.text(x, y + 0.02, L[i], ha='center', va='center', fontweight='bold', zorder=4)
        b.text(x, y - (rr + 0.12) if y == 0 else y + rr + 0.1, f's = {f2(S[i])}', ha='center', va='center', fontsize=9, color='#2d3748')
    b.set_xlim(-0.45, 1.45); b.set_ylim(-0.5, 1.5); b.set_aspect('equal'); b.axis('off')
    fig.tight_layout(); fig.canvas.draw()
    # label pada ketinggian yang sama
    r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    y = min(a.get_tightbbox(r).transformed(inv).y0, b.get_position().y0) - 5 / 72 / fig.get_figheight()
    for ax, t in [(a, '(a) Matriks PLV'), (b, '(b) Graf berbobot')]:
        p = ax.get_position(); fig.text((p.x0 + p.x1) / 2, y, t, ha='center', va='top', fontsize=fs)
    return fig


# ---------- Gambar 3.4
def shade(c, f):
    r, g, b = mc.to_rgb(c)
    return (r * f, g * f, b * f) if f < 1 else (r + (1 - r) * (f - 1), g + (1 - g) * (f - 1), b + (1 - b) * (f - 1))


def cube(ax, x, y, w, h, color, d=0.16):
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True, fc=shade(color, 1.45), ec='white', lw=0.6, zorder=2))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True, fc=shade(color, 0.72), ec='white', lw=0.6, zorder=2))
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, fc=color, ec='white', lw=0.6, zorder=3))


def box(ax, x, y, w, h, color, shadow=0):
    for s in range(shadow, 0, -1):
        ax.add_patch(FancyBboxPatch((x + 0.06 * s, y + 0.06 * s), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=color, ec='white', lw=0.8, alpha=0.45, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=color, ec='white', lw=1.2, zorder=2))


def g34(fs):
    Cc = {'test': '#E69F00', 'val': '#2BA36B', 'train': '#3A78B5'}
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={'width_ratios': [1.55, 1]})
    plt.rcParams.update({'font.size': 9})
    K, Wd, Ht, GAP = 7, 0.6, 0.58, 0.55
    for k in range(K):
        y = K - 1 - k; axa.text(-0.25, y + Ht / 2, f'Fold {k + 1}', ha='right', va='center', fontsize=9)
        for side in range(2):
            for j in range(7):
                x = side * (7 * (Wd + 0.1) + GAP) + j * (Wd + 0.1)
                cube(axa, x, y, Wd, Ht, Cc['test' if j == k else ('val' if j == (k + 1) % K else 'train')])
    for side, lb in enumerate(['Kelas pertama', 'Kelas kedua']):
        x0 = side * (7 * (Wd + 0.1) + GAP)
        axa.text(x0 + 3.5 * (Wd + 0.1) - 0.04, K + 0.25, lb, ha='center', va='bottom', fontweight='bold', fontsize=9)
        for j in range(7): axa.text(x0 + j * (Wd + 0.1) + Wd / 2, -0.25, f'P{side * 7 + j + 1}', ha='center', va='top', fontsize=8)
    axa.set_xlim(-1.2, 2 * 7 * (Wd + 0.1) + GAP + 0.3); axa.set_ylim(-0.8, K + 0.8); axa.set_aspect('equal'); axa.axis('off')
    NB, BW, BH = 6, 1.0, 0.62; t = np.linspace(0, 1, 60)
    for k in range(NB):
        y = NB - 1 - k; axb.text(-0.25, y + BH / 2, f'Fold {k + 1}', ha='right', va='center', fontsize=9)
        for b_ in range(NB):
            x = b_ * (BW + 0.12); box(axb, x, y, BW, BH, Cc['test' if b_ == k else ('val' if b_ == (k + 1) % NB else 'train')], shadow=2)
            rng = np.random.default_rng(10 * k + b_); sig = 0.5 * np.sin(2 * np.pi * (5 + b_) * t) + 0.35 * rng.standard_normal(60)
            axb.plot(x + 0.08 + t * (BW - 0.16), y + BH / 2 + sig * 0.09, color='white', lw=0.8, zorder=3)
    for b_ in range(NB): axb.text(b_ * (BW + 0.12) + BW / 2, -0.25, f'Blok {b_ + 1}', ha='center', va='top', fontsize=8)
    axb.text(3 * (BW + 0.12) - 0.06, NB + 0.25, 'Setiap partisipan (14 orang)', ha='center', va='bottom', fontweight='bold', fontsize=9)
    axb.set_xlim(-1.2, NB * (BW + 0.12) + 0.3); axb.set_ylim(-0.8, NB + 1.6); axb.set_aspect('equal'); axb.axis('off')
    fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.2, wspace=0.08)
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    y = min(axa.get_tightbbox(r).transformed(inv).y0, axb.get_tightbbox(r).transformed(inv).y0) - 3 / 72 / fig.get_figheight()
    for ax, tx in [(axa, '(a) Validasi berbasis partisipan'), (axb, '(b) Pembagian intra-subject')]:
        p = ax.get_position(); fig.text((p.x0 + p.x1) / 2, y, tx, ha='center', va='top', fontsize=fs)
    yl = y - fs * 1.6 / 72 / fig.get_figheight()
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=Cc['train']), Rectangle((0, 0), 1, 1, fc=Cc['val']), Rectangle((0, 0), 1, 1, fc=Cc['test'])],
               labels=['Data training', 'Data validasi', 'Data test'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, yl), fontsize=9.5)
    return fig


# ---------- Bab IV
z = np.load(A / '02_preprocessing_and_graphs' / 'example_segment.npz', allow_pickle=True); flt = z['filtered'].astype(float)


def g_fase(fs):
    ph = np.angle(hilbert(flt, axis=1)); P = np.abs(np.exp(1j * (ph[:, None, :] - ph[None, :, :])).mean(-1)); np.fill_diagonal(P, 0)
    iu = list(combinations(range(8), 2)); vals = np.array([P[i, j] for i, j in iu]); hi = iu[int(np.argmax(vals))]; lo = iu[int(np.argmin(vals))]
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.0)); items = []
    for ax, (i, j), l in [(axs[0], hi, 'a'), (axs[1], lo, 'b')]:
        v = np.exp(1j * (ph[i] - ph[j])); m = v.mean()
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='0.6', lw=1)); sub = v[::5]
        ax.scatter(sub.real, sub.imag, s=6, color=C1, alpha=0.35, zorder=2)
        ax.annotate('', xy=(m.real, m.imag), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='#C0504D', lw=2.2), zorder=3)
        ax.axhline(0, color='0.85', lw=0.6); ax.axvline(0, color='0.85', lw=0.6)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect('equal'); ax.axis('off')
        items.append((ax, f'({l}) {CH[i]}–{CH[j]}, PLV = {f2(abs(m))}'))
    fig.tight_layout(); labels_below(fig, items, fs, pad_pt=2); return fig


def head(ax):
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, lw=1.2, color='0.3')); ax.plot([-0.1, 0, 0.1], [0.99, 1.1, 0.99], color='0.3', lw=1.2)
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


def draw_edges(ax, pv, norm, cmap, wmin=0.6, wmax=5.0):
    segs, cols, ws = [], [], []
    for pair, v in sorted(pv, key=lambda t: t[1]):
        a, b = pair.split('-'); segs.append(edge_path(a, b)); cols.append(cmap(norm(v))); ws.append(wmin + (wmax - wmin) * norm(v))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=ws, zorder=2, capstyle='round'))
    for n, (x, y) in POS.items():
        ax.add_patch(plt.Circle((x, y), 0.13, color='white', ec='0.2', lw=1, zorder=3)); ax.text(x, y, n, ha='center', va='center', fontsize=7, zorder=4)


def g_plv(fs):
    d = pd.read_csv(A / '02_preprocessing_and_graphs' / 'plv_class_mean.csv')
    norm = colors.Normalize(d.plv_mean.min(), d.plv_mean.max()); cmap = plt.get_cmap('viridis')
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.4)); items = []
    for ax, cls, l in zip(axs, order, 'abcd'):
        s = d[d['class'] == cls]; head(ax); draw_edges(ax, zip(s.pair, s.plv_mean), norm, cmap)
        items.append((ax, f'({l}) {CID[cls]}\nrata-rata {f2(s.plv_mean.mean())}'))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.25, wspace=0.05)
    low = labels_below(fig, items, fs, pad_pt=2)
    cax = fig.add_axes([0.3, low - 0.09, 0.4, 0.04]); cb = fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal')
    cb.set_label('Rata-rata PLV'); cb.ax.xaxis.set_major_formatter(koma); return fig


def g_loss(E):
    def build(fs):
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True); pal = plt.get_cmap('tab10'); nmax = 0
        for ax, (task, title) in zip(axs, TASKS.items()):
            folds = sorted((E / '04_training' / task).glob('fold_*'), key=lambda p: int(p.name.split('_')[1])); nmax = max(nmax, len(folds))
            for i, fdir in enumerate(folds):
                h = pd.read_csv(fdir / 'history.csv'); sel = json.loads((fdir / 'selected_epoch.json').read_text())['epoch']
                ax.plot(h.epoch, h.train_loss, color='0.78', lw=0.7, zorder=1); ax.plot(h.epoch, h.val_loss, color=pal(i), lw=1.2, zorder=2)
                v = h.loc[h.epoch == sel, 'val_loss']
                if len(v): ax.plot(sel, v.iloc[0], 'o', ms=5.5, mfc='white', mec=pal(i), mew=1.5, zorder=3)
            ax.axhline(np.log(2), ls='--', lw=0.9, color='0.3'); ax.text(ax.get_xlim()[1], np.log(2), ' ln 2', va='center', fontsize=8, color='0.3')
            ax.set_xlabel('Epoch'); ax.yaxis.set_major_formatter(koma)
        axs[0].set_ylabel('Loss'); fig.subplots_adjust(left=0.07, right=0.96, top=0.97, bottom=0.2, wspace=0.08)
        low = labels_below(fig, [(axs[0], '(a) Aktif–reflektif'), (axs[1], '(b) Verbal–visual')], fs)
        hs = [plt.Line2D([], [], color=pal(i), lw=1.6) for i in range(nmax)] + [plt.Line2D([], [], color='0.78', lw=1.2),
              plt.Line2D([], [], ls='', marker='o', mfc='white', mec='0.3', mew=1.4), plt.Line2D([], [], ls='--', color='0.3', lw=0.9)]
        ls = [f'validasi fold {i + 1}' for i in range(nmax)] + ['loss training', 'epoch terpilih', 'ln 2']
        fig.legend(hs, ls, loc='upper center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, low - 0.01)); return fig
    return build


def g_conf(fs):
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 7.0)); items = []; li = iter('abcd')
    for r, (sname, E) in enumerate(SCHEMES):
        for c, task in enumerate(TASKS):
            ax = axs[r, c]; pr_ = pd.read_csv(E / '05_evaluation' / f'participant_predictions_{task}.csv'); M = np.zeros((2, 2), int)
            for _, rr in pr_.iterrows(): M[int(rr.y_true), int(rr.pred)] += 1
            ax.imshow(M, cmap='Blues', vmin=0, vmax=7)
            for a_ in range(2):
                for b_ in range(2): ax.text(b_, a_, str(M[a_, b_]), ha='center', va='center', fontsize=14, color='white' if M[a_, b_] >= 4 else '0.1')
            cn = [CID[x] for x in CLS[task]]; ax.set_xticks([0, 1]); ax.set_xticklabels(cn); ax.set_yticks([0, 1]); ax.set_yticklabels(cn, rotation=90, va='center')
            ax.set_xlabel('Prediksi'); ax.set_ylabel('Sebenarnya'); items.append((ax, f'({next(li)}) {sname}, {task}'))
    fig.subplots_adjust(hspace=0.55, wspace=0.35); labels_below(fig, items, fs); return fig


def g_prob(fs):
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.8)); items = []; li = iter('abcd')
    for r, (sname, E) in enumerate(SCHEMES):
        for c, task in enumerate(TASKS):
            ax = axs[r, c]; p = pd.read_csv(E / '05_evaluation' / f'participant_predictions_{task}.csv').sort_values(['y_true', 'participant']).reset_index(drop=True)
            corr = p.correct.astype(str).str.lower() == 'true'
            ax.axhspan(0.45, 0.55, color='0.93', zorder=0); ax.bar(range(len(p)), p.prob_1, color=[C1 if y == 0 else C2 for y in p.y_true], zorder=2)
            ax.axhline(0.5, ls='--', color='0.3', lw=0.9, zorder=3)
            for i, rr in p.iterrows():
                if not corr[i]: ax.text(i, rr.prob_1 + 0.015, f'× {f2(rr.prob_1, 3)}', ha='center', va='bottom', fontsize=6.5, rotation=90)
            ax.set_xticks(range(len(p))); ax.set_xticklabels(p.participant, rotation=90, fontsize=7); ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(koma)
            if c == 0: ax.set_ylabel('Probabilitas kelas kedua')
            items.append((ax, f'({next(li)}) {sname}, {task}'))
    fig.subplots_adjust(hspace=0.75, bottom=0.2); low = labels_below(fig, items, fs)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=C1), Rectangle((0, 0), 1, 1, color=C2), Rectangle((0, 0), 1, 1, color='0.93'), plt.Line2D([], [], ls='--', color='0.3')],
               labels=['Kelas pertama (aktif atau verbal)', 'Kelas kedua (reflektif atau visual)', 'Rentang 0,45–0,55', 'Ambang 0,5'],
               loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, low - 0.005)); return fig


def g_fid(fs):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4)); items = []; li = iter('abcd')
    for r, (sname, E) in enumerate(SCHEMES):
        q = pd.read_csv(E / '06_xai' / 'quality_per_participant.csv')
        for c, task in enumerate(TASKS):
            ax = axs[r, c]; dd = q[q.task == task].sort_values(['class', 'participant']).reset_index(drop=True); y = np.arange(len(dd))
            ax.axvspan(min(dd.random_fidelity_plus.min(), dd.fidelity_plus.min(), 0) - 0.005, 0.005, color='0.93', zorder=0)
            ax.hlines(y, dd.random_fidelity_plus, dd.fidelity_plus, color='0.75', lw=1.2)
            ax.plot(dd.random_fidelity_plus, y, 'o', mfc='white', mec='0.4', ms=5, label='Penjelasan acak')
            ax.plot(dd.fidelity_plus, y, 'o', color='#1f5f8b', ms=5, label='GNNExplainer')
            ax.set_yticks(y); ax.set_yticklabels(dd.participant, fontsize=7); ax.invert_yaxis(); ax.xaxis.set_major_formatter(koma); ax.set_xlabel('Fidelity+')
            items.append((ax, f'({next(li)}) {sname}, {task}'))
    fig.subplots_adjust(hspace=0.5, wspace=0.3, bottom=0.14); low = labels_below(fig, items, fs)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_ + [Rectangle((0, 0), 1, 1, color='0.93')], l_ + ['Fidelity+ di bawah 0,005'], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, low - 0.005))
    return fig


def g_pair(fs):
    fr = {s: pd.read_csv(E / '06_xai' / 'class_pair_frequency.csv') for s, E in SCHEMES}; kk = 7
    allv = pd.concat([x[x['rank'] <= kk] for x in fr.values()]).frequency
    norm = colors.Normalize(min(allv.min(), kk / 28), allv.max()); cmap = plt.get_cmap('magma_r')
    fig, axs = plt.subplots(2, 4, figsize=(11, 6.4)); items = []; li = iter('abcdefgh')
    for r, (sname, _) in enumerate(SCHEMES):
        x = fr[sname]
        for c, cls in enumerate(order):
            ax = axs[r, c]; s_ = x[(x['class'] == cls) & (x['rank'] <= kk)]; head(ax)
            draw_edges(ax, zip(s_.pair, s_.frequency), norm, cmap, wmin=1.0, wmax=5.5); items.append((ax, f'({next(li)}) {CID[cls]}'))
    fig.subplots_adjust(hspace=0.3, bottom=0.2, left=0.01, right=0.99, top=0.98, wspace=0.05)
    low = labels_below(fig, items, fs, pad_pt=2)
    cax = fig.add_axes([0.25, low - 0.06, 0.5, 0.02]); cb = fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal')
    cb.set_label(f'Frekuensi masuk {kk} pasangan teratas (pilihan acak = {kk / 28:.2f})'.replace('.', ',')); cb.ax.xaxis.set_major_formatter(koma)
    return fig


render('g22_eeg', g22, 14.5)
render('g23_plv_graf', g23, 13.5)
render('g33_split', g34, 15.0)
render('g4_fase', g_fase, 11.0)
render('g4_plv_per_kelas', g_plv, 15.0)
render('g4_loss_skema_a', g_loss(A), 15.0)
render('g4_loss_skema_b', g_loss(B), 15.0)
render('g4_confusion', g_conf, 11.0)
render('g4_probabilitas', g_prob, 15.0)
render('g4_fidelity_per_partisipan', g_fid, 14.5)
render('g4_pasangan_penting_per_kelas', g_pair, 15.0)
