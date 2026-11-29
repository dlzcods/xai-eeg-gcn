"""Gambar dan angka Bab IV v14 (urutan mengikuti tahapan Bab III).
Pakai: python bab4_v14.py <ekspor_A> <ekspor_B> <keluaran>
Hanya membaca berkas ekspor, tidak melatih ulang."""
import sys, json
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from scipy.signal import welch, hilbert
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.collections import LineCollection
from matplotlib import cm, colors
from matplotlib.patches import Rectangle

A, B, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
SCHEMES = [('Berbasis partisipan', A), ('Intra-subject', B)]
TASKS = {'AR': 'Aktif–reflektif', 'VV': 'Verbal–visual'}
CLS = {'AR': ['active', 'reflective'], 'VV': ['verbal', 'visual']}
CID = {'active': 'Aktif', 'reflective': 'Reflektif', 'verbal': 'Verbal', 'visual': 'Visual'}
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'O1', 'O2']
PAIRS = [f'{CH[i]}-{CH[j]}' for i, j in combinations(range(8), 2)]
C1, C2 = '#3A78B5', '#E69F00'
POS = {'Fp1': (-0.3, 0.74), 'Fp2': (0.3, 0.74), 'F3': (-0.42, 0.36), 'F4': (0.42, 0.36),
       'C3': (-0.62, 0.0), 'C4': (0.62, 0.0), 'O1': (-0.3, -0.74), 'O2': (0.3, -0.74)}
plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
koma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
f2 = lambda v, n=2: f'{v:.{n}f}'.replace('.', ',')
S = {}
order = ['active', 'reflective', 'verbal', 'visual']


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig); print('ok', name)


def lab(ax, t, y=-0.16):
    ax.text(0.5, y, t, transform=ax.transAxes, ha='center', va='top', fontsize=10)


# ---------- 1. rekaman
rec = pd.read_csv(A / '01_data_eda' / 'recording_summary.csv')
S['rek'] = dict(n=len(rec), dur_min=rec.duration_s.min(), dur_max=rec.duration_s.max(), dur_mean=rec.duration_s.mean(),
                hz_min=rec.effective_hz.min(), hz_max=rec.effective_hz.max(), per_kelas=rec['class'].value_counts().to_dict())

# ---------- 2. filtering: PSD segmen contoh
z = np.load(A / '02_preprocessing_and_graphs' / 'example_segment.npz', allow_pickle=True)
raw = z['raw'].astype(float); flt = z['filtered'].astype(float); fs = float(z['fs'])
f, pr = welch(raw - raw.mean(1, keepdims=True), fs=fs, nperseg=250); _, pf = welch(flt, fs=fs, nperseg=250)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.axvspan(8, 30, color='0.92', zorder=0)
ax.semilogy(f, pr.mean(0), color='0.45', lw=1.4, label='Sebelum filter')
ax.semilogy(f, pf.mean(0), color=C1, lw=1.6, label='Sesudah filter 8–30 Hz')
ax.set_xlim(0, 60); ax.set_xlabel('Frekuensi (Hz)'); ax.set_ylabel('Daya rata-rata 8 channel (µV²/Hz)')
ax.legend(frameon=False, loc='upper right'); save(fig, 'g4_psd')

# ---------- 2b. window diinterpolasi
pp = pd.read_csv(A / '01_data_eda' / 'preprocess_summary.csv')
wm = pd.concat([pd.read_csv(p) for p in sorted((A / '02_preprocessing_and_graphs' / 'window_metadata').glob('*.csv'))])
ii = wm[wm.interpolated.astype(str).str.lower() == 'true']
pp['o'] = pp['class'].map({c: i for i, c in enumerate(order)}); pp = pp.sort_values(['o', 'participant']).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 3.6))
pal = {'active': C1, 'reflective': C2, 'verbal': '#2BA36B', 'visual': '#C0504D'}
ax.bar(range(len(pp)), pp.windows_interpolated, color=[pal[c] for c in pp['class']])
for i, v in enumerate(pp.windows_interpolated):
    if v > 0: ax.text(i, v + 2, str(int(v)), ha='center', va='bottom', fontsize=7)
ax.axhline(180, ls='--', lw=0.8, color='0.4'); ax.text(len(pp) - 0.5, 182, '180 window', ha='right', va='bottom', fontsize=8, color='0.35')
ax.set_xticks(range(len(pp))); ax.set_xticklabels(pp.participant, rotation=90, fontsize=7.5); ax.set_ylabel('Window diinterpolasi'); ax.set_ylim(0, 200)
ax.legend(handles=[Rectangle((0, 0), 1, 1, color=pal[c]) for c in order], labels=[CID[c] for c in order], frameon=False, ncol=4, loc='upper left')
save(fig, 'g4_interpolasi')
hi_ = pp[pp.windows_interpolated >= 150]
S['interp'] = dict(total_win=int(len(wm)), total_interp=int(len(ii)), n_part=int((pp.windows_interpolated > 0).sum()),
                   hi_n=int(len(hi_)), hi_classes=hi_['class'].value_counts().to_dict(), hi_sum=int(hi_.windows_interpolated.sum()),
                   hi_min=int(hi_.windows_interpolated.min()), hi_max=int(hi_.windows_interpolated.max()),
                   other_max=int(pp[pp.windows_interpolated < 150].windows_interpolated.max()),
                   pct_ge240=float((ii.original_samples >= 240).mean()), min_samples=int(ii.original_samples.min()),
                   per_part=pp[['participant', 'windows_interpolated']].values.tolist())

# ---------- 3. segmentasi (garis waktu)
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis('off')
rows = [('180 window (1 detik)', 180, '#d9e2ef'), ('12 trial (15 detik)', 12, '#9fb8d9'), ('6 blok soal (30 detik)', 6, '#5b86c0'), ('36 segmen (5 detik)', 36, '#2e5c99')]
for r, (name, n, col) in enumerate(rows):
    y = 3 - r
    for k in range(n):
        ax.add_patch(Rectangle((k * 180 / n, y), 180 / n, 0.62, fc=col, ec='white', lw=0.4 if n > 50 else 1.0))
        if n != 180: ax.text((k + 0.5) * 180 / n, y + 0.31, str(k + 1), ha='center', va='center', fontsize=6.5 if n == 36 else 8, color='white' if r >= 2 else '0.15')
    ax.text(-3, y + 0.31, name, ha='right', va='center', fontsize=9)
for t in range(0, 181, 30): ax.text(t, -0.25, f'{t}', ha='center', va='top', fontsize=8)
ax.text(90, -0.7, 'Waktu sejak sesi dimulai (detik)', ha='center', va='top', fontsize=9)
ax.set_xlim(-55, 182); ax.set_ylim(-1, 3.8); save(fig, 'g4_segmentasi')

# ---------- 4. fase pada segmen contoh
ph = np.angle(hilbert(flt, axis=1))
P = np.abs(np.exp(1j * (ph[:, None, :] - ph[None, :, :])).mean(-1)); np.fill_diagonal(P, 0)
iu = list(combinations(range(8), 2))
vals = np.array([P[i, j] for i, j in iu]); hi = iu[int(np.argmax(vals))]; lo = iu[int(np.argmin(vals))]
fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
for ax, (i, j), l in [(axs[0], hi, 'a'), (axs[1], lo, 'b')]:
    v = np.exp(1j * (ph[i] - ph[j])); m = v.mean()
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='0.6', lw=1))
    sub = v[::5]; ax.scatter(sub.real, sub.imag, s=6, color=C1, alpha=0.35, zorder=2)
    ax.annotate('', xy=(m.real, m.imag), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='#C0504D', lw=2.2), zorder=3)
    ax.axhline(0, color='0.85', lw=0.6); ax.axvline(0, color='0.85', lw=0.6)
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect('equal'); ax.axis('off')
    ax.text(0.5, -0.02, f'({l}) {CH[i]}–{CH[j]}, PLV = {f2(abs(m))}', transform=ax.transAxes, ha='center', va='top', fontsize=10)
save(fig, 'g4_fase')
S['fase'] = dict(hi=f'{CH[hi[0]]}-{CH[hi[1]]}', hi_v=float(P[hi]), lo=f'{CH[lo[0]]}-{CH[lo[1]]}', lo_v=float(P[lo]), n=int(flt.shape[1]))

# ---------- 4b. fitur node graf contoh
g = np.load(A / '02_preprocessing_and_graphs' / 'graphs' / 'ACT01.npz')
err = [np.abs(np.nan_to_num(g['plv'][t]) * (1 - np.eye(8)) - P).max() for t in range(len(g['plv']))]
k = int(np.argmin(err))
S['fitur'] = dict(graph_index=k, match_err=float(err[k]),
                  rows=[dict(ch=CH[n], la=float(g['log_alpha'][k, n]), lb=float(g['log_beta'][k, n]), s=float(g['strength'][k, n]),
                             za=float(g['x_norm'][k, n, 0]), zb=float(g['x_norm'][k, n, 1]), zs=float(g['x_norm'][k, n, 2])) for n in range(8)])


# ---------- 4c. PLV per kelas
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


d = pd.read_csv(A / '02_preprocessing_and_graphs' / 'plv_class_mean.csv')
norm = colors.Normalize(d.plv_mean.min(), d.plv_mean.max()); cmap = plt.get_cmap('viridis')
fig, axs = plt.subplots(1, 4, figsize=(11, 3.6)); S['plv_kelas'] = {}
for ax, cls, l in zip(axs, order, 'abcd'):
    s = d[d['class'] == cls]; head(ax); draw_edges(ax, zip(s.pair, s.plv_mean), norm, cmap)
    top = s.loc[s.plv_mean.idxmax()]; S['plv_kelas'][cls] = dict(mean=float(s.plv_mean.mean()), top=top.pair, top_v=float(top.plv_mean))
    ax.text(0.5, -0.04, f'({l}) {CID[cls]}, rata-rata {f2(s.plv_mean.mean())}', transform=ax.transAxes, ha='center', va='top', fontsize=9.5)
cb = fig.colorbar(cm.ScalarMappable(norm, cmap), ax=axs, orientation='horizontal', fraction=0.06, pad=0.12, aspect=40, shrink=0.6)
cb.set_label('Rata-rata PLV'); cb.ax.xaxis.set_major_formatter(koma)
save(fig, 'g4_plv_per_kelas')

# ---------- 5. fold
S['fold'] = {}
for sname, E in SCHEMES:
    for task in TASKS:
        S['fold'][f'{sname}|{task}'] = pd.read_csv(E / '03_folds' / f'folds_{task}.csv').to_dict('records')


# ---------- 6. training
def loss_fig(E, name):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True); pal = plt.get_cmap('tab10'); nmax = 0; rows = []
    for ax, (task, title), l in zip(axs, TASKS.items(), 'ab'):
        folds = sorted((E / '04_training' / task).glob('fold_*'), key=lambda p: int(p.name.split('_')[1])); nmax = max(nmax, len(folds))
        for i, fdir in enumerate(folds):
            h = pd.read_csv(fdir / 'history.csv'); se = json.loads((fdir / 'selected_epoch.json').read_text()); sel = se['epoch']
            ax.plot(h.epoch, h.train_loss, color='0.78', lw=0.7, zorder=1); ax.plot(h.epoch, h.val_loss, color=pal(i), lw=1.2, zorder=2)
            v = h.loc[h.epoch == sel, 'val_loss']
            if len(v): ax.plot(sel, v.iloc[0], 'o', ms=5.5, mfc='white', mec=pal(i), mew=1.5, zorder=3)
            rows.append(dict(task=task, fold=i + 1, sel=int(sel), run=int(se.get('epochs_run', h.epoch.max())), stop=se.get('stop_reason', ''),
                             last=float(h.val_loss.iloc[-1]), amin=int(h.epoch[h.val_loss.idxmin()]), val_acc=float(se.get('val_acc', np.nan))))
        ax.axhline(np.log(2), ls='--', lw=0.9, color='0.3'); ax.text(ax.get_xlim()[1], np.log(2), ' ln 2', va='center', fontsize=8, color='0.3')
        ax.set_xlabel('Epoch'); ax.yaxis.set_major_formatter(koma); lab(ax, f'({l}) {title}', -0.17)
    axs[0].set_ylabel('Loss')
    hs = [plt.Line2D([], [], color=pal(i), lw=1.6) for i in range(nmax)] + [plt.Line2D([], [], color='0.78', lw=1.2),
          plt.Line2D([], [], ls='', marker='o', mfc='white', mec='0.3', mew=1.4), plt.Line2D([], [], ls='--', color='0.3', lw=0.9)]
    ls = [f'validasi fold {i + 1}' for i in range(nmax)] + ['loss training', 'epoch terpilih', 'ln 2']
    fig.legend(hs, ls, loc='lower center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.97, bottom=0.33, wspace=0.08); save(fig, name); return rows


S['train'] = {'A': loss_fig(A, 'g4_loss_skema_a'), 'B': loss_fig(B, 'g4_loss_skema_b')}

# ---------- 7. confusion + probabilitas
fig, axs = plt.subplots(1, 4, figsize=(11, 3.2)); S['conf'] = {}; li = iter('abcd'); n_ = 0
for sname, E in SCHEMES:
    for task in TASKS:
        ax = axs[n_]; n_ += 1; pr_ = pd.read_csv(E / '05_evaluation' / f'participant_predictions_{task}.csv')
        M = np.zeros((2, 2), int)
        for _, r in pr_.iterrows(): M[int(r.y_true), int(r.pred)] += 1
        S['conf'][f'{sname}|{task}'] = M.tolist()
        ax.imshow(M, cmap='Blues', vmin=0, vmax=7)
        for a_ in range(2):
            for b_ in range(2): ax.text(b_, a_, str(M[a_, b_]), ha='center', va='center', fontsize=13, color='white' if M[a_, b_] >= 4 else '0.1')
        cn = [CID[c] for c in CLS[task]]; ax.set_xticks([0, 1]); ax.set_xticklabels(cn); ax.set_yticks([0, 1]); ax.set_yticklabels(cn, rotation=90, va='center')
        ax.set_xlabel('Prediksi')
        if n_ in (1, 3): ax.set_ylabel('Sebenarnya')
        lab(ax, f'({next(li)}) {sname}, {task}', -0.38)
fig.subplots_adjust(wspace=0.45); save(fig, 'g4_confusion')

fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.6)); S['prob'] = {}; li = iter('abcd')
for r, (sname, E) in enumerate(SCHEMES):
    for c, task in enumerate(TASKS):
        ax = axs[r, c]; p = pd.read_csv(E / '05_evaluation' / f'participant_predictions_{task}.csv').sort_values(['y_true', 'participant']).reset_index(drop=True)
        corr = p.correct.astype(str).str.lower() == 'true'
        ax.axhspan(0.45, 0.55, color='0.93', zorder=0)
        ax.bar(range(len(p)), p.prob_1, color=[C1 if y == 0 else C2 for y in p.y_true], zorder=2)
        ax.axhline(0.5, ls='--', color='0.3', lw=0.9, zorder=3)
        for i, rr in p.iterrows():
            if not corr[i]: ax.text(i, rr.prob_1 + 0.015, f'× {f2(rr.prob_1, 3)}', ha='center', va='bottom', fontsize=6.5, rotation=90)
        ax.set_xticks(range(len(p))); ax.set_xticklabels(p.participant, rotation=90, fontsize=7); ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(koma)
        if c == 0: ax.set_ylabel('Probabilitas kelas kedua')
        lab(ax, f'({next(li)}) {sname}, {task}', -0.3)
        S['prob'][f'{sname}|{task}'] = dict(in_band=int(((p.prob_1 >= 0.45) & (p.prob_1 <= 0.55)).sum()),
                                            wrong=p[~corr][['participant', 'prob_1']].values.tolist(), probs=p[['participant', 'prob_1']].values.tolist())
fig.legend(handles=[Rectangle((0, 0), 1, 1, color=C1), Rectangle((0, 0), 1, 1, color=C2), Rectangle((0, 0), 1, 1, color='0.93'), plt.Line2D([], [], ls='--', color='0.3')],
           labels=['Kelas pertama (aktif atau verbal)', 'Kelas kedua (reflektif atau visual)', 'Rentang 0,45–0,55', 'Ambang 0,5'],
           loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(hspace=0.75, bottom=0.17); save(fig, 'g4_probabilitas')

# ---------- 8. contoh penjelasan GNNExplainer (skema B, VV, partisipan visual pertama yang benar)
pv = pd.read_csv(B / '05_evaluation' / 'participant_predictions_VV.csv')
pv_c = pv.correct.astype(str).str.lower() == 'true'
cand = pv[(pv['class'] == 'visual') & pv_c].participant.iloc[0]
xf = next(B.glob(f'06_xai/VV/fold_*/{cand}.npz')); xz = np.load(xf); xc = pd.read_csv(xf.with_suffix('.csv'))
gi = 0; sc = xz['pair_scores'][gi]; top = xz['top7'][gi]
fig, ax = plt.subplots(figsize=(11, 3.0))
im = ax.imshow(sc, aspect='auto', cmap='Blues')
for rr in range(5):
    for cc in top[rr]: ax.add_patch(Rectangle((cc - 0.5, rr - 0.5), 1, 1, fill=False, ec='#C0504D', lw=1.6))
ax.set_yticks(range(5)); ax.set_yticklabels([f'Pengulangan {i + 1}' for i in range(5)], fontsize=8)
ax.set_xticks(range(28)); ax.set_xticklabels([p.replace('-', '–') for p in PAIRS], rotation=90, fontsize=7.5)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('Skor pasangan', fontsize=8); cb.ax.yaxis.set_major_formatter(koma)
save(fig, 'g4_contoh_penjelasan')
cnt = np.zeros(28, int)
for t_ in top: cnt[list(map(int, t_))] += 1
S['xai_contoh'] = dict(participant=cand, file=str(xf.relative_to(B)), graph=int(gi), all5=[PAIRS[i] for i in np.where(cnt == 5)[0]],
                       ge3=int((cnt >= 3).sum()), union=int((cnt > 0).sum()), score_min=float(sc.min()), score_max=float(sc.max()),
                       top=[[PAIRS[int(i)] for i in t_] for t_ in top],
                       rows=xc[xc.graph_index == gi][['r', 'yhat', 'p_full', 'fidelity_plus', 'fidelity_minus']].to_dict('records'))

# ---------- 9. kualitas + fidelity + pasangan
S['kualitas'] = {s: pd.read_csv(E / '06_xai' / 'summary_quality.csv').to_dict('records') for s, E in SCHEMES}
fig, axs = plt.subplots(2, 2, figsize=(10, 7.4)); li = iter('abcd'); S['fid_low'] = {}
for r, (sname, E) in enumerate(SCHEMES):
    q = pd.read_csv(E / '06_xai' / 'quality_per_participant.csv')
    for c, task in enumerate(TASKS):
        ax = axs[r, c]; dd = q[q.task == task].sort_values(['class', 'participant']).reset_index(drop=True); y = np.arange(len(dd))
        ax.axvspan(min(dd.random_fidelity_plus.min(), dd.fidelity_plus.min(), 0) - 0.005, 0.005, color='0.93', zorder=0)
        ax.hlines(y, dd.random_fidelity_plus, dd.fidelity_plus, color='0.75', lw=1.2)
        ax.plot(dd.random_fidelity_plus, y, 'o', mfc='white', mec='0.4', ms=5, label='Penjelasan acak')
        ax.plot(dd.fidelity_plus, y, 'o', color='#1f5f8b', ms=5, label='GNNExplainer')
        ax.set_yticks(y); ax.set_yticklabels(dd.participant, fontsize=7); ax.invert_yaxis()
        ax.xaxis.set_major_formatter(koma); ax.set_xlabel('Fidelity+'); lab(ax, f'({next(li)}) {sname}, {task}', -0.2)
        S['fid_low'][f'{sname}|{task}'] = int((dd.fidelity_plus < 0.005).sum())
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_ + [Rectangle((0, 0), 1, 1, color='0.93')], l_ + ['Fidelity+ di bawah 0,005'], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(hspace=0.48, wspace=0.3, bottom=0.12); save(fig, 'g4_fidelity_per_partisipan')

fr = {s: pd.read_csv(E / '06_xai' / 'class_pair_frequency.csv') for s, E in SCHEMES}; kk = 7
allv = pd.concat([x[x['rank'] <= kk] for x in fr.values()]).frequency
norm = colors.Normalize(min(allv.min(), kk / 28), allv.max()); cmap = plt.get_cmap('magma_r')
fig, axs = plt.subplots(2, 4, figsize=(11, 6.6)); li = iter('abcdefgh'); S['top'] = {}
for r, (sname, _) in enumerate(SCHEMES):
    x = fr[sname]
    for c, cls in enumerate(order):
        ax = axs[r, c]; s_ = x[(x['class'] == cls) & (x['rank'] <= kk)]; head(ax)
        draw_edges(ax, zip(s_.pair, s_.frequency), norm, cmap, wmin=1.0, wmax=5.5)
        ax.text(0.5, -0.04, f'({next(li)}) {sname}, {CID[cls]}', transform=ax.transAxes, ha='center', va='top', fontsize=8.5)
        S['top'][f'{sname}|{cls}'] = s_.sort_values('rank')[['pair', 'frequency']].values.tolist()
fig.subplots_adjust(hspace=0.3, bottom=0.17)
cax = fig.add_axes([0.25, 0.06, 0.5, 0.02])
cb = fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax, orientation='horizontal')
cb.set_label(f'Frekuensi masuk {kk} pasangan teratas (pilihan acak = {kk / 28:.2f})'.replace('.', ',')); cb.ax.xaxis.set_major_formatter(koma)
save(fig, 'g4_pasangan_penting_per_kelas')


def conv(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


(OUT / 'angka_bab4_v14.json').write_text(json.dumps(S, indent=1, default=conv, ensure_ascii=False)); print('json ok')
