"""Gambar tambahan Bab IV v15 (revisi dosen 12-13 Nov 2026).
Pakai: python bab4_v15.py <ekspor_A> <ekspor_B> <folder_rekaman_mentah> <keluaran>
Hanya membaca ekspor run main_v5b dan main_v5b_sd serta rekaman mentah. Tidak melatih ulang.
Menghasilkan:
  g4_02_psd_semua.png          Spektrum daya seluruh partisipan (Gambar 4.2)
  g4_08_fitur_alfa.png         Rata-rata log daya alfa per partisipan (Gambar 4.8)
  g4_09_fitur_beta.png         Rata-rata log daya beta per partisipan (Gambar 4.9)
  g4_10_fitur_strength.png     Rata-rata node strength per partisipan (Gambar 4.10)
  g4_11_plv_AR.png, g4_12_plv_VV.png   Rata-rata PLV per partisipan (Gambar 4.11, 4.12)
  g4_19..22_xai_*.png          Frekuensi pasangan per partisipan (Gambar 4.19 sampai 4.22)
  angka_bab4_v15.json          Semua angka yang dikutip di teks
"""
import sys, json, re, glob, os
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, welch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

A, B, RAW, OUT = map(Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'O1', 'O2']
IJ = list(combinations(range(8), 2)); PAIRS = [f'{CH[i]}-{CH[j]}' for i, j in IJ]
COL = {'ACT': '#3A78B5', 'REF': '#E69F00', 'VER': '#009E73', 'VIS': '#CC79A7'}
NM = {'ACT': 'Aktif', 'REF': 'Reflektif', 'VER': 'Verbal', 'VIS': 'Visual'}
TASK = {'AR': ('ACT', 'REF', 'Aktif-reflektif'), 'VV': ('VER', 'VIS', 'Visual-verbal')}
W = 15 / 2.54    # lebar tampil di naskah (15 cm), sehingga ukuran huruf di gambar sama dengan ukuran cetak
LAB = 8.6        # ukuran label panel (a)/(b), sama dengan gambar lain
plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans'})
koma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−'))
f3 = lambda v: f'{v:.3f}'.replace('.', ',').replace('-', '−')
S = {}


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.03); plt.close(fig); print('ok', name)


def order(codes):
    return [p for c in codes for p in sorted(x for x in G if x.startswith(c))]


def panel_label(ax, text, y):
    ax.text(0.5, y, text, transform=ax.transAxes, ha='center', va='top', fontsize=LAB)


# ---------- data graf
G = {Path(f).stem: np.load(f) for f in sorted(glob.glob(str(A / '02_preprocessing_and_graphs' / 'graphs' / '*.npz')))}

# ---------- Gambar 4.2: spektrum daya seluruh partisipan dari 180 detik rekaman
b, a = butter(4, [8, 30], fs=250, btype='bandpass')
codes = {'1. Active': 'ACT', '2. Reflective': 'REF', '3. Verbal': 'VER', '4. Visual': 'VIS'}
PSD = {}; cek = {}
for folder, code in codes.items():
    for sub in sorted((RAW / folder).iterdir()):
        m = re.fullmatch(r'Subject\s*(\d+)', sub.name, re.I)
        if not m: continue
        n = int(m.group(1)); p = f'{code}{n:02d}'
        if p not in G: continue
        fr = pd.read_csv(sub / f'Subject{n}.csv'); fr.columns = [c.strip() for c in fr.columns]
        ts = pd.to_datetime(fr['Timestamp (Formatted)'].astype(str).str.strip(), errors='coerce', format='mixed')
        x = fr[[f'EXG Channel {i}' for i in range(8)]].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        log = pd.read_excel(sub / f'LS-Quiz-subject{n}.xlsx'); log.columns = [str(c).strip() for c in log.columns]
        st = pd.Timestamp(pd.to_datetime(log['Session Started'].dropna(), format='mixed').iloc[0])
        y = filtfilt(b, a, x, axis=0); sel = ((ts >= st) & (ts < st + pd.Timedelta(seconds=180))).to_numpy()
        xr, yr = x[sel], y[sel]
        f, pr = welch(xr - xr.mean(0), fs=250, nperseg=250, axis=0); _, pf = welch(yr, fs=250, nperseg=250, axis=0)
        pr, pf = pr.mean(1), pf.mean(1); k = f <= 60
        PSD[p] = (f[k], pr[k], pf[k])
        inb = (f >= 10) & (f <= 28); low = f <= 5; hi = (f >= 35) & (f <= 45); l50 = (f >= 49) & (f <= 51)
        cek[p] = dict(rasio_dalam=float(np.median(pf[inb] / pr[inb])), rasio_bawah5=float(np.median(pf[low] / pr[low])),
                      rasio_35_45=float(np.median(pf[hi] / pr[hi])), rasio_50=float(pf[l50].max() / pr[l50].max()),
                      puncak50_sesudah_lebih_tinggi_dari_45Hz=bool(pf[l50].max() > pf[(f >= 44) & (f <= 46)].max()))
S['psd_cek'] = cek
S['psd_ringkas'] = dict(rasio_dalam_min=min(v['rasio_dalam'] for v in cek.values()), rasio_dalam_max=max(v['rasio_dalam'] for v in cek.values()),
                        rasio_bawah5_max=max(v['rasio_bawah5'] for v in cek.values()), rasio_35_45_max=max(v['rasio_35_45'] for v in cek.values()),
                        rasio_50_max=max(v['rasio_50'] for v in cek.values()),
                        puncak50_masih_terlihat=sum(v['puncak50_sesudah_lebih_tinggi_dari_45Hz'] for v in cek.values()))
fig, axs = plt.subplots(2, 2, figsize=(W, 5.7), sharex=True, sharey=True)
for r, t in enumerate(['AR', 'VV']):
    c1, c2, tn = TASK[t]
    for c, (k, st) in enumerate([(1, 'sebelum filtering'), (2, 'sesudah filtering')]):
        ax = axs[r, c]; ax.axvspan(8, 30, color='0.92', zorder=0)
        for p in order((c1, c2)):
            ax.plot(PSD[p][0], PSD[p][k], color=COL[p[:3]], lw=0.7, alpha=0.9)
        ax.set_yscale('log'); ax.set_xlim(0, 60); ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.set_major_formatter(koma)
        if r == 1: ax.set_xlabel('Frekuensi (Hz)')
        if c == 0: ax.set_ylabel('Daya rata-rata 8 channel (µV²/Hz)')
        ax.tick_params(labelbottom=True)
        panel_label(ax, f'({"abcd"[r * 2 + c]}) {tn}, {st}', -0.2 if r == 1 else -0.13)
fig.subplots_adjust(hspace=0.42, wspace=0.08, bottom=0.17, left=0.11, right=0.99, top=0.98)
fig.legend([Line2D([0], [0], color=COL[c], lw=2) for c in COL], [NM[c] for c in COL], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
save(fig, 'g4_02_psd_semua')

# ---------- Gambar 4.8 sampai 4.10: fitur node per partisipan
S['fitur'] = {}
for key, nm, cmap, name in [('log_alpha', 'log daya alfa', 'magma', 'g4_08_fitur_alfa'), ('log_beta', 'log daya beta', 'magma', 'g4_09_fitur_beta'),
                            ('strength', 'node strength', 'viridis', 'g4_10_fitur_strength')]:
    M = {p: G[p][key].mean(0) for p in G}; allv = np.concatenate(list(M.values())); lo, hi = float(allv.min()), float(allv.max())
    pmin = min(M, key=lambda p: M[p].min()); pmax = max(M, key=lambda p: M[p].max())
    S['fitur'][key] = dict(min=lo, min_partisipan=pmin, min_channel=CH[int(np.argmin(M[pmin]))],
                           max=hi, max_partisipan=pmax, max_channel=CH[int(np.argmax(M[pmax]))],
                           nilai={p: [float(v) for v in M[p]] for p in M})
    fig, axs = plt.subplots(2, 1, figsize=(W, 7.5))
    for ax, t, l in zip(axs, ['AR', 'VV'], 'ab'):
        c1, c2, tn = TASK[t]; ps = order((c1, c2)); H = np.array([M[p] for p in ps])
        im = ax.imshow(H, aspect='auto', cmap=cmap, vmin=lo, vmax=hi)
        for i in range(H.shape[0]):
            for j in range(8):
                v = H[i, j]; ax.text(j, i, f3(v), ha='center', va='center', fontsize=7, color='white' if (v - lo) / (hi - lo) < 0.55 else 'black')
        ax.set_xticks(range(8)); ax.set_xticklabels(CH); ax.set_yticks(range(len(ps))); ax.set_yticklabels(ps, fontsize=6.4)
        ax.axhline(6.5, color='#E69F00', lw=1.5)
        panel_label(ax, f'({l}) {tn}', -0.09)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.99, bottom=0.13, hspace=0.27)
    cax = fig.add_axes([0.25, 0.045, 0.5, 0.014]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label(f'Rata-rata {nm} dari 36 graf'); cb.ax.xaxis.set_major_formatter(koma)
    save(fig, name)

# ---------- Gambar 4.11 dan 4.12: PLV per partisipan
PM = {p: np.nan_to_num(G[p]['plv']).mean(0) for p in G}
PV = {p: np.array([PM[p][i, j] for i, j in IJ]) for p in PM}
S['plv'] = {p: [float(v) for v in PV[p]] for p in PV}
S['plv_ringkas'] = {p: dict(min=float(PV[p].min()), max=float(PV[p].max()), pasangan_max=PAIRS[int(PV[p].argmax())]) for p in PV}
for t, name in [('AR', 'g4_11_plv_AR'), ('VV', 'g4_12_plv_VV')]:
    c1, c2, tn = TASK[t]; ps = order((c1, c2)); H = np.array([PV[p] for p in ps]).T
    fig, ax = plt.subplots(figsize=(W, 8.1))
    im = ax.imshow(H, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    for i in range(28):
        for j in range(14):
            v = H[i, j]; ax.text(j, i, f3(v), ha='center', va='center', fontsize=6, color='white' if v < 0.55 else 'black')
    ax.set_xticks(range(14)); ax.set_xticklabels(ps, rotation=90, fontsize=6.5); ax.set_yticks(range(28)); ax.set_yticklabels([q.replace('-', '–') for q in PAIRS], fontsize=6.5)
    ax.axvline(6.5, color='#E69F00', lw=1.5)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.99, bottom=0.15)
    cax = fig.add_axes([0.3, 0.04, 0.45, 0.012]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label('Rata-rata PLV dari 36 graf'); cb.ax.xaxis.set_major_formatter(koma)
    save(fig, name)

# ---------- Gambar 4.19 sampai 4.22: frekuensi pasangan GNNExplainer per partisipan
S['xai'] = {}
for nomor, (sch, E) in zip([19, 21], [('A', A), ('B', B)]):
    for off, t in enumerate(['AR', 'VV']):
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(E / '06_xai' / t / 'fold_*' / '*.csv')))])
        F = {}
        for p, g in df.groupby('participant'):
            cnt = dict.fromkeys(PAIRS, 0)
            for s in g.top7:
                for q in s.split(';'): cnt[q] += 1
            F[p] = np.array([cnt[q] / len(g) for q in PAIRS])
        c1, c2, tn = TASK[t]; ps = [p for c in (c1, c2) for p in sorted(x for x in F if x.startswith(c))]
        H = np.array([F[p] for p in ps]).T; mi = np.unravel_index(H.argmax(), H.shape)
        S['xai'][f'{sch}|{t}'] = dict(max=float(H.max()), pasangan=PAIRS[mi[0]], partisipan=ps[mi[1]],
                                      n_penjelasan={p: int((df.participant == p).sum()) for p in ps}, nilai={p: [float(v) for v in F[p]] for p in ps})
        fig, ax = plt.subplots(figsize=(W, 8.1))
        im = ax.imshow(H, aspect='auto', cmap='Blues', vmin=0, vmax=0.85)
        for i in range(28):
            for j in range(14):
                v = H[i, j]; ax.text(j, i, f3(v), ha='center', va='center', fontsize=6, color='white' if v > 0.45 else 'black')
        ax.set_xticks(range(14)); ax.set_xticklabels(ps, rotation=90, fontsize=6.5); ax.set_yticks(range(28)); ax.set_yticklabels([q.replace('-', '–') for q in PAIRS], fontsize=6.5)
        ax.axvline(6.5, color='#E69F00', lw=1.5)
        fig.subplots_adjust(left=0.13, right=0.99, top=0.99, bottom=0.15)
        cax = fig.add_axes([0.3, 0.04, 0.45, 0.012]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.set_label('Frekuensi pasangan masuk tujuh pasangan teratas'); cb.ax.xaxis.set_major_formatter(koma)
        save(fig, f'g4_{nomor + off}_xai_{sch}_{t}')

(OUT / 'angka_bab4_v15.json').write_text(json.dumps(S, indent=1))
print(json.dumps({k: S[k] for k in ['psd_ringkas']}, indent=1))
print({k: (round(v['min'], 3), v['min_partisipan'], v['min_channel'], round(v['max'], 3), v['max_partisipan'], v['max_channel']) for k, v in S['fitur'].items()})
for p in ['REF08', 'ACT02', 'VER01', 'VIS10', 'REF12']: print(p, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S['plv_ringkas'][p].items()})
print('VIS10 F3-F4', round(S['plv']['VIS10'][PAIRS.index('F3-F4')], 3))
print({k: (round(v['max'], 3), v['pasangan'], v['partisipan'], sorted(set(v['n_penjelasan'].values()))) for k, v in S['xai'].items()})
