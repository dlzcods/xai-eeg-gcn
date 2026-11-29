"""Gambar loss Bab IV dipecah per skema (satu gambar per skema, panel AR dan VV).

Pakai: python bab4_loss_split.py <folder_ekspor_A> <folder_ekspor_B> <folder_keluaran>
Hanya membaca history.csv dan selected_epoch.json hasil ekspor.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

A, B, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
TASKS = {'AR': 'Aktif–reflektif', 'VV': 'Verbal–visual'}
plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
koma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))

def plot(E, name):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    pal = plt.get_cmap('tab10'); nmax = 0
    for ax, (task, title) in zip(axs, TASKS.items()):
        folds = sorted((E / '04_training' / task).glob('fold_*'), key=lambda p: int(p.name.split('_')[1]))
        nmax = max(nmax, len(folds))
        for i, fd in enumerate(folds):
            h = pd.read_csv(fd / 'history.csv'); sel = json.loads((fd / 'selected_epoch.json').read_text())['epoch']
            ax.plot(h.epoch, h.train_loss, color='0.78', lw=0.7, zorder=1)
            ax.plot(h.epoch, h.val_loss, color=pal(i), lw=1.2, zorder=2)
            v = h.loc[h.epoch == sel, 'val_loss']
            if len(v): ax.plot(sel, v.iloc[0], 'o', ms=5.5, mfc='white', mec=pal(i), mew=1.5, zorder=3)
        ax.axhline(np.log(2), ls='--', lw=0.9, color='0.3')
        ax.text(ax.get_xlim()[1], np.log(2), ' ln 2', va='center', fontsize=8, color='0.3')
        ax.set_title(title, fontweight='bold'); ax.set_xlabel('Epoch'); ax.yaxis.set_major_formatter(koma)
    axs[0].set_ylabel('Loss')
    hs = [plt.Line2D([], [], color=pal(i), lw=1.6) for i in range(nmax)] + \
         [plt.Line2D([], [], color='0.78', lw=1.2), plt.Line2D([], [], ls='', marker='o', mfc='white', mec='0.3', mew=1.4),
          plt.Line2D([], [], ls='--', color='0.3', lw=0.9)]
    ls = [f'validasi fold {i + 1}' for i in range(nmax)] + ['loss training', 'epoch terpilih', 'ln 2']
    fig.legend(hs, ls, loc='lower center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.92, bottom=0.24, wspace=0.08)
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight'); plt.close(fig); print('ok', name)

plot(A, 'g4_loss_skema_a')
plot(B, 'g4_loss_skema_b')
