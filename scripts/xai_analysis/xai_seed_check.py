"""XAI seed check: are GNNExplainer explanations driven by the data or by the initial mask?

Reads exported run folders (for example experiment_results/main_v4_results and main_v4_sd_results),
needs only numpy, pandas, and matplotlib, and writes all results as CSV (plus one PNG).

Check
    Every participant gets one 28-pair pattern per explainer seed (mask averaged over its test graphs).
    A = correlation between two different participants with the same seed.
    B = correlation between two seeds of the same participant.
    Data-driven explanations give high B. Initialization-driven explanations give high A and B near 0.
    "centered" removes the pattern each seed shares over all participants before correlating,
    so it keeps only participant-specific variation.

Usage (from Code/eeg-main)
    .venv/bin/python scripts/xai_seed_check.py
    .venv/bin/python scripts/xai_seed_check.py --results experiment_results/main_v4_sd_results --out experiment_results/analysis/my_check
"""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'O1', 'O2']
PAIRS = list(combinations(range(8), 2))
PAIR_NAMES = [f'{CHANNELS[i]}-{CHANNELS[j]}' for i, j in PAIRS]
TASKS = ['AR', 'VV']
CLASS_OF = {'ACT': 'active', 'REF': 'reflective', 'VER': 'verbal', 'VIS': 'visual'}


# ---------------------------------------------------------------- loading
def find_xai_dir(run_dir):
    """Exported results use 06_xai, raw run folders use xai."""
    for name in ['06_xai', 'xai']:
        if (run_dir / name).is_dir():
            return run_dir / name
    raise FileNotFoundError(f'No 06_xai or xai folder in {run_dir}')


def load_masks(xai_dir, task):
    """{participant: array (graphs, seeds, 28)} merged over all folds."""
    per = {}
    for f in sorted((xai_dir / task).glob('fold_*/*.npz')):
        per.setdefault(f.stem, []).append(np.load(f)['pair_masks'])
    return {c: np.concatenate(v) for c, v in per.items()}


# ---------------------------------------------------------------- statistics
def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def expected_random_jaccard(q, n=28):
    """Expected Jaccard index of two independent random q-subsets of n pairs."""
    return sum(comb(q, k) * comb(n - q, q - k) / comb(n, q) * k / (2 * q - k) for k in range(q + 1))


def seed_check(masks):
    """Returns the task summary row and one row per participant."""
    codes = sorted(masks)
    P = {c: masks[c].mean(0) for c in codes}                      # (seeds, 28)
    S = P[codes[0]].shape[0]
    shared = np.mean([P[c] for c in codes], axis=0)               # pattern each seed shares over participants
    pairs, seed_pairs = list(combinations(codes, 2)), list(combinations(range(S), 2))
    A = [pearson(P[a][s], P[b][s]) for a, b in pairs for s in range(S)]
    Ac = [pearson(P[a][s] - shared[s], P[b][s] - shared[s]) for a, b in pairs for s in range(S)]
    per_part = []
    for c in codes:
        B = [pearson(P[c][s], P[c][t]) for s, t in seed_pairs]
        Bc = [pearson(P[c][s] - shared[s], P[c][t] - shared[t]) for s, t in seed_pairs]
        per_part.append({'participant': c, 'class': CLASS_OF.get(c[:3], '?'), 'graphs': masks[c].shape[0],
                         'B_same_participant_diff_seed': np.nanmean(B), 'B_centered': np.nanmean(Bc),
                         'top_pair': PAIR_NAMES[int(np.argmax(P[c].mean(0)))]})
    allv = np.stack([P[c] for c in codes])
    summary = {'participants': len(codes), 'seeds': S,
               'A_diff_participant_same_seed': np.nanmean(A), 'B_same_participant_diff_seed': np.nanmean([r['B_same_participant_diff_seed'] for r in per_part]),
               'A_centered': np.nanmean(Ac), 'B_centered': np.nanmean([r['B_centered'] for r in per_part]),
               'seed_shared_variance_share': float(np.var(shared) / np.var(allv)),
               'mask_min': float(min(m.min() for m in masks.values())), 'mask_max': float(max(m.max() for m in masks.values()))}
    mean_scores = allv.mean((0, 1))
    return summary, per_part, mean_scores


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', nargs='*', type=Path, help='result folders, default: every *_results folder in experiment_results')
    ap.add_argument('--out', type=Path, default=ROOT / 'experiment_results' / 'analysis' / 'xai_seed_check')
    args = ap.parse_args()
    runs = args.results or sorted(p for p in (ROOT / 'experiment_results').glob('*_results') if p.is_dir())
    if not runs:
        raise SystemExit('No result folders found. Pass them with --results.')
    args.out.mkdir(parents=True, exist_ok=True)

    summary_rows, participant_rows, top_rows, metric_rows = [], [], [], []
    for run_dir in runs:
        run = run_dir.name.replace('_results', '')
        xai_dir = find_xai_dir(run_dir); tops = {}
        for task in TASKS:
            masks = load_masks(xai_dir, task)
            if len(masks) < 2:
                print(f'{run} {task}: fewer than 2 participants, skipped'); continue
            summary, per_part, mean_scores = seed_check(masks)
            order = np.argsort(-mean_scores); tops[task] = set(order[:8])
            summary_rows.append({'run': run, 'task': task, **summary, 'top_pair': PAIR_NAMES[order[0]]})
            participant_rows += [{'run': run, 'task': task, **r} for r in per_part]
            top_rows += [{'run': run, 'task': task, 'rank': k + 1, 'pair': PAIR_NAMES[i], 'mean_mask_score': float(mean_scores[i])}
                         for k, i in enumerate(order[:12])]
        if len(tops) == 2:
            for r in summary_rows:
                if r['run'] == run: r['top8_overlap_AR_VV'] = len(tops['AR'] & tops['VV'])
        summ = run_dir / ('05_evaluation' if (run_dir / '05_evaluation').is_dir() else 'eval') / 'xai_summary.csv'
        if summ.exists():
            x = pd.read_csv(summ)
            keep = [c for c in x.columns if c in ('task', 'q') or c.endswith('_mean')]
            x = x[keep].rename(columns=lambda c: c[:-5] if c.endswith('_mean') and c != 'random_delete_mean_mean' and c != 'random_keep_mean_mean' else c)
            x = x.rename(columns={'random_delete_mean_mean': 'random_delete', 'random_keep_mean_mean': 'random_keep'})
            x['stability_random'] = [expected_random_jaccard(int(q)) for q in x.q]
            metric_rows.append(x.assign(run=run))
        print(f'{run}: done ({xai_dir})')

    summary = pd.DataFrame(summary_rows); participants = pd.DataFrame(participant_rows); top = pd.DataFrame(top_rows)
    summary.to_csv(args.out / 'seed_check_summary.csv', index=False)
    participants.to_csv(args.out / 'seed_check_participants.csv', index=False)
    top.to_csv(args.out / 'top_pairs.csv', index=False)
    if metric_rows:
        metrics = pd.concat(metric_rows, ignore_index=True)
        metrics = metrics[['run'] + [c for c in metrics.columns if c != 'run']]
        metrics.to_csv(args.out / 'xai_metrics_vs_random.csv', index=False)

    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        x = np.arange(len(summary)); w = 0.2
        fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(summary)), 4.2))
        for k, (col, lab, colr) in enumerate([('A_diff_participant_same_seed', 'A: different participant, same seed', 'tab:red'),
                                               ('B_same_participant_diff_seed', 'B: same participant, different seed', 'tab:blue'),
                                               ('A_centered', 'A after removing seed-shared pattern', 'salmon'),
                                               ('B_centered', 'B after removing seed-shared pattern', 'lightskyblue')]):
            ax.bar(x + (k - 1.5) * w, summary[col], width=w, color=colr, label=lab)
        ax.axhline(0, color='k', lw=0.8); ax.set_xticks(x); ax.set_xticklabels([f'{r}\n{t}' for r, t in zip(summary.run, summary.task)])
        ax.set_ylim(-0.3, 1.05); ax.set_ylabel('mean Pearson r'); ax.legend(fontsize=7, ncol=2)
        ax.set_title('High A with B near 0 = initialization-driven, high B = data-driven')
        fig.tight_layout(); fig.savefig(args.out / 'seed_check.png', dpi=150); plt.close(fig)
    except Exception as exc:
        print('Figure skipped:', exc)

    pd.set_option('display.width', 200)
    print('\n' + summary[['run', 'task', 'A_diff_participant_same_seed', 'B_same_participant_diff_seed', 'A_centered', 'B_centered',
                         'seed_shared_variance_share', 'top_pair'] + (['top8_overlap_AR_VV'] if 'top8_overlap_AR_VV' in summary else [])]
          .round(3).to_string(index=False))
    print(f'\nSaved to {args.out}')


if __name__ == '__main__':
    main()
