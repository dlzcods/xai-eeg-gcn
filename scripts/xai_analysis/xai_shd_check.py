"""XAI SHD check: stability and class consistency measured with structural Hamming distance (SHD).

Follows Zhao et al. (2023, WSDM), who run an explainer several times, take the top-k edges of each run,
and report the average SHD between runs (smaller = more consistent). For two edge sets of equal size,
SHD = number of edges that appear in only one of the two sets = |A xor B|.

The Jaccard index used so far is reported next to SHD so both can be compared. With a fixed q both are
functions of the overlap |A & B|:  SHD = 2 (q - overlap),  Jaccard = overlap / (2q - overlap).

Random baseline: two independent random q-subsets of n pairs share q*q/n pairs on average, so
E[SHD] = 2 (q - q^2 / n). For q = 8 and n = 28 this is 11.43 (maximum SHD is 2q = 16).

Reads the per-graph mask exports (pair_masks, shape graphs x repetitions x 28) written by the
xai_init_check notebook, needs only numpy and pandas, and writes CSV files.

Outputs (in --out)
    stability_shd.csv               one row per variant, scheme, task: stability as SHD and as Jaccard
    stability_shd_participants.csv  same, one row per participant
    consistency_shd.csv             participant-level top-q pairs compared between participants
                                    of the same class and of different classes, as SHD and as Jaccard
    check_against_variant_table.csv Jaccard values recomputed here vs analysis/xai_init_check/variant_table_full.csv
                                    (identical for V03_pergraph_e300. Variants with many saturated masks can differ
                                    by up to about 1e-4 because the exported masks are float32, which turns some
                                    near-ties of the original float64 scores into exact ties)

Usage (from Code/eeg-main)
    .venv/bin/python scripts/xai_shd_check.py
    .venv/bin/python scripts/xai_shd_check.py --q 8 --variants V03_pergraph_e300
"""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_PAIRS = 28
TASKS = ['AR', 'VV']
SCHEMES = ['participant', 'question']
CLASS_OF = {'ACT': 'active', 'REF': 'reflective', 'VER': 'verbal', 'VIS': 'visual'}


# ---------------------------------------------------------------- loading
def load_masks(xai_dir, task):
    """{participant: array (graphs, repetitions, 28)} merged over all folds."""
    per = {}
    for f in sorted((xai_dir / task).glob('fold_*/*.npz')):
        per.setdefault(f.stem, []).append(np.load(f)['pair_masks'])
    return {c: np.concatenate(v) for c, v in per.items()}


# ---------------------------------------------------------------- set measures
def top_set(scores, q):
    """Top-q pairs per graph, ties broken by pair index (top_pairs in the xai_init_check notebook)."""
    return set(np.lexsort((np.arange(len(scores)), -scores))[:q])


def top_set_participant(scores, q):
    """Top-q pairs per participant (consistency in the xai_init_check notebook uses argsort)."""
    return set(np.argsort(-scores)[:q])


def shd(a, b):
    """Structural Hamming distance between two edge sets = edges present in only one set."""
    return len(a ^ b)


def jaccard(a, b):
    return len(a & b) / len(a | b)


def expected_random_shd(q, n=N_PAIRS):
    """Expected SHD of two independent random q-subsets of n pairs: 2 (q - q^2/n)."""
    return 2 * (q - q * q / n)


def expected_random_jaccard(q, n=N_PAIRS):
    """Expected Jaccard index of two independent random q-subsets of n pairs (hypergeometric overlap)."""
    return sum(comb(q, k) * comb(n - q, q - k) / comb(n, q) * k / (2 * q - k) for k in range(q + 1))


# ---------------------------------------------------------------- checks
def stability(masks, q):
    """Per participant: mean over graphs of the mean SHD / Jaccard between every two repetitions."""
    rows = []
    for code, m in sorted(masks.items()):
        reps = m.shape[1]
        if reps < 2:
            rows.append({'participant': code, 'graphs': m.shape[0], 'repetitions': reps, 'stability_shd': np.nan, 'stability_jaccard': np.nan})
            continue
        g_shd, g_jac = [], []
        for g in m:
            tops = [top_set(r, q) for r in g]
            prs = list(combinations(range(reps), 2))
            g_shd.append(np.mean([shd(tops[a], tops[b]) for a, b in prs]))
            g_jac.append(np.mean([jaccard(tops[a], tops[b]) for a, b in prs]))
        rows.append({'participant': code, 'graphs': m.shape[0], 'repetitions': reps,
                     'stability_shd': float(np.mean(g_shd)), 'stability_jaccard': float(np.mean(g_jac))})
    return pd.DataFrame(rows)


def consistency(masks, q):
    """Participant-level top-q pairs (scores averaged over graphs and repetitions), compared between participants."""
    tops = {c: top_set_participant(m.mean((0, 1)), q) for c, m in masks.items()}
    out = {'same': ([], []), 'diff': ([], [])}
    for a, b in combinations(sorted(tops), 2):
        k = 'same' if CLASS_OF[a[:3]] == CLASS_OF[b[:3]] else 'diff'
        out[k][0].append(shd(tops[a], tops[b])); out[k][1].append(jaccard(tops[a], tops[b]))
    return {'shd_same_class': np.mean(out['same'][0]), 'shd_diff_class': np.mean(out['diff'][0]),
            'jaccard_same_class': np.mean(out['same'][1]), 'jaccard_diff_class': np.mean(out['diff'][1]),
            'n_pairs_same_class': len(out['same'][0]), 'n_pairs_diff_class': len(out['diff'][0])}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variants-dir', default='experiment_results/xai_init_check_results/variants')
    ap.add_argument('--variants', nargs='*', default=None, help='variant folder names (default: all)')
    ap.add_argument('--q', type=int, default=8)
    ap.add_argument('--out', default='experiment_results/analysis/xai_shd_check')
    ap.add_argument('--variant-table', default='experiment_results/analysis/xai_init_check/variant_table_full.csv')
    args = ap.parse_args()

    vdir, out, q = ROOT / args.variants_dir, ROOT / args.out, args.q
    out.mkdir(parents=True, exist_ok=True)
    names = args.variants or sorted(p.name for p in vdir.iterdir() if p.is_dir())
    base = {'q': q, 'shd_max': 2 * q, 'shd_random': expected_random_shd(q), 'jaccard_random': expected_random_jaccard(q)}

    STAB, PART, CONS = [], [], []
    for v in names:
        for scheme in SCHEMES:
            xai_dir = vdir / v / scheme / 'xai'
            if not xai_dir.is_dir():
                continue
            for task in TASKS:
                masks = load_masks(xai_dir, task)
                if len(masks) < 2:
                    continue
                key = {'variant': v, 'scheme': scheme, 'task': task, 'participants': len(masks)}
                p = stability(masks, q)
                PART += [{**key, **r} for r in p.to_dict('records')]
                STAB.append({**key, 'graphs': int(p.graphs.sum()), 'repetitions': int(p.repetitions.max()), **base,
                             'stability_shd': p.stability_shd.mean(), 'stability_jaccard': p.stability_jaccard.mean(),
                             'shd_minus_random': p.stability_shd.mean() - base['shd_random']})
                CONS.append({**key, **base, **consistency(masks, q)})
                print(f"{v:24s} {scheme:11s} {task}  SHD {STAB[-1]['stability_shd']:.2f} (random {base['shd_random']:.2f})"
                      f"  Jaccard {STAB[-1]['stability_jaccard']:.3f} (random {base['jaccard_random']:.3f})")

    stab, cons = pd.DataFrame(STAB), pd.DataFrame(CONS)
    stab.to_csv(out / 'stability_shd.csv', index=False)
    pd.DataFrame(PART).to_csv(out / 'stability_shd_participants.csv', index=False)
    cons.to_csv(out / 'consistency_shd.csv', index=False)

    vt_path = ROOT / args.variant_table
    if vt_path.exists() and q == 8:
        vt = pd.read_csv(vt_path)[['variant', 'scheme', 'task', 'stability', 'jaccard_same_class', 'jaccard_diff_class']]
        vt = vt.rename(columns={'scheme': 'scheme_vt'})
        vt['scheme'] = vt.scheme_vt.map({'participant': 'participant', 'question': 'question'}).fillna(vt.scheme_vt)
        chk = stab[['variant', 'scheme', 'task', 'stability_jaccard']].merge(
            cons[['variant', 'scheme', 'task', 'jaccard_same_class', 'jaccard_diff_class']], on=['variant', 'scheme', 'task'])
        chk = chk.merge(vt.drop(columns='scheme_vt'), on=['variant', 'scheme', 'task'], suffixes=('_here', '_table'))
        chk['max_abs_diff'] = np.nanmax(np.abs(np.c_[chk.stability_jaccard - chk.stability,
                                                     chk.jaccard_same_class_here - chk.jaccard_same_class_table,
                                                     chk.jaccard_diff_class_here - chk.jaccard_diff_class_table]), axis=1)
        chk.to_csv(out / 'check_against_variant_table.csv', index=False)
        print(f'Check against variant table: {len(chk)} rows, largest difference {np.nanmax(chk.max_abs_diff):.2e}')
    print(f'Written to {out}')


if __name__ == '__main__':
    main()
