"""Analysis of the committed results (CPU only; used by notebooks/04_analysis.ipynb).

Everything here works from the files the training notebooks write into results/<run>/:
robustness_per_seed.csv, training_per_seed.csv, extended_*.csv, family_*.csv, pooling_weights.npz and
predictions/*.npz (the predicted class of every test spectrum under every condition).

Statistics: paired bootstrap over seeds and test spectra. In every bootstrap replicate the same test
spectra are drawn for all models (pairing by spectrum) and, when the compared runs have the same seeds,
the same seed indices are drawn for all of them (pairing by seed index). The proposal's 95% intervals are
the 2.5th and 97.5th percentiles of the replicates.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import degradations as D
import scenarios as S

# ---------------------------------------------------------------------------------------------------
# Isolates: names, genus and empiric antibiotic group (config.py of the Bacteria-ID repository)
# ---------------------------------------------------------------------------------------------------
STRAINS = {0: 'C. albicans', 1: 'C. glabrata', 2: 'K. aerogenes', 3: 'E. coli 1', 4: 'E. coli 2', 5: 'E. faecium',
           6: 'E. faecalis 1', 7: 'E. faecalis 2', 8: 'E. cloacae', 9: 'K. pneumoniae 1', 10: 'K. pneumoniae 2',
           11: 'P. mirabilis', 12: 'P. aeruginosa 1', 13: 'P. aeruginosa 2', 14: 'MSSA 1', 15: 'MSSA 3',
           16: 'MRSA 1 (isogenic)', 17: 'MRSA 2', 18: 'MSSA 2', 19: 'S. enterica', 20: 'S. epidermidis',
           21: 'S. lugdunensis', 22: 'S. marcescens', 23: 'S. pneumoniae 2', 24: 'S. pneumoniae 1', 25: 'S. sanguinis',
           26: 'Group A Strep.', 27: 'Group B Strep.', 28: 'Group C Strep.', 29: 'Group G Strep.'}
ATCC_GROUPINGS = {3: 0, 4: 0, 9: 0, 10: 0, 2: 0, 8: 0, 11: 0, 22: 0, 12: 2, 13: 2, 14: 3, 18: 3, 15: 3, 20: 3, 21: 3,
                  16: 3, 17: 3, 23: 4, 24: 4, 26: 5, 27: 5, 28: 5, 29: 5, 25: 5, 6: 5, 7: 5, 5: 6, 19: 1, 0: 7, 1: 7}
ANTIBIOTICS = {0: 'Meropenem', 1: 'Ciprofloxacin', 2: 'TZP', 3: 'Vancomycin', 4: 'Ceftriaxone', 5: 'Penicillin',
               6: 'Daptomycin', 7: 'Caspofungin'}
GENUS = {0: 'Candida', 1: 'Candida', 2: 'Klebsiella', 3: 'Escherichia', 4: 'Escherichia', 5: 'Enterococcus',
         6: 'Enterococcus', 7: 'Enterococcus', 8: 'Enterobacter', 9: 'Klebsiella', 10: 'Klebsiella', 11: 'Proteus',
         12: 'Pseudomonas', 13: 'Pseudomonas', 14: 'Staphylococcus', 15: 'Staphylococcus', 16: 'Staphylococcus',
         17: 'Staphylococcus', 18: 'Staphylococcus', 19: 'Salmonella', 20: 'Staphylococcus', 21: 'Staphylococcus',
         22: 'Serratia', 23: 'Streptococcus', 24: 'Streptococcus', 25: 'Streptococcus', 26: 'Streptococcus',
         27: 'Streptococcus', 28: 'Streptococcus', 29: 'Streptococcus'}
GROUP_OF = np.array([ATCC_GROUPINGS[i] for i in range(30)])
GENUS_ID = pd.factorize(pd.Series([GENUS[i] for i in range(30)]))[0]

RAMAN_BANDS = {785: 'DNA/RNA', 1003: 'phenylalanine', 1450: 'CH2 (lipids/proteins)', 1655: 'amide I'}


# ---------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------
class RunResults:
    """Everything one training notebook wrote for one run (results/<name>/)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.name = self.folder.name

        def read(name):
            path = self.folder / name
            return pd.read_csv(path) if path.exists() else None
        self.standard = read('robustness_per_seed.csv')
        self.training = read('training_per_seed.csv')
        self.extended = read('extended_per_seed.csv')
        self.family = read('family_training_per_seed.csv')
        self.family_scen = read('family_scen_per_seed.csv')
        first = self.standard.iloc[0] if self.standard is not None else None
        self.model = first['model'] if first is not None else None
        self.recipe = first['recipe'] if first is not None else None

    def seeds(self, training, prefix=''):
        """Seeds that have predictions for this training regime."""
        pattern = f'{prefix}{training}_seed*.npz'
        return sorted(int(p.stem.split('_seed')[-1]) for p in (self.folder / 'predictions').glob(pattern))

    def predictions(self, training, prefix=''):
        """(seeds, condition names, predictions (n_seeds, n_conditions, n_test), y_test)."""
        seeds = self.seeds(training, prefix)
        if not seeds:
            raise FileNotFoundError(f'{self.name}: no predictions for {prefix}{training}')
        arrays, names, y = [], None, None
        for seed in seeds:
            with np.load(self.folder / 'predictions' / f'{prefix}{training}_seed{seed}.npz') as f:
                arrays.append(f['predictions'])
                names, y = list(f['conditions']), f['y_test']
        return seeds, names, np.stack(arrays), y

    def correct(self, training, extended=False):
        """Correctness (n_seeds, n_conditions, n_test) on the standard conditions, plus the extended suite if asked."""
        seeds, names, preds, y = self.predictions(training)
        if extended:
            seeds_x, names_x, preds_x, _ = self.predictions(training, prefix='extended_')
            assert seeds_x == seeds
            names, preds = names + names_x, np.concatenate([preds, preds_x], axis=1)
        return seeds, names, preds == y[None, None, :]


def load_results(results_dir):
    runs = {}
    for folder in sorted(Path(results_dir).iterdir()):
        if folder.is_dir() and (folder / 'robustness_per_seed.csv').exists() and 'quicktest' not in folder.name:
            runs[folder.name] = RunResults(folder)
    return runs


def select_recipes(runs, models=('baseline', 'ramanconformer', 'first_proposed')):
    """Per architecture, the recipe with the highest mean clean validation accuracy; exact tie -> 'adam'."""
    rows = []
    for run in runs.values():
        if run.training is not None and run.model in models:
            rows.append({'model': run.model, 'recipe': run.recipe, 'run': run.name, 'n_seeds': len(run.training),
                         'val_accuracy_mean': run.training['clean_val_accuracy'].mean(),
                         'val_accuracy_std': run.training['clean_val_accuracy'].std()})
    table = pd.DataFrame(rows)
    if table.empty:
        return table, {}
    ranked = table.assign(_tie=(table['recipe'] != 'adam').astype(int)).sort_values(
        ['model', 'val_accuracy_mean', '_tie'], ascending=[True, False, True])
    chosen = ranked.groupby('model').head(1)
    table['selected'] = table['run'].isin(chosen['run'])
    return table, dict(zip(chosen['model'], chosen['run']))


# ---------------------------------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------------------------------
class Bootstrap:
    """Paired bootstrap over seeds and test spectra.

    `arms`: {label: (condition names, correct array (n_seeds, n_conditions, n_test))}. All arms share the test
    spectra. A replicate draws the test spectra once for all arms and the seed indices once for all arms that
    have the same number of seeds."""

    def __init__(self, arms, n_boot=2000, seed=0):
        self.arms = arms
        self.n_boot = n_boot
        rng = np.random.default_rng(seed)
        n_test = next(iter(arms.values()))[1].shape[2]
        assert all(a[1].shape[2] == n_test for a in arms.values())
        self.spectrum_weights = (rng.multinomial(n_test, np.full(n_test, 1 / n_test), size=n_boot).T / n_test).astype(np.float32)
        self.seed_weights = {}
        for n_seeds in {a[1].shape[0] for a in arms.values()}:
            self.seed_weights[n_seeds] = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=n_boot) / n_seeds
        self._cache = {}

    def _per_condition(self, label):
        # (n_seeds, n_conditions, n_boot) accuracy of every seed and condition in every replicate
        if label not in self._cache:
            names, correct = self.arms[label]
            s, k, n = correct.shape
            boot = (correct.reshape(s * k, n).astype(np.float32) @ self.spectrum_weights).reshape(s, k, self.n_boot)
            self._cache[label] = (correct.mean(axis=2), boot)
        return self._cache[label]

    def metric(self, label, condition_weights):
        """Point estimate and replicates of sum_k w_k * accuracy_k (mean over seeds), in percent."""
        names, correct = self.arms[label]
        w = np.array([condition_weights.get(name, 0.0) for name in names])
        if w.sum() == 0:
            raise KeyError(f'{label}: none of the requested conditions are present')
        point, boot = self._per_condition(label)
        estimate = 100 * float((point @ w).mean())
        per_seed = np.einsum('k,skb->sb', w, boot)                   # (n_seeds, n_boot)
        replicates = 100 * np.einsum('bs,sb->b', self.seed_weights[correct.shape[0]], per_seed)
        return estimate, replicates

    def contrast(self, terms, condition_weights):
        """terms: {label: coefficient}. Returns estimate, 95% interval and two-sided bootstrap p-value."""
        estimate, replicates = 0.0, 0.0
        for label, coefficient in terms.items():
            e, r = self.metric(label, condition_weights)
            estimate, replicates = estimate + coefficient * e, replicates + coefficient * r
        low, high = np.percentile(replicates, [2.5, 97.5])
        p = 2 * min((replicates <= 0).mean(), (replicates >= 0).mean())
        return {'estimate': estimate, 'ci_low': low, 'ci_high': high, 'p_bootstrap': min(1.0, p)}


def standard_condition_weights():
    """Weights on the 17 standard conditions: clean, training-range mean (12), held-out mean (4), per family."""
    clean = {'clean': 1.0}
    training_range, heldout, per_family = {}, {}, {}
    for family, severities, held in D.DEGRADATION_PLAN:
        for s in severities:
            training_range[f'{family}_{s}'] = 1 / 12
        heldout[f'{family}_{held}'] = 1 / 4
        per_family[f'{family} (training range)'] = {f'{family}_{s}': 1 / len(severities) for s in severities}
        per_family[f'{family} (held out)'] = {f'{family}_{held}': 1.0}
    return {'clean': clean, 'training_range_mean': training_range, 'heldout_mean': heldout, **per_family}


def verdict(row, positive=True):
    if row['ci_low'] > 0:
        return 'positive (95% CI excludes 0)'
    if row['ci_high'] < 0:
        return 'negative (95% CI excludes 0)'
    return 'not distinguishable from 0'


def two_by_two_tests(runs, selected, n_boot=2000):
    """Architecture effects, training effects and their interaction with 95% bootstrap intervals,
    and the proposal's hypotheses H1-H3."""
    base, rc = runs[selected['baseline']], runs[selected['ramanconformer']]
    arms = {}
    for tag, run in [('base', base), ('rc', rc)]:
        for training, short in [('clean', 'clean'), ('degradation_aware', 'aug')]:
            _, names, correct = run.correct(training)
            arms[f'{tag}_{short}'] = (names, correct)
    boot = Bootstrap(arms, n_boot=n_boot)
    weights = standard_condition_weights()
    contrasts = {
        'architecture effect, clean training (RC - base)': {'rc_clean': 1, 'base_clean': -1},
        'architecture effect, degradation-aware (RC - base)': {'rc_aug': 1, 'base_aug': -1},
        'training effect, baseline (aug - clean)': {'base_aug': 1, 'base_clean': -1},
        'training effect, RamanConformer (aug - clean)': {'rc_aug': 1, 'rc_clean': -1},
        'interaction (architecture x training)': {'rc_aug': 1, 'base_aug': -1, 'rc_clean': -1, 'base_clean': 1},
        'RC + aug vs baseline clean (both changes)': {'rc_aug': 1, 'base_clean': -1},
    }
    rows = []
    for metric, w in weights.items():
        for name, terms in contrasts.items():
            rows.append({'metric': metric, 'contrast': name, **boot.contrast(terms, w)})
    for label in arms:
        for metric in ['clean', 'training_range_mean', 'heldout_mean']:
            e, r = boot.metric(label, weights[metric])
            rows.append({'metric': metric, 'contrast': f'level: {label}', 'estimate': e,
                         'ci_low': np.percentile(r, 2.5), 'ci_high': np.percentile(r, 97.5), 'p_bootstrap': np.nan})
    table = pd.DataFrame(rows)
    table['result'] = [verdict(r) if not r['contrast'].startswith('level') else '' for _, r in table.iterrows()]

    def get(metric, contrast):
        return table[(table['metric'] == metric) & (table['contrast'] == contrast)].iloc[0]

    h = []
    a = get('training_range_mean', 'architecture effect, clean training (RC - base)')
    c = get('clean', 'architecture effect, clean training (RC - base)')
    h.append({'hypothesis': 'H1: in the clean regime, RamanConformer loses less accuracy under degradation '
                            '(training-range mean higher, 95% CI > 0) with at most 1.0 point lower clean accuracy',
              'evidence': f"training-range mean {a['estimate']:+.2f} [{a['ci_low']:+.2f}, {a['ci_high']:+.2f}]; "
                          f"clean {c['estimate']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]",
              'supported': bool(a['ci_low'] > 0 and c['estimate'] >= -1.0)})
    rows_h2 = []
    for arm, name in [('baseline', 'training effect, baseline (aug - clean)'),
                      ('RamanConformer', 'training effect, RamanConformer (aug - clean)')]:
        tr, ho = get('training_range_mean', name), get('heldout_mean', name)
        rows_h2.append((arm, tr, ho))
    h.append({'hypothesis': 'H2: degradation-aware training helps both networks (training-range gain, 95% CI > 0), '
                            'but less at held-out severities (held-out gain < training-range gain)',
              'evidence': '; '.join(f"{arm}: training range {tr['estimate']:+.2f} [{tr['ci_low']:+.2f}, {tr['ci_high']:+.2f}], "
                                    f"held out {ho['estimate']:+.2f} [{ho['ci_low']:+.2f}, {ho['ci_high']:+.2f}]"
                                    for arm, tr, ho in rows_h2),
              'supported': bool(all(tr['ci_low'] > 0 and ho['estimate'] < tr['estimate'] for _, tr, ho in rows_h2))})
    i_tr = get('training_range_mean', 'interaction (architecture x training)')
    arch_aug = get('training_range_mean', 'architecture effect, degradation-aware (RC - base)')
    h.append({'hypothesis': 'H3: the architecture gain and the training gain are complementary: the architecture still '
                            'helps with degradation-aware training (95% CI > 0) and the interaction is not negative',
              'evidence': f"architecture effect with aug {arch_aug['estimate']:+.2f} [{arch_aug['ci_low']:+.2f}, {arch_aug['ci_high']:+.2f}]; "
                          f"interaction {i_tr['estimate']:+.2f} [{i_tr['ci_low']:+.2f}, {i_tr['ci_high']:+.2f}]",
              'supported': bool(arch_aug['ci_low'] > 0 and i_tr['ci_high'] >= 0)})
    return table, pd.DataFrame(h)


# ---------------------------------------------------------------------------------------------------
# Extended suite: curves, area under the curve, tolerance
# ---------------------------------------------------------------------------------------------------
def curve_table(run, training):
    """Mean accuracy per (family, severity) on the extended suite, averaged over draws, per seed."""
    x = run.extended[run.extended['training'] == training]
    return (x.groupby(['group', 'family', 'severity', 'seed'])['accuracy_percent'].mean()
            .groupby(['group', 'family', 'severity']).agg(['mean', 'std']).reset_index())


def _numeric(series):
    return pd.to_numeric(series, errors='coerce')


def auc_weights(names, group, family):
    """Condition weights giving the normalized area under the accuracy-vs-severity curve (trapezoid rule,
    averaged over draws): the mean accuracy over the severity range."""
    specs = [s for s in S.condition_specs((group,)) if s['family'] == family and s['condition'] in set(names)]
    severities = sorted({s['severity'] for s in specs})
    if len(severities) < 2:
        return {}
    x = np.array(severities)
    trapezoid = np.zeros(len(x))
    trapezoid[:-1] += np.diff(x) / 2
    trapezoid[1:] += np.diff(x) / 2
    trapezoid /= x[-1] - x[0]
    weights = {}
    for severity, w in zip(x, trapezoid):
        same = [s['condition'] for s in specs if s['severity'] == severity]
        for name in same:
            weights[name] = w / len(same)
    return weights


def tolerance(severities, accuracy, clean_accuracy, fraction=0.9):
    """Largest severity at which accuracy is still >= fraction x clean accuracy (linear interpolation);
    inf if never below, the first severity if already below there."""
    threshold = fraction * clean_accuracy
    below = np.nonzero(accuracy < threshold)[0]
    if len(below) == 0:
        return np.inf
    j = below[0]
    if j == 0:
        return severities[0]
    x0, x1, y0, y1 = severities[j - 1], severities[j], accuracy[j - 1], accuracy[j]
    return x0 + (y0 - threshold) * (x1 - x0) / (y0 - y1)


def robustness_profile(runs, labels, n_boot=1000):
    """For each run/training: per family, normalized AUC (95% CI) and the 90%-of-clean tolerance (95% CI).

    `labels`: {display label: (run name, training)}."""
    arms = {}
    for label, (run_name, training) in labels.items():
        _, names, correct = runs[run_name].correct(training, extended=True)
        arms[label] = (names, correct)
    boot = Bootstrap(arms, n_boot=n_boot)
    rows = []
    for label, (names, correct) in arms.items():
        clean_e, clean_r = boot.metric(label, {'clean': 1.0})
        for group, family in [('grid', 'noise'), ('grid', 'broadening'), ('grid', 'shift'), ('grid', 'sampling'),
                              ('pure_shift', 'pure_shift'), ('poisson', 'poisson')]:
            w = auc_weights(names, group, family)
            if not w:
                continue
            e, r = boot.metric(label, w)
            specs = [s for s in S.condition_specs((group,)) if s['family'] == family and s['condition'] in set(names)]
            severities = np.array(sorted({s['severity'] for s in specs}))
            curve_e, curve_r = [], []
            for sev in severities:
                same = {s['condition']: 1 / sum(t['severity'] == sev for t in specs) for s in specs if s['severity'] == sev}
                ce, cr = boot.metric(label, same)
                curve_e.append(ce)
                curve_r.append(cr)
            curve_e, curve_r = np.array(curve_e), np.array(curve_r)
            if family == 'pure_shift':
                severities_cm = severities * D.base_delta
            else:
                severities_cm = severities
            tol = tolerance(severities_cm, curve_e, clean_e)
            tol_r = np.array([tolerance(severities_cm, curve_r[:, b], clean_r[b]) for b in range(len(clean_r))])
            finite = tol_r[np.isfinite(tol_r)]
            rows.append({'model': label, 'family': family, 'auc_mean_accuracy': e,
                         'auc_ci_low': np.percentile(r, 2.5), 'auc_ci_high': np.percentile(r, 97.5),
                         'tolerance_90pct_of_clean': tol,
                         'tolerance_ci_low': np.percentile(finite, 2.5) if len(finite) else np.inf,
                         'tolerance_ci_high': np.percentile(finite, 97.5) if len(finite) == len(tol_r) else np.inf,
                         'tolerance_meaning': S.describe(family, tol / D.base_delta if family == 'pure_shift' else tol)
                         if np.isfinite(tol) else 'never drops below 90% of clean in the tested range'})
    return pd.DataFrame(rows)


def plot_curves(runs, labels, path, groups_families=None, title='Accuracy vs. severity (extended suite)'):
    groups_families = groups_families or [('grid', 'noise'), ('grid', 'broadening'), ('grid', 'shift'),
                                          ('grid', 'sampling'), ('pure_shift', 'pure_shift'), ('poisson', 'poisson')]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    for axis, (group, family) in zip(axes.flat, groups_families):
        for label, (run_name, training) in labels.items():
            table = curve_table(runs[run_name], training)
            rows = table[(table['group'] == group) & (table['family'] == family)].copy()
            rows['x'] = _numeric(rows['severity']) * (D.base_delta if family == 'pure_shift' else 1)
            rows = rows.sort_values('x')
            axis.errorbar(rows['x'], rows['mean'], yerr=rows['std'].fillna(0), marker='o', capsize=2,
                          linestyle='-' if training == 'clean' else '--', label=label)
        unit = {'noise': 'r (× native noise)', 'poisson': 'r (× native noise, Poisson)', 'broadening': 'FWHM (cm$^{-1}$)',
                'shift': 'shift (cm$^{-1}$, interpolated)', 'pure_shift': 'shift (cm$^{-1}$, whole points)',
                'sampling': 'sampling interval (cm$^{-1}$)'}[family]
        axis.set_title(family.replace('_', ' '), loc='left')
        axis.set_xlabel(unit)
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.25)
    for axis in axes[:, 0]:
        axis.set_ylabel('Test accuracy (%)')
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', ncol=min(4, len(names)), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(title, y=1.08)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def shift_comparison(runs, labels):
    """Interpolated vs whole-point shift at comparable distances: tests the smoothing explanation."""
    rows = []
    for label, (run_name, training) in labels.items():
        table = curve_table(runs[run_name], training)
        for family, factor in [('shift', 1.0), ('pure_shift', D.base_delta)]:
            part = table[table['family'] == family]
            for _, r in part.iterrows():
                cm = float(r['severity']) * factor
                rows.append({'model': label, 'shift_type': 'interpolated' if family == 'shift' else 'whole points',
                             'shift_cm': cm, 'points': cm / D.base_delta,
                             'fractional_part': abs(cm / D.base_delta - round(cm / D.base_delta)),
                             'accuracy_mean': r['mean'], 'accuracy_std': r['std']})
    return pd.DataFrame(rows).sort_values(['model', 'shift_type', 'shift_cm'])


def scenario_table(runs, labels, n_boot=1000):
    """Accuracy on each real-life scenario (mean over draws and seeds, 95% bootstrap CI)."""
    arms = {}
    for label, (run_name, training) in labels.items():
        _, names, correct = runs[run_name].correct(training, extended=True)
        arms[label] = (names, correct)
    boot = Bootstrap(arms, n_boot=n_boot)
    rows = []
    for scenario_name, profile in S.SCENARIOS.items():
        for label, (names, _) in arms.items():
            w = {n: 1.0 for n in names if n.startswith(f'scenario:scenario_{scenario_name}@')}
            if not w:
                continue
            w = {n: 1 / len(w) for n in w}
            e, r = boot.metric(label, w)
            rows.append({'scenario': scenario_name, 'model': label, 'accuracy': e, 'ci_low': np.percentile(r, 2.5),
                         'ci_high': np.percentile(r, 97.5), 'description': profile['description']})
    return pd.DataFrame(rows)


def scenario_contrasts(runs, pairs, n_boot=2000):
    """pairs: {name: ((run, training) A, (run, training) B)}: A - B on every scenario, 95% CI."""
    arms = {}
    for name, (a, b) in pairs.items():
        for side, (run_name, training) in [('A', a), ('B', b)]:
            _, names, correct = runs[run_name].correct(training, extended=True)
            arms[f'{name}|{side}'] = (names, correct)
    boot = Bootstrap(arms, n_boot=n_boot)
    rows = []
    for name in pairs:
        names = arms[f'{name}|A'][0]
        for scenario_name in S.SCENARIOS:
            w = [n for n in names if n.startswith(f'scenario:scenario_{scenario_name}@')]
            if not w:
                continue
            rows.append({'comparison': name, 'scenario': scenario_name,
                         **boot.contrast({f'{name}|A': 1, f'{name}|B': -1}, {n: 1 / len(w) for n in w})})
    return pd.DataFrame(rows)


def per_family_architecture_gain(runs, selected, n_boot=2000):
    """Item 10: architecture effect (RC - baseline) per family, training range and held out, both regimes."""
    table, _ = two_by_two_tests(runs, selected, n_boot=n_boot)
    keep = table['contrast'].str.startswith('architecture effect')
    return table[keep & table['metric'].str.contains(r'\(')].reset_index(drop=True)


def ablation_tests(runs, full='ramanconformer_adamw', n_boot=2000):
    """Item 16: each ablation minus the full RamanConformer (same recipe), per training regime, on the clean,
    training-range, held-out and per-family metrics, with 95% paired-bootstrap intervals."""
    ablations = [name for name in runs if name.startswith('rc_')]
    weights = standard_condition_weights()
    rows = []
    for training in ('clean', 'degradation_aware'):
        arms = {name: runs[name].correct(training)[1:] for name in [full] + ablations}
        boot = Bootstrap(arms, n_boot=n_boot)
        for name in ablations:
            for metric, w in weights.items():
                rows.append({'ablation': name, 'training': training, 'metric': metric,
                             **boot.contrast({name: 1, full: -1}, w)})
    table = pd.DataFrame(rows)
    table['result'] = [verdict(r) for _, r in table.iterrows()]
    return table


# ---------------------------------------------------------------------------------------------------
# Single-family and leave-one-family-out training
# ---------------------------------------------------------------------------------------------------
def family_transfer(run):
    """Mean accuracy (over seeds) of each training variant on each test family: training range and held out."""
    frames = [run.standard, run.family] if run.family is not None else [run.standard]
    x = pd.concat(frames, ignore_index=True)
    x = x[x['family'] != 'clean'].copy()
    x['part'] = np.where(x['heldout'].astype(bool), 'held out', 'training range')
    table = x.groupby(['training', 'family', 'part'])['accuracy_percent'].mean().unstack(['family', 'part'])
    order = ['clean', 'degradation_aware'] + [t for t in table.index if t.startswith('fam_only')] + \
            [t for t in table.index if t.startswith('fam_without')]
    table = table.reindex([t for t in order if t in table.index])
    clean = x.groupby('training')['accuracy_percent'].size()
    return table.round(2)


def leave_one_out_summary(run):
    """For each family F: accuracy on F with all four families, without F, with F only, and with none."""
    if run.family is None:
        return pd.DataFrame()
    x = pd.concat([run.standard, run.family], ignore_index=True)
    rows = []
    for family in ['noise', 'broadening', 'shift', 'sampling']:
        part = x[x['family'] == family]
        get = lambda training: part[part['training'] == training]['accuracy_percent'].mean()
        rows.append({'test family': family, 'no augmentation': get('clean'), 'all four families': get('degradation_aware'),
                     f'only this family': get(f'fam_only_{family}'), 'all except this family': get(f'fam_without_{family}')})
    table = pd.DataFrame(rows)
    table['unseen-family transfer (% of the gain kept)'] = 100 * (table['all except this family'] - table['no augmentation']) / \
        (table['all four families'] - table['no augmentation'])
    return table


# ---------------------------------------------------------------------------------------------------
# Voting over several spectra under a fixed time budget
# ---------------------------------------------------------------------------------------------------
def voting_budget(run, training, budget_points=(1, 2, 5, 10, 17, 26), n_trials=4000, seed=0):
    """A sample measured for a fixed total time T (the 2 s of one test spectrum) as N spectra of T/N each.
    With noise variance proportional to 1/exposure, N spectra of T/N have added noise r = sqrt(N - 1).
    For each N, N different test spectra of the same isolate are drawn (each with one of the noise draws)
    and the majority vote (ties broken randomly) is compared with the true isolate."""
    seeds, names, preds, y = run.predictions(training, prefix='extended_')
    _, std_names, std_preds, _ = run.predictions(training)
    rng = np.random.default_rng(seed)
    rows = []
    for n in budget_points:
        r = np.sqrt(n - 1)
        if n == 1:
            pools = [std_preds[:, std_names.index('clean'), :][:, None, :]]
        else:
            wanted = [i for i, name in enumerate(names) if name.startswith(f'grid:noise_{r:g}@')]
            if not wanted:
                continue
            pools = [preds[:, wanted, :]]
        pool = pools[0]                                          # (n_seeds, n_draws, n_test)
        for s_index, s in enumerate(seeds):
            correct = 0
            for t in range(n_trials):
                c = rng.integers(30)
                members = np.nonzero(y == c)[0]
                chosen = rng.choice(members, size=min(n, len(members)), replace=False)
                draws = rng.integers(pool.shape[1], size=len(chosen))
                votes = np.bincount(pool[s_index, draws, chosen], minlength=30).astype(float)
                votes += 0.5 * rng.random(30)                    # random tie-breaking
                correct += int(np.argmax(votes) == c)
            rows.append({'model': run.model, 'recipe': run.recipe, 'training': training, 'seed': s,
                         'spectra_per_sample': n, 'exposure_each_s': S.TEST_EXPOSURE_S / n, 'added_noise_r': r,
                         'accuracy': 100 * correct / n_trials})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------------------------------
def error_structure(run, training, conditions=None):
    """Per condition: accuracy, antibiotic-group accuracy, and the share of errors that stay within the same
    genus or the same antibiotic group (mean over seeds)."""
    seeds, names, preds, y = run.predictions(training)
    rows = []
    for k, name in enumerate(names):
        if conditions is not None and name not in conditions:
            continue
        p = preds[:, k, :]
        wrong = p != y[None, :]
        same_group = GROUP_OF[p] == GROUP_OF[y][None, :]
        same_genus = GENUS_ID[p] == GENUS_ID[y][None, :]
        rows.append({'condition': name, 'accuracy': 100 * (~wrong).mean(),
                     'antibiotic_group_accuracy': 100 * same_group.mean(),
                     'errors_within_genus': 100 * (same_genus & wrong).sum() / max(1, wrong.sum()),
                     'errors_within_antibiotic_group': 100 * (same_group & wrong).sum() / max(1, wrong.sum())})
    return pd.DataFrame(rows)


def per_class_drop(run, training, condition):
    seeds, names, preds, y = run.predictions(training)
    k_clean, k = names.index('clean'), names.index(condition)
    rows = []
    for c in range(30):
        mask = y == c
        rows.append({'isolate': STRAINS[c], 'genus': GENUS[c], 'antibiotic': ANTIBIOTICS[ATCC_GROUPINGS[c]],
                     'clean': 100 * (preds[:, k_clean, mask] == c).mean(),
                     condition: 100 * (preds[:, k, mask] == c).mean()})
    table = pd.DataFrame(rows)
    table['drop'] = table['clean'] - table[condition]
    return table.sort_values('drop', ascending=False)


# ---------------------------------------------------------------------------------------------------
# Attention-pooling maps
# ---------------------------------------------------------------------------------------------------
def attention_analysis(run, path):
    f = np.load(run.folder / 'pooling_weights.npz')
    keys, clean, shifted, centres = list(f['keys']), f['clean'], f['shifted'], f['segment_centre_cm']
    shift_cm = float(f['shift_cm'])
    segment_cm = float(np.diff(centres).mean())
    expected_lag = int(round(shift_cm / segment_cm))
    rows = []
    for i, key in enumerate(keys):
        a, b = clean[i].mean(axis=0), shifted[i].mean(axis=0)
        lags = range(-4, 5)
        corr = {lag: np.corrcoef(np.roll(a, lag)[4:-4], b[4:-4])[0, 1] for lag in lags}
        best = max(corr, key=corr.get)
        top = np.argsort(a)[::-1][:5]
        rows.append({'model': key, 'best_lag_segments': best, 'expected_lag_if_following': expected_lag,
                     'correlation_at_best_lag': corr[best], 'correlation_no_lag': corr[0],
                     'top_segments_cm': ', '.join(f'{centres[t]:.0f}' for t in sorted(top))})
    fig, axes = plt.subplots(len(keys), 1, figsize=(12, 2.2 * len(keys)), sharex=True)
    axes = np.atleast_1d(axes)
    for axis, i in zip(axes, range(len(keys))):
        axis.plot(centres, clean[i].mean(axis=0), label='clean')
        axis.plot(centres, shifted[i].mean(axis=0), label=f'shifted +{shift_cm:.1f} cm$^{{-1}}$', alpha=0.8)
        for band in RAMAN_BANDS:
            axis.axvline(band, color='0.7', linestyle=':')
        axis.set_ylabel(keys[i], rotation=0, ha='right', fontsize=8)
    axes[0].legend(loc='upper right', fontsize=8)
    axes[-1].set_xlabel('Raman shift (cm$^{-1}$); dotted: ' + ', '.join(f'{k} {v}' for k, v in RAMAN_BANDS.items()))
    fig.suptitle('Attention-pooling weight per segment (mean over isolates)')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------------------------------
def cpu_inference_cost(model_names, n_repeats=20, batch=256):
    """Parameters, latency for one spectrum and throughput for a batch, on this machine's CPU (random weights:
    the cost does not depend on the trained values)."""
    import platform
    import torch
    import raman_models as M
    torch.manual_seed(0)
    rows = []
    for name in model_names:
        model = M.build(name).eval()
        one, many = torch.rand(1, 1, 1000), torch.rand(batch, 1, 1000)
        with torch.no_grad():
            for _ in range(3):
                model(one), model(many)
            t = time.perf_counter()
            for _ in range(n_repeats):
                model(one)
            latency = (time.perf_counter() - t) / n_repeats
            t = time.perf_counter()
            for _ in range(max(2, n_repeats // 5)):
                model(many)
            throughput = batch * max(2, n_repeats // 5) / (time.perf_counter() - t)
        rows.append({'model': name, 'parameters': sum(p.numel() for p in model.parameters()),
                     'latency_ms_one_spectrum': 1000 * latency, 'spectra_per_second_batch': throughput,
                     'cpu': platform.processor() or platform.machine(), 'threads': torch.get_num_threads()})
    return pd.DataFrame(rows)
