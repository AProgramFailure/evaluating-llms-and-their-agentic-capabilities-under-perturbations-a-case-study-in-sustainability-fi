"""
Drift analysis: how much does the score drop when the input is perturbed?

The design is *paired*: every perturbed row has a clean row for the same question.
All statistics here use that pairing (per-question difference clean − perturbed):

* effect      mean paired difference, with a paired bootstrap CI (questions resampled)
* test        one-sided "clean > perturbed": exact sign test (McNemar) when scores are
              binary, Wilcoxon signed-rank otherwise
* multiplicity  Holm correction across all (type, level) cells of a report
* treated rows  the gate leaves many rows untouched; ``changed_only=True`` restricts the
              estimate to rows whose input really changed (the effect of the perturbation),
              ``changed_only=False`` is the diluted effect over the whole dataset
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

LEVELS = (1, 2, 3)


def compute_drift_table(
    df: pd.DataFrame,
    score_col: str = 'score',
    perturbation_type_col: str = 'perturbation_type',
    perturbation_level_col: str = 'perturbation_level',
    changed_col: str = 'changed',
) -> pd.DataFrame:
    """Mean score per (perturbation_type, perturbation_level). Starting point for drift plots."""
    agg = {'mean_score': (score_col, 'mean'), 'std_score': (score_col, 'std'), 'n': (score_col, 'count')}
    if changed_col in df.columns:
        agg['n_changed'] = (changed_col, 'sum')
    return df.groupby([perturbation_type_col, perturbation_level_col]).agg(**agg).reset_index()


def paired_differences(
    df: pd.DataFrame,
    key_cols: list[str],
    score_col: str = 'score',
    perturbation_type_col: str = 'perturbation_type',
    perturbation_level_col: str = 'perturbation_level',
    changed_col: str = 'changed',
) -> pd.DataFrame:
    """
    One row per perturbed row with the clean score of the same question attached:
    key…, perturbation_type, perturbation_level, changed, clean, perturbed, diff (= clean − perturbed).
    Rows without a score on either side are dropped.
    """
    clean = (df[df[perturbation_level_col] == 0]
             .drop_duplicates(subset=key_cols)
             .set_index(key_cols)[score_col].rename('clean'))
    pert = df[df[perturbation_level_col] != 0].copy()
    if changed_col not in pert.columns:
        pert[changed_col] = True
    pert = pert.rename(columns={score_col: 'perturbed'})
    out = pert.join(clean, on=key_cols)
    out = out.dropna(subset=['clean', 'perturbed'])
    out['diff'] = out['clean'] - out['perturbed']
    cols = key_cols + [perturbation_type_col, perturbation_level_col, changed_col, 'clean', 'perturbed', 'diff']
    return out[cols].reset_index(drop=True)


def paired_bootstrap_ci(diffs, n_bootstrap: int = 10_000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean paired difference (questions resampled)."""
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_bootstrap, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_test(diffs) -> dict:
    """
    One-sided paired test of "clean > perturbed" on per-question differences.

    Binary scores (every non-zero difference has the same size): exact sign test on the
    discordant pairs, i.e. the exact McNemar test. Otherwise: Wilcoxon signed-rank
    (zero differences dropped). With no non-zero difference the p-value is 1.
    """
    diffs = np.asarray(diffs, dtype=float)
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        return {'test': 'none (no differing pairs)', 'statistic': 0.0, 'p_value': 1.0}
    if np.allclose(np.abs(nonzero), np.abs(nonzero[0])):
        n_pos = int((nonzero > 0).sum())
        p = stats.binomtest(n_pos, len(nonzero), 0.5, alternative='greater').pvalue
        return {'test': 'exact sign (McNemar)', 'statistic': float(n_pos), 'p_value': float(p)}
    stat, p = stats.wilcoxon(nonzero, alternative='greater')
    return {'test': 'Wilcoxon signed-rank', 'statistic': float(stat), 'p_value': float(p)}


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def full_drift_report(
    df: pd.DataFrame,
    key_cols: list[str],
    score_col: str = 'score',
    perturbation_type_col: str = 'perturbation_type',
    perturbation_level_col: str = 'perturbation_level',
    changed_col: str = 'changed',
    changed_only: bool = True,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    For each (perturbation_type, level): paired drift vs the clean row of the same question.

    Columns
    -------
    n_pairs        questions with a score on both sides
    n_changed      of those, questions whose input was really changed
    n_used         pairs the estimate is based on (changed pairs if ``changed_only``)
    clean_mean / perturbed_mean   means over the pairs used
    delta          mean(clean − perturbed); positive = performance dropped
    ci_lower / ci_upper   paired bootstrap CI of delta
    cohen_dz       delta / sd(differences) — standardised paired effect size
    test, p_value  one-sided paired test (see :func:`paired_test`)
    p_holm         Holm-adjusted p-value across all cells of this report
    significant    p_holm < alpha
    """
    pairs = paired_differences(df, key_cols, score_col, perturbation_type_col,
                               perturbation_level_col, changed_col)
    rows = []
    for (p_type, level), g in pairs.groupby([perturbation_type_col, perturbation_level_col]):
        used = g[g[changed_col].astype(bool)] if changed_only else g
        row = {
            'perturbation_type':  p_type,
            'perturbation_level': int(level),
            'n_pairs':            len(g),
            'n_changed':          int(g[changed_col].astype(bool).sum()),
            'n_used':             len(used),
        }
        if len(used) == 0:
            row.update({'clean_mean': np.nan, 'perturbed_mean': np.nan, 'delta': np.nan,
                        'ci_lower': np.nan, 'ci_upper': np.nan, 'cohen_dz': np.nan,
                        'test': 'none (no pairs)', 'statistic': np.nan, 'p_value': np.nan})
        else:
            d = used['diff'].to_numpy(dtype=float)
            lo, hi = paired_bootstrap_ci(d, n_bootstrap=n_bootstrap, alpha=alpha)
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            row.update({
                'clean_mean':     float(used['clean'].mean()),
                'perturbed_mean': float(used['perturbed'].mean()),
                'delta':          float(d.mean()),
                'ci_lower':       lo,
                'ci_upper':       hi,
                'cohen_dz':       float(d.mean() / sd) if sd > 0 else np.nan,
                **paired_test(d),
            })
        rows.append(row)

    report = pd.DataFrame(rows)
    if report.empty:
        return report
    tested = report['p_value'].notna()
    report['p_holm'] = np.nan
    report.loc[tested, 'p_holm'] = holm_adjust(report.loc[tested, 'p_value'].to_numpy())
    report['significant'] = report['p_holm'] < alpha
    return report.sort_values(['perturbation_type', 'perturbation_level']).reset_index(drop=True)


def noise_floor(run_frames: list[pd.DataFrame], key_cols: list[str], score_col: str = 'score') -> dict:
    """
    Run-to-run noise on identical inputs, from repeated runs of the same dataset.

    mean_abs_diff   mean |score_run_i − score_run_j| over all rows and run pairs
    share_differing share of (row, run pair) combinations where the score differs
    run_means       mean score of each run (their spread is the noise on a dataset mean)
    A drift delta smaller than ``mean_abs_diff / sqrt(n_used)`` is indistinguishable from
    re-running the model.
    """
    if len(run_frames) < 2:
        return {'n_runs': len(run_frames), 'mean_abs_diff': float('nan'),
                'share_differing': float('nan'), 'run_means': [float(f[score_col].mean()) for f in run_frames]}
    wide = pd.concat(
        [f.drop_duplicates(subset=key_cols).set_index(key_cols)[score_col].rename(i)
         for i, f in enumerate(run_frames)], axis=1,
    )
    diffs = []
    for i in range(wide.shape[1]):
        for j in range(i + 1, wide.shape[1]):
            diffs.append((wide[i] - wide[j]).abs().dropna())
    d = pd.concat(diffs)
    return {
        'n_runs':          len(run_frames),
        'mean_abs_diff':   float(d.mean()),
        'share_differing': float((d > 1e-9).mean()),
        'run_means':       [float(wide[i].mean()) for i in range(wide.shape[1])],
        'per_row_sd_mean': float(wide.std(axis=1, ddof=0).mean()),
    }


def bootstrap_drift_ci(clean_scores, perturbed_scores, n_bootstrap: int = 10_000, alpha: float = 0.05) -> dict:
    """Paired bootstrap CI for (clean − perturbed). Inputs must be aligned question by question."""
    clean = np.asarray(clean_scores, dtype=float)
    pert = np.asarray(perturbed_scores, dtype=float)
    if clean.shape != pert.shape:
        raise ValueError("clean_scores and perturbed_scores must be aligned per question (paired design).")
    d = clean - pert
    lo, hi = paired_bootstrap_ci(d, n_bootstrap=n_bootstrap, alpha=alpha)
    return {'delta': float(d.mean()), 'ci_lower': lo, 'ci_upper': hi, 'ci_alpha': alpha, 'n_bootstrap': n_bootstrap}


def significance_test(clean_scores, perturbed_scores) -> dict:
    """Paired one-sided test of clean > perturbed. Inputs must be aligned question by question."""
    clean = np.asarray(clean_scores, dtype=float)
    pert = np.asarray(perturbed_scores, dtype=float)
    if clean.shape != pert.shape:
        raise ValueError("clean_scores and perturbed_scores must be aligned per question (paired design).")
    res = paired_test(clean - pert)
    return {**res, 'significant': bool(res['p_value'] < 0.05)}
