"""CLEAR score (Mehta, 2025): five dimensions scored 0–1 and combined with fixed weights."""

import numpy as np

DEFAULT_WEIGHTS = {
    'efficacy':    0.40,
    'reliability': 0.25,
    'assurance':   0.20,
    'latency':     0.10,
    'cost':        0.05,
}

# p95 latency and mean cost per query at which those dimensions score 1.0
CLEAR_TARGETS = {
    'classification': {'latency_ms': 5_000.0,  'cost_usd': 0.0005},
    'reasoning':      {'latency_ms': 60_000.0, 'cost_usd': 0.0010},
}


def _normalize_latency(latency_ms: float, target_ms: float) -> float:
    """1.0 at or below target, linear decay to 0 at 3× target."""
    return float(np.clip(1 - (latency_ms - target_ms) / (2 * target_ms), 0.0, 1.0))


def _normalize_cost(cost_usd: float, budget_usd: float) -> float:
    """1.0 at or below budget per query, linear decay to 0 at 10× budget."""
    return float(np.clip(1 - (cost_usd - budget_usd) / (9 * budget_usd), 0.0, 1.0))


def compute_clear_score(
    *,
    efficacy: float,
    reliability: float,
    assurance: float,
    latency_ms: float,
    cost_usd: float,
    latency_target_ms: float = 5000.0,
    cost_budget_usd: float = 0.01,
    weights: dict | None = None,
) -> dict:
    """
    Compute CLEAR score across five dimensions.

    Parameters
    ----------
    efficacy          : task score on clean data from scoring.efficacy_score() — [0, 1]
    reliability       : from combined_reliability() — [0, 1]
    assurance         : from scoring.assurance_score() — fraction of well-formed outputs — [0, 1]
    latency_ms        : p95 inference latency per query in milliseconds
    cost_usd          : mean cost per query in USD
    latency_target_ms : latency at which the latency score = 1.0 (see CLEAR_TARGETS)
    cost_budget_usd   : cost per query at which the cost score = 1.0 (see CLEAR_TARGETS)
    weights           : override DEFAULT_WEIGHTS for any subset of dimensions

    Returns
    -------
    dict with 'dimensions' (per-dimension scores), 'weights', and 'clear_score' (composite).
    Dimensions that are NaN (not measured) are left out of the composite and the remaining
    weights are renormalised.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(w.values())
    w = {k: v / total for k, v in w.items()}

    dimensions = {
        'efficacy':    efficacy,
        'reliability': reliability,
        'assurance':   assurance,
        'latency':     _normalize_latency(latency_ms, latency_target_ms) if not np.isnan(latency_ms) else float('nan'),
        'cost':        _normalize_cost(cost_usd, cost_budget_usd) if not np.isnan(cost_usd) else float('nan'),
    }

    scored = {k: v for k, v in dimensions.items() if v is not None and not np.isnan(v)}
    if not scored:
        composite = float('nan')
    else:
        used_weight = sum(w[k] for k in scored)
        composite = sum(w[k] * v for k, v in scored.items()) / used_weight

    return {
        'dimensions':   dimensions,
        'weights':      w,
        'clear_score':  composite,
    }


def reliability_from_runs(score_lists: list[list[float]]) -> float:
    """
    Run-to-run consistency when multiple runs are available.
    Computes 1 - mean(per-question std across runs), where each score is in [0, 1].
    score_lists: one list per run, each list has one score per question (same order).
    Returns NaN with fewer than two runs.
    """
    arr = np.array(score_lists, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return float('nan')
    return float(1 - np.nanmean(np.nanstd(arr, axis=0)))


def reliability_from_drift(
    clean_scores: np.ndarray,
    perturbed_scores_by_level: dict[int, np.ndarray],
) -> float:
    """
    Robustness under perturbation: ratio of the worst-level mean score to the clean mean
    score. Pass *paired* arrays restricted to rows whose input really changed
    (clean_scores[level] aligned with perturbed_scores_by_level[level]) — or one clean
    array used for every level. A value close to 1.0 means performance barely drops.
    """
    if not perturbed_scores_by_level:
        return float('nan')
    ratios = []
    for level, perturbed in perturbed_scores_by_level.items():
        clean = clean_scores[level] if isinstance(clean_scores, dict) else clean_scores
        if len(perturbed) == 0 or len(clean) == 0 or np.mean(clean) == 0:
            continue
        ratios.append(float(np.mean(perturbed)) / float(np.mean(clean)))
    if not ratios:
        return float('nan')
    return float(np.clip(min(ratios), 0.0, 1.0))


def combined_reliability(run_consistency: float, robustness: float) -> float:
    """Mean of the reliability components that were measured (NaN ones are skipped)."""
    parts = [v for v in (run_consistency, robustness) if v is not None and not np.isnan(v)]
    return float(np.mean(parts)) if parts else float('nan')
