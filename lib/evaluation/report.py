"""
Reporting helpers shared by the evaluation notebooks of both tracks, so the LLM track
and the agent track are summarised with exactly the same definitions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .clear import (CLEAR_TARGETS, combined_reliability, compute_clear_score,
                    reliability_from_drift, reliability_from_runs)
from .drift import full_drift_report, paired_differences
from .scoring import MCQ_ABSTAIN, assurance_score, efficacy_score

VARIANT = ["perturbation_type", "perturbation_level"]


def mean_ci(values, n_bootstrap: int = 5000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """(mean, lower, upper): percentile bootstrap CI of a mean. NaNs are dropped."""
    v = pd.Series(values).dropna().to_numpy(dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_bootstrap, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def status_table(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Rows per status in each run — failures are reported, not hidden."""
    table = pd.DataFrame({f"run {i + 1}": f["status"].fillna("missing").value_counts() for i, f in enumerate(frames)})
    return table.fillna(0).astype(int)


def run_consistency(frames: list[pd.DataFrame], key_cols: list[str], score_col: str = "score") -> float:
    """1 − mean per-row standard deviation of the score across runs (NaN with one run)."""
    if len(frames) < 2:
        return float("nan")
    wide = pd.concat([f.drop_duplicates(subset=key_cols).set_index(key_cols)[score_col].rename(i)
                      for i, f in enumerate(frames)], axis=1)
    return reliability_from_runs(wide.T.to_numpy())


def robustness(agg: pd.DataFrame, key_cols: list[str], score_col: str = "score") -> float:
    """
    Worst-level ratio perturbed / clean, on rows whose input really changed, paired with
    the clean row of the same question and pooled over perturbation types. NaN when no
    row was changed (nothing to measure).
    """
    pairs = paired_differences(agg, key_cols, score_col)
    pairs = pairs[pairs["changed"].astype(bool)]
    if pairs.empty:
        return float("nan")
    clean = {int(l): g["clean"].to_numpy() for l, g in pairs.groupby("perturbation_level")}
    pert = {int(l): g["perturbed"].to_numpy() for l, g in pairs.groupby("perturbation_level")}
    return reliability_from_drift(clean, pert)


def clear_for_track(
    frames: list[pd.DataFrame],
    agg: pd.DataFrame,
    *,
    key_cols: list[str],
    task: str,
    efficacy_rows: pd.DataFrame,
    pred_col: str = "prediction",
    latency_col: str = "latency_ms",
    cost_col: str = "cost_usd",
    score_col: str = "score",
) -> dict:
    """
    CLEAR score of one track, with one definition for every system:

    efficacy     task score on clean data (``efficacy_rows``: the clean rows to score)
    reliability  mean of run-to-run consistency and robustness on changed rows
    assurance    share of well-formed outputs in the latest run
    latency      p95 latency of the calls the latest run made, against CLEAR_TARGETS[task]
    cost         mean cost of those calls, against CLEAR_TARGETS[task]
    """
    last = frames[-1]
    # a reused row copies its clean row's latency and cost; counting it would weight those calls ~10x
    made = last[~last["reused"].astype(bool)] if "reused" in last.columns else last
    consistency = run_consistency(frames, key_cols + VARIANT, score_col)
    robust = robustness(agg, key_cols, score_col)
    latency = made[latency_col].dropna() if latency_col in made else pd.Series(dtype=float)
    cost = made[cost_col].dropna() if cost_col in made else pd.Series(dtype=float)
    p95 = float(latency.quantile(0.95)) if len(latency) else float("nan")
    mean_cost = float(cost.mean()) if len(cost) else float("nan")
    targets = CLEAR_TARGETS[task]
    result = compute_clear_score(
        efficacy=efficacy_score(efficacy_rows, score_col=score_col),
        reliability=combined_reliability(consistency, robust),
        assurance=assurance_score(last, pred_col=pred_col),
        latency_ms=p95, cost_usd=mean_cost,
        latency_target_ms=targets["latency_ms"], cost_budget_usd=targets["cost_usd"],
    )
    result["components"] = {"run_consistency": consistency, "robustness_changed_rows": robust,
                            "latency_p95_ms": p95, "cost_mean_usd": mean_cost, **targets}
    return result


def drift_reports(agg: pd.DataFrame, key_cols: list[str], n_bootstrap: int = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(treated, diluted): drift on changed rows only, and over all rows."""
    return (full_drift_report(agg, key_cols, changed_only=True, n_bootstrap=n_bootstrap),
            full_drift_report(agg, key_cols, changed_only=False, n_bootstrap=n_bootstrap))


def abstention_table(frame: pd.DataFrame, pred_col: str = "prediction") -> pd.DataFrame:
    """Share of 'Z' answers per perturbation type × level, on changed rows (clean rows for level 0)."""
    f = frame[(frame["perturbation_level"] == 0) | frame["changed"].astype(bool)]
    z = f[pred_col].astype(str).str.upper().eq(MCQ_ABSTAIN)
    return (z.groupby([f["perturbation_type"], f["perturbation_level"]]).mean()
             .unstack("perturbation_level").round(3))


def cfb_subsets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    The CFB question groups that must not be mixed in one mean:

    answerable_with_evidence   real ground truth and extracts in the benchmark — the
                               questions on which answering quality can be measured
    not_available              ground truth is "Not available …" — the right behaviour is
                               to say so; a score here measures abstention, not answering
    answerable_no_evidence     real ground truth but no extracts in the benchmark — cannot
                               be answered from the prompt (LLM track); the agent may still
                               find the answer in the report
    """
    answerable = df["answerable"].astype(bool)
    evidence = df["has_extracts"].astype(bool)
    return {
        "answerable_with_evidence": df[answerable & evidence],
        "not_available":            df[~answerable],
        "answerable_no_evidence":   df[answerable & ~evidence],
    }


def score_by_type(df: pd.DataFrame, type_col: str = "question_type", score_col: str = "score") -> pd.DataFrame:
    """Mean score with bootstrap CI and n, per question type."""
    rows = []
    for qtype, g in df.groupby(type_col):
        m, lo, hi = mean_ci(g[score_col])
        rows.append({type_col: qtype, "n": int(g[score_col].notna().sum()), "mean": m, "ci_lower": lo, "ci_upper": hi})
    return pd.DataFrame(rows, columns=[type_col, "n", "mean", "ci_lower", "ci_upper"]).set_index(type_col)


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, key_cols: list[str], score_col: str = "score",
                      n_bootstrap: int = 10_000) -> dict:
    """
    Paired comparison of two systems on the questions both answered: mean of each, mean
    difference (a − b) with a paired bootstrap CI, and a two-sided Wilcoxon signed-rank test.
    """
    from scipy import stats

    from .drift import paired_bootstrap_ci

    m = (a.drop_duplicates(key_cols).set_index(key_cols)[score_col].rename("a").to_frame()
          .join(b.drop_duplicates(key_cols).set_index(key_cols)[score_col].rename("b"), how="inner").dropna())
    if m.empty:
        return {"n": 0}
    d = (m["a"] - m["b"]).to_numpy()
    lo, hi = paired_bootstrap_ci(d, n_bootstrap=n_bootstrap)
    nonzero = d[d != 0]
    p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    return {"n": int(len(m)), "mean_a": float(m["a"].mean()), "mean_b": float(m["b"].mean()),
            "diff": float(d.mean()), "ci_lower": lo, "ci_upper": hi, "p_value": p}


def save_table(df: pd.DataFrame, path, title: str | None = None, col_width: float = 2.0, fontsize: float = 9,
               show_index: bool = True) -> None:
    """Render a DataFrame as a PNG table (header row dark, alternate rows shaded)."""
    import matplotlib.pyplot as plt

    nr, nc = df.shape
    idx = 1 if show_index else 0
    fig, ax = plt.subplots(figsize=(min(24, col_width * (nc + idx) + 0.4), max(1.5, 0.38 * nr + 1.0)))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    tbl = ax.table(cellText=df.astype(str).values.tolist(), colLabels=df.columns.astype(str).tolist(),
                   rowLabels=df.index.astype(str).tolist() if show_index else None, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(fontsize); tbl.scale(1, 1.3)
    for j in range(nc):
        tbl[0, j].set_facecolor("#2c3e50"); tbl[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(2, nr + 1, 2):
        for j in range(-idx, nc):
            tbl[i, j].set_facecolor("#eaf0fb")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("  ", Path(path).name)
