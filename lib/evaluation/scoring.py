"""Task metrics: MCQ accuracy (abstention kept apart from errors), well-formed outputs and efficacy."""

import numpy as np
import pandas as pd

TASK_EFFICACY_WEIGHTS = {
    'classification': 0.40,
    'extraction':     0.35,
    'reasoning':      0.25,
}

QUESTION_TYPE_NAMES = {
    'PE': 'Pure Extraction',
    'NR': 'Numerical Reasoning',
    'LR': 'Logical Reasoning',
}

# The paper's names, for figures. QUESTION_TYPE_NAMES goes into the judge prompt,
# so it keeps the wording the runs were judged with.
QUESTION_TYPE_LABELS = {
    'PE': 'Point estimate',
    'NR': 'Numerical reasoning',
    'LR': 'Long-form reasoning',
}

QUESTION_TYPE_MAP = {
    'PE':             'extraction',
    'NR':             'reasoning',
    'LR':             'reasoning',
    'MCQ':            'classification',
    'CLASSIFICATION': 'classification',
}

MCQ_OPTIONS = ('A', 'B', 'C', 'D')
MCQ_ABSTAIN = 'Z'
OK_STATUS = 'ok'


def _norm(value) -> str:
    return str(value).strip().upper()


def score_extraction(pred, truth) -> float:
    """Relative error mapped to [0, 1]. 1.0 = perfect, 0.0 = 100% or more off."""
    try:
        pred, truth = float(pred), float(truth)
        if truth == 0:
            return 1.0 if pred == 0 else 0.0
        return float(np.clip(1 - abs(pred - truth) / abs(truth), 0.0, 1.0))
    except (ValueError, TypeError):
        return 0.0


def score_classification(pred, truth) -> float:
    """Exact label match. 1.0 = correct, 0.0 = wrong (an abstention 'Z' is wrong)."""
    return 1.0 if _norm(pred) == _norm(truth) else 0.0


def score_row(
    row: pd.Series,
    pred_col: str = 'prediction',
    truth_col: str = 'ground_truth',
    type_col: str = 'question_type',
) -> float:
    """
    Deterministic score for one row. Only MCQ rows are scored here: open-ended CFB
    answers (PE / NR / LR) are scored by the LLM judge in ``lib.evaluation.judge`` and
    keep the score already present in the row.
    """
    task = QUESTION_TYPE_MAP.get(_norm(row.get(type_col, '')))
    if task == 'classification':
        return score_classification(row.get(pred_col), row.get(truth_col))
    existing = row.get('score', float('nan'))
    return float(existing) if existing is not None and not pd.isna(existing) else float('nan')


def score_dataframe(
    df: pd.DataFrame,
    pred_col: str = 'prediction',
    truth_col: str = 'ground_truth',
    type_col: str = 'question_type',
) -> pd.DataFrame:
    """Add a 'score' column to df. Returns a copy."""
    result = df.copy()
    result['score'] = result.apply(
        lambda row: score_row(row, pred_col=pred_col, truth_col=truth_col, type_col=type_col),
        axis=1,
    )
    return result


def classification_metrics(
    df: pd.DataFrame,
    pred_col: str = 'prediction',
    truth_col: str = 'ground_truth',
) -> dict:
    """
    MCQ metrics that keep abstention separate from error.

    accuracy            correct / all rows (abstention and invalid output count as wrong)
    abstention_rate     share of rows answered 'Z' ("Not sure")
    invalid_rate        share of rows that are neither A–D nor Z (unparseable or failed call)
    selective_accuracy  correct / rows answered with A–D (accuracy when the model commits)
    """
    n = len(df)
    if n == 0:
        nan = float('nan')
        return {'n': 0, 'accuracy': nan, 'abstention_rate': nan,
                'invalid_rate': nan, 'selective_accuracy': nan}
    pred = df[pred_col].map(_norm)
    truth = df[truth_col].map(_norm)
    correct = pred == truth
    answered = pred.isin(MCQ_OPTIONS)
    abstained = pred == MCQ_ABSTAIN
    return {
        'n':                  n,
        'accuracy':           float(correct.mean()),
        'abstention_rate':    float(abstained.mean()),
        'invalid_rate':       float((~answered & ~abstained).mean()),
        'selective_accuracy': float(correct[answered].mean()) if answered.any() else float('nan'),
    }


def confusion_matrix_report(
    df: pd.DataFrame,
    pred_col: str = 'prediction',
    truth_col: str = 'ground_truth',
    type_col: str = 'question_type',
) -> dict:
    """
    Confusion matrix and per-class metrics for classification tasks only.

    Rows are true labels (A–D). Columns are predictions: A–D, then 'Z' (abstained) and
    'other' (invalid / failed). Every row of the data is counted, so 'accuracy' here is
    the same number as the mean score — abstentions are not dropped from the denominator.
    """
    clf = df[df[type_col].map(_norm).isin(['MCQ', 'CLASSIFICATION'])].dropna(subset=[truth_col])
    if clf.empty:
        return {}

    preds = clf[pred_col].map(_norm)
    truths = clf[truth_col].map(_norm)
    labels = sorted(truths.unique())
    pred_labels = labels + [MCQ_ABSTAIN, 'other']

    cm = np.zeros((len(labels), len(pred_labels)), dtype=int)
    row_idx = {l: i for i, l in enumerate(labels)}
    col_idx = {l: i for i, l in enumerate(pred_labels)}
    for p, t in zip(preds, truths):
        cm[row_idx[t]][col_idx.get(p, col_idx['other'])] += 1

    total = int(cm.sum())
    correct = int(sum(cm[i][i] for i in range(len(labels))))

    per_class = {}
    for i, label in enumerate(labels):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[label] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': int(cm[i].sum())}

    return {
        'accuracy':         correct / total if total > 0 else 0.0,
        'confusion_matrix': cm.tolist(),
        'labels':           labels,
        'pred_labels':      pred_labels,
        'per_class':        per_class,
    }


def is_well_formed(row: pd.Series, pred_col: str, type_col: str, status_col: str | None) -> float:
    """
    1.0 if the output follows the format the prompt asked for, else 0.0.

    MCQ            one of A / B / C / D / Z
    PE             a non-empty answer
    NR, LR         a non-empty answer with the "Final Answer" marker the prompt requires
    any task       0.0 if the call failed (status != 'ok')
    A boolean ``well_formed`` column, when present (agent track: valid supervisor JSON),
    takes precedence over the text check.
    """
    if status_col and status_col in row and _norm(row[status_col]) != OK_STATUS.upper():
        return 0.0
    if 'well_formed' in row and not pd.isna(row['well_formed']):
        return 1.0 if bool(row['well_formed']) else 0.0
    pred = row.get(pred_col)
    if pred is None or pd.isna(pred) or not str(pred).strip():
        return 0.0
    qtype = _norm(row.get(type_col, ''))
    task = QUESTION_TYPE_MAP.get(qtype)
    if task == 'classification':
        return 1.0 if _norm(pred) in MCQ_OPTIONS + (MCQ_ABSTAIN,) else 0.0
    if qtype in ('NR', 'LR'):
        text = str(pred).lower()
        return 1.0 if ('final answer' in text or 'not available' in text) else 0.0
    return 1.0


def assurance_score(
    df: pd.DataFrame,
    pred_col: str = 'prediction',
    type_col: str = 'question_type',
    status_col: str | None = 'status',
) -> float:
    """Fraction of outputs that are well-formed (see :func:`is_well_formed`)."""
    if len(df) == 0:
        return float('nan')
    scores = df.apply(lambda row: is_well_formed(row, pred_col, type_col, status_col), axis=1)
    return float(scores.mean())


def efficacy_score(
    df: pd.DataFrame,
    score_col: str = 'score',
    type_col: str = 'question_type',
    weights: dict | None = None,
) -> float:
    """
    Weighted efficacy across task categories.

    Within a category the question types are macro-averaged (each type counts once,
    whatever its number of rows); categories are combined with TASK_EFFICACY_WEIGHTS,
    renormalised over the categories present. Pass clean (level 0) rows to get
    performance on clean data — robustness is measured separately by the drift report.
    """
    w = {**TASK_EFFICACY_WEIGHTS, **(weights or {})}
    qtypes = df[type_col].map(_norm)
    task_scores = {}
    for task in w:
        type_means = []
        for qtype in sorted(t for t, cat in QUESTION_TYPE_MAP.items() if cat == task):
            subset = df.loc[qtypes == qtype, score_col].dropna()
            if not subset.empty:
                type_means.append(float(subset.mean()))
        if type_means:
            task_scores[task] = float(np.mean(type_means))

    if not task_scores:
        return float('nan')

    total_weight = sum(w[t] for t in task_scores)
    return sum(w[t] * s for t, s in task_scores.items()) / total_weight
