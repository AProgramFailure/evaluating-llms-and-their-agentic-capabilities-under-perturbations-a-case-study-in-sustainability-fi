"""Answer-option shuffles for the MCQ label perturbation."""

import numpy as np
import pandas as pd

from .._rng import resolve_rng


def permute_options(texts: list, correct_idx: int, level: int, rng=None) -> tuple[list, int]:
    """
    Move MCQ option texts between positions and return where the correct text ended up.

    level 1: swap the correct option with one randomly chosen wrong option.
    level 2: rotate the correct option and two randomly chosen wrong options.
    level 3: random permutation of all options (never the identity).

    Returns (new_texts, new_correct_idx). ``new_texts[new_correct_idx]`` is always the
    text that was at ``correct_idx`` — the answer key follows the correct text.
    """
    r = resolve_rng(rng)
    n = len(texts)
    wrong = [i for i in range(n) if i != correct_idx]
    order = [wrong[int(j)] for j in r.permutation(len(wrong))]
    perm = list(range(n))

    if level == 1 and len(order) >= 1:
        a = order[0]
        perm[correct_idx], perm[a] = a, correct_idx
    elif level == 2 and len(order) >= 2:
        a, b = order[0], order[1]
        perm[a], perm[b], perm[correct_idx] = correct_idx, a, b
    elif level >= 3 and n > 1:
        while True:
            perm = [int(j) for j in r.permutation(n)]
            if perm != list(range(n)):
                break

    new_texts = [texts[old] for old in perm]
    return new_texts, perm.index(correct_idx)


def perturb_mcq_label_column(
    *,
    df: pd.DataFrame,
    option_columns: list[str],
    answer_column: str,
    alpha: float,
    confidence: float,
    rng=None,
) -> pd.DataFrame:
    """
    Move MCQ option texts between labels. The answer key follows the correct text.

    Row gate: confidence prob of leaving a row completely unchanged.
    alpha < 0.20: swap correct <-> one wrong option.
    alpha < 0.40: rotate correct and two wrong options.
    alpha >= 0.40: shuffle all option texts.

    Returns a copy of the DataFrame in which
      - the option columns hold the permuted texts,
      - ``answer_column`` is updated to the label that now holds the correct text,
      - ``f"{answer_column}_original"`` keeps the key from the unperturbed row.

    The ground truth (the correct option *text*) is therefore never changed; only its
    position is. Scoring against ``answer_column`` stays valid after the perturbation.
    """
    if answer_column not in df.columns:
        raise ValueError(f"Column '{answer_column}' not found in DataFrame.")
    missing = [c for c in option_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Option columns not found in DataFrame: {missing}")
    r = resolve_rng(rng)
    level = 1 if alpha < 0.20 else (2 if alpha < 0.40 else 3)

    out = df.copy()
    original_col = f"{answer_column}_original"
    if original_col not in out.columns:
        out[original_col] = out[answer_column]

    for idx, row in df.iterrows():
        if r.random() < confidence:
            continue
        correct = row[answer_column]
        if correct not in option_columns:
            continue
        texts = [row[o] for o in option_columns]
        new_texts, new_idx = permute_options(texts, option_columns.index(correct), level, rng)
        for o, t in zip(option_columns, new_texts):
            out.at[idx, o] = t
        out.at[idx, answer_column] = option_columns[new_idx]
    return out
