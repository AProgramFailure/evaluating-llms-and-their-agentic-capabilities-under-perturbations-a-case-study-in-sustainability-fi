"""Sentence-level changes: dropped sentences (missing), reformatted text (format) and jittered numbers (numeric)."""

import re

import nltk
import pandas as pd

from .._rng import resolve_rng


def _sentences(text: str) -> list[str]:
    try:
        return nltk.sent_tokenize(str(text))
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
        return nltk.sent_tokenize(str(text))


def drop_sentences(text: str, alpha: float, rng=None) -> str:
    """Drop each sentence with probability alpha. Never returns an empty text."""
    r = resolve_rng(rng)
    sents = _sentences(text)
    if not sents:
        return text
    kept = [s for s in sents if r.random() > alpha]
    return " ".join(kept) if kept else sents[0]


def format_text(text: str, level: int, rng=None) -> str:
    """Level 1: shuffle sentences. Level 2: + lowercase. Level 3: + strip punctuation."""
    r = resolve_rng(rng)
    sents = _sentences(text)
    order = [int(i) for i in r.permutation(len(sents))]
    out = " ".join(sents[i] for i in order)
    if level >= 2:
        out = out.lower()
    if level >= 3:
        out = re.sub(r"[^\w\s]", "", out)
    return out


_NUMBER_RE = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\d|[.,]\d)")

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?")
_PROTECTED_RE = re.compile(
    "|".join([
        r"\b\d{1,4}[/.\-]\d{1,2}[/.\-]\d{2,4}\b",
        rf"\b{_MONTH}\s+\d{{1,2}}\b",
        rf"\b\d{{1,2}}\s+{_MONTH}\b",
        r"\b\d{1,2}:\d{2}\b",
        r"\b\d+/\d+\b",
        r"\b\d+(?:st|nd|rd|th)\b",
        r"\b\d[DG]\b",
        r"\b(?:scopes?|sdgs?|gri|iso|ifrs|esrs|cop|pages?|pp?\.|figures?|fig\.|tables?"
        r"|sections?|chapters?|annex|appendix|articles?|tier|category|categories)"
        r"\s*\d+(?:\s*(?:[-–.,/&+]|and)\s*\d+)*",
    ]),
    re.IGNORECASE,
)


def _is_year(int_part: str, dec_part: str | None) -> bool:
    return dec_part is None and len(int_part) == 4 and 1900 <= int(int_part) <= 2100


def _jitter_token(int_part: str, dec_part: str | None, alpha: float, r) -> str:
    """Multiply by (1 + U(-alpha, alpha)) and keep the original number format."""
    decimals = len(dec_part) - 1 if dec_part else 0
    value = float(int_part.replace(",", "") + (dec_part or ""))
    u = r.uniform(-alpha, alpha)
    new = round(value * (1 + u), decimals)
    step = 10 ** (-decimals)
    if new == value:
        new = round(value + (step if u >= 0 else -step), decimals)
    if new <= 0 < value:
        new = round(value + step, decimals)
    if "," in int_part:
        return f"{new:,.{decimals}f}"
    return f"{new:.{decimals}f}"


def jitter_numbers(text: str, alpha: float, confidence: float, rng=None) -> str:
    """
    Jitter quantities embedded in text by up to ±alpha (relative).

    Per-number gate: each number is left unchanged with probability ``confidence``.
    The number format is preserved (thousands separators, number of decimals) and a
    jittered number always differs from the original. Left untouched on purpose:
    years (1900–2100), dates and times, ordinals, zero, numbers with leading zeros,
    numbers glued to letters (``CO2``, ``FY2024``) and identifiers after labels such as
    ``Scope``, ``SDG``, ``GRI``, ``page`` or ``Table``.
    """
    r = resolve_rng(rng)
    text = str(text)
    protected = [m.span() for m in _PROTECTED_RE.finditer(text)]

    def _in_protected(start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in protected)

    def _replace(m: re.Match) -> str:
        int_part, dec_part = m.group(1), m.group(2)
        digits = int_part.replace(",", "")
        if (
            _in_protected(m.start(), m.end())
            or _is_year(int_part, dec_part)
            or (len(digits) > 1 and digits.startswith("0"))
            or float(digits + (dec_part or "")) == 0
        ):
            return m.group()
        if r.random() < confidence:
            return m.group()
        return _jitter_token(int_part, dec_part, alpha, r)

    return _NUMBER_RE.sub(_replace, text)


def _drop_sentences(text: str, alpha: float, confidence: float, rng=None) -> str:
    if resolve_rng(rng).random() < confidence:
        return text
    return drop_sentences(text, alpha, rng)


def _format_text(text: str, alpha: float, confidence: float, rng=None) -> str:
    if resolve_rng(rng).random() < confidence:
        return text
    level = 1 if alpha < 0.20 else (2 if alpha < 0.40 else 3)
    return format_text(text, level, rng)


def _jitter_numbers(text: str, alpha: float, confidence: float, rng=None) -> str:
    return jitter_numbers(text, alpha, confidence, rng)


def perturb_text_sentence_missing_column(
    *,
    df: pd.DataFrame,
    column: str,
    alpha: float,
    confidence: float,
    rng=None,
) -> pd.Series:
    """Drop alpha fraction of sentences. Row gate: confidence prob of keeping row unchanged."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    return df[column].apply(lambda v: v if pd.isna(v) else _drop_sentences(v, alpha, confidence, rng))


def perturb_text_sentence_format_column(
    *,
    df: pd.DataFrame,
    column: str,
    alpha: float,
    confidence: float,
    rng=None,
) -> pd.Series:
    """
    Structural format corruption. Row gate: confidence prob of keeping row unchanged.
    alpha < 0.20 → shuffle sentences only.
    alpha < 0.40 → shuffle + lowercase.
    alpha >= 0.40 → shuffle + lowercase + strip punctuation.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    return df[column].apply(lambda v: v if pd.isna(v) else _format_text(v, alpha, confidence, rng))


def perturb_text_inline_number_column(
    *,
    df: pd.DataFrame,
    column: str,
    alpha: float,
    confidence: float,
    rng=None,
) -> pd.Series:
    """Jitter numbers embedded in text. Per-number gate: confidence prob of keeping each number unchanged."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    return df[column].apply(lambda v: v if pd.isna(v) else jitter_numbers(v, alpha, confidence, rng))
