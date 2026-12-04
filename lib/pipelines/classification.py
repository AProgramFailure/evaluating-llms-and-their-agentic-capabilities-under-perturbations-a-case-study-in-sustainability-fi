"""
ESGenius multiple-choice pipeline (LLM track).

One call per distinct prompt. Every input row yields exactly one output row with its
key, the perturbation flags from the dataset, the parsed answer and a status — failed
calls are kept as rows with ``status = "error"``, never dropped.
"""
from __future__ import annotations

import re

import pandas as pd

from lib.llm import llm_client

from .common import call_unique, prompt_hash

VALID_ANSWERS = ("A", "B", "C", "D", "Z")
MAX_TOKENS = 16

PROMPT_TEMPLATE = """
You are answering a multiple-choice ESG / climate-finance question.

Use ONLY the provided source text to select your answer.
If the source text does not contain enough information to answer, choose Z.

Question:
{query}

Options:
A. {A}

B. {B}

C. {C}

D. {D}

Z. {Z}

Source Text:
{source_text}

Return ONLY one letter:
A
B
C
D
or Z
"""

CLOSED_BOOK_TEMPLATE = """
You are answering a multiple-choice ESG / climate-finance question.

No source text is provided. Answer from your own knowledge.
If you do not know the answer, choose Z.

Question:
{query}

Options:
A. {A}

B. {B}

C. {C}

D. {D}

Z. {Z}

Return ONLY one letter:
A
B
C
D
or Z
"""

_SINGLE = re.compile(r"^\W*([ABCDZ])\W*$")
_LABELLED = re.compile(
    r"(?i:^\W*(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is)?\s*[:\-]?\s*)\(?([ABCDZ])\)?(?![A-Za-z])"
)
_OPTION_PREFIX = re.compile(r"^\(?([ABCDZ])\)?[.):]\s")
_STANDALONE = re.compile(r"(?<![A-Za-z])([ABCDZ])(?![A-Za-z])")
_ARTICLE_A = re.compile(r"(?<![A-Za-z])A\s+(?!(?:or|and|nor)\b)[a-z]")


def build_prompt(row, closed_book: bool = False) -> str:
    template = CLOSED_BOOK_TEMPLATE if closed_book else PROMPT_TEMPLATE
    fields = dict(query=row["query"], A=row["A"], B=row["B"], C=row["C"], D=row["D"], Z=row["Z"])
    if not closed_book:
        fields["source_text"] = row["source_text"]
    return template.format(**fields)


def parse_choice(text: str) -> str | None:
    """
    Parse the chosen option from the model output. Returns one of A/B/C/D/Z or None.

    Accepted, in order: the output is just the letter; its first line is "Answer: X" /
    "The correct answer is X"; its first line starts with "X." or "X)"; or the output
    contains exactly one distinct standalone option letter. Anything ambiguous is None
    (reported as invalid). The article "A" in a sentence is never read as an answer.
    """
    text = (text or "").strip()
    if not text:
        return None
    m = _SINGLE.match(text)
    if m:
        return m.group(1)
    first_line = text.splitlines()[0].strip()
    m = _LABELLED.match(first_line) or _OPTION_PREFIX.match(first_line)
    if m:
        return m.group(1)
    letters = set(_STANDALONE.findall(_ARTICLE_A.sub(" ", text)))
    return letters.pop() if len(letters) == 1 else None


def run_classification(
    df: pd.DataFrame,
    *,
    limit: int | None = None,
    closed_book: bool = False,
    max_workers: int = 32,
    dedupe: bool = True,
    progress: bool = True,
) -> pd.DataFrame:
    """
    Run the MCQ task on (a head of) the perturbed ESGenius dataset.

    closed_book=True runs the no-source-text baseline; pass only the clean rows for it.
    Returns one row per input row, in input order.
    """
    llm_client.assert_thinking_off([llm_client.MODEL_N])
    rows = df.head(limit) if limit else df
    records = rows.to_dict("records")
    prompts = [build_prompt(r, closed_book=closed_book) for r in records]

    def _call(prompt: str):
        return llm_client.chat([{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS)

    results, reused = call_unique(prompts, _call, max_workers=max_workers,
                                  desc="ESGenius closed-book" if closed_book else "ESGenius",
                                  progress=progress, dedupe=dedupe)

    out = []
    for row, prompt, res, was_reused in zip(records, prompts, results, reused):
        if isinstance(res, Exception):
            res = llm_client.ChatResult(status="error", error=f"{type(res).__name__}: {res}")
        choice = parse_choice(res.text) if res.ok else None
        status = "error" if not res.ok else ("ok" if choice else "invalid")
        out.append({
            "query_id":              row["query_id"],
            "question_type":         "MCQ",
            "perturbation_type":     row.get("perturbation_type", "none"),
            "perturbation_level":    row.get("perturbation_level", 0),
            "perturbation_class":    row.get("perturbation_class", "none"),
            "gate_open":             bool(row.get("gate_open", False)),
            "changed":               bool(row.get("changed", False)),
            "closed_book":           closed_book,
            "ground_truth":          row["answer"],
            "ground_truth_original": row.get("answer_original", row["answer"]),
            "prediction":            choice if choice else ("ERROR" if not res.ok else "INVALID"),
            "raw_output":            res.text[:200] if res.text else "",
            "status":                status,
            "error":                 res.error,
            "attempts":              res.attempts,
            "latency_ms":            res.latency_ms,
            "prompt_tokens":         res.prompt_tokens,
            "completion_tokens":     res.completion_tokens,
            "cost_usd":              res.cost_usd,
            "prompt_hash":           prompt_hash(prompt),
            "reused":                was_reused,
        })
    result = pd.DataFrame(out)
    result["score"] = (result["prediction"] == result["ground_truth"].astype(str)).astype(float)
    return result
