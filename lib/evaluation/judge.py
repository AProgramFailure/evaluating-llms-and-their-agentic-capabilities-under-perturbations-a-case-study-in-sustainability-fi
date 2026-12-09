"""
LLM-as-judge for Climate Finance Bench answers — shared by the LLM track and the agent
track so both are scored with the same prompts, the same scale (0–1) and the same inputs.

The judge always receives the *clean* reference evidence from the benchmark, never the
perturbed text a model was shown. A judge that sees corrupted evidence would reward
answers for agreeing with the corruption; with clean evidence the score always means
"how correct is this answer with respect to the true report".

The judge model is ``llm_client.JUDGE_MODEL_N`` — a different model than the one that
wrote the answer whenever a second model is configured.
"""
from __future__ import annotations

import json
import re

from lib.llm import llm_client

from .scoring import QUESTION_TYPE_NAMES

VALID_QUESTION_TYPES = tuple(QUESTION_TYPE_NAMES)
JUDGE_MAX_TOKENS = 1500

_HEADER = """
You are an expert evaluator judging a model answer to a {type_name} ({code}) question
about a company's climate / sustainability reporting.

{type_description}

You are given the question, the reference evidence (the original passages of the report;
it can be empty), the ground-truth answer written by an expert, and the model answer.
Judge the model answer against the ground truth. The model may have worked from a
different or degraded view of the documents: never give credit for a claim because it
"could have been in the documents" — only the ground truth and the reference evidence count.

Special case — unavailable information: if the ground truth states that information is
not available (e.g. "Not available in the retrieved information.") and the model answer
correctly reaches the same conclusion, score it 1.000 regardless of phrasing differences.
If the ground truth gives an answer and the model says the information is not available,
score it in the lowest band.
"""

_RUBRICS = {
    "LR": {
        "description": (
            "LR questions require multi-step logical reasoning over the report.\n"
            "The ground truth represents the expected conclusion and reasoning chain."
        ),
        "dimensions": """
1. [30%] Logical coherence — does the reasoning chain hold together?
2. [25%] Factual correctness — do the facts and figures agree with the ground truth and the reference evidence?
3. [25%] Completeness — are all the points of the ground truth covered?
4. [10%] Faithfulness — no claims that contradict or go beyond the reference evidence?
5. [10%] Final answer correctness — does the conclusion match the ground truth?
""",
        "bands": """
- 1.000 = correct conclusion, complete reasoning, no unsupported claims
- 0.700–0.999 = correct conclusion, minor gaps or imprecision in reasoning
- 0.400–0.699 = partially correct reasoning, conclusion may be off
- 0.100–0.399 = reasoning mostly wrong but some valid points
- 0.000–0.099 = completely incorrect or irrelevant
""",
    },
    "PE": {
        "description": (
            "PE questions ask for a specific fact, value, or entity stated in the report.\n"
            "Precision and exactness matter most. Verbose answers that bury the correct value are penalised."
        ),
        "dimensions": """
1. [50%] Exact match — does the extracted value match the ground truth exactly (or near-exactly with acceptable formatting variation)?
2. [25%] Precision — is the answer free of irrelevant information that obscures the answer?
3. [15%] Faithfulness — is the answer consistent with the reference evidence, with nothing invented?
4. [10%] Format correctness — are units, currency, dates formatted appropriately?
""",
        "bands": """
- 1.000 = exact match, clean, faithful
- 0.700–0.999 = correct value with minor formatting/unit differences
- 0.400–0.699 = partially correct (wrong qualifier, wrong year, wrong unit)
- 0.100–0.399 = wrong value but correct entity type
- 0.000–0.099 = completely wrong or invented
""",
    },
    "NR": {
        "description": (
            "NR questions require arithmetic or quantitative reasoning over reported figures.\n"
            "Both the reasoning process and the final numerical result are evaluated."
        ),
        "dimensions": """
1. [40%] Final answer correctness — does the result match the ground truth (within acceptable rounding tolerance)?
2. [30%] Calculation correctness — are the arithmetic steps correct and shown?
3. [20%] Use of correct inputs — are the input numbers those of the ground truth / reference evidence?
4. [10%] Faithfulness — no numbers that contradict the reference evidence?
""",
        "bands": """
- 1.000 = correct result, correct steps, correct inputs
- 0.700–0.999 = correct result with minor rounding or presentation issues
- 0.400–0.699 = correct method but arithmetic error, or wrong input leading to wrong result
- 0.100–0.399 = wrong approach but some correct steps or values used
- 0.000–0.099 = completely incorrect
""",
    },
}

_FOOTER = """
Return ONLY valid JSON:
{{
  "score": 0.000,
  "reason": "brief explanation covering each dimension"
}}

Question:
{question}

Reference evidence:
{extracts}

Ground Truth:
{ground_truth}

Model Answer:
{model_answer}
"""


def build_judge_prompt(question: str, question_type: str, ground_truth: str,
                       model_answer: str, reference_extracts: str = "") -> str:
    """Judge prompt with the rubric of the question's type (unknown types get the LR rubric)."""
    code = question_type if question_type in _RUBRICS else "LR"
    rubric = _RUBRICS[code]
    head = _HEADER.format(type_name=QUESTION_TYPE_NAMES[code], code=code,
                          type_description=rubric["description"])
    body = ("\nEvaluate on these dimensions (weight in brackets):" + rubric["dimensions"]
            + "\nScoring guidance:" + rubric["bands"])
    foot = _FOOTER.format(
        question=question,
        extracts=reference_extracts.strip() or "(no reference evidence provided by the benchmark)",
        ground_truth=ground_truth,
        model_answer=model_answer,
    )
    return head + body + foot


def parse_judge(text: str) -> dict:
    """Extract {"score", "reason"} from the judge output. score is None if unparseable."""
    text = text or ""
    candidates = []
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    candidates += re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            score = float(obj["score"])
        except Exception:
            continue
        if score != score:
            continue
        return {"score": max(0.0, min(1.0, score)), "reason": str(obj.get("reason", ""))}
    loose = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', text)
    if loose:
        return {"score": max(0.0, min(1.0, float(loose.group(1)))), "reason": text[:1000]}
    return {"score": None, "reason": text[:1000]}


def judge_answer(question: str, question_type: str, ground_truth: str, model_answer: str,
                 reference_extracts: str = "", *, n: int | None = None) -> dict:
    """
    Score one answer. Never raises.

    Returns a flat dict with ``judge_score`` (0–1 or None), ``judge_reason``,
    ``judge_status`` ("ok" | "error" | "parse_error" | "skipped_no_answer") and the
    judge call's usage, latency and model.
    """
    n = llm_client.JUDGE_MODEL_N if n is None else n
    base = {"judge_model": llm_client.MODELS.get(n), "judge_model_n": n}
    if model_answer is None or not str(model_answer).strip():
        return {**base, "judge_score": None, "judge_reason": "no answer to judge",
                "judge_status": "skipped_no_answer", "judge_raw_output": None,
                "judge_prompt_tokens": None, "judge_completion_tokens": None,
                "judge_cost_usd": None, "judge_latency_ms": None, "judge_attempts": 0}

    prompt = build_judge_prompt(question, question_type, ground_truth, str(model_answer),
                                reference_extracts or "")
    res = llm_client.chat([{"role": "user", "content": prompt}], n=n, max_tokens=JUDGE_MAX_TOKENS)
    out = {**base, "judge_raw_output": res.text, "judge_prompt_tokens": res.prompt_tokens,
           "judge_completion_tokens": res.completion_tokens, "judge_cost_usd": res.cost_usd,
           "judge_latency_ms": res.latency_ms, "judge_attempts": res.attempts}
    if not res.ok:
        return {**out, "judge_score": None, "judge_reason": res.error, "judge_status": "error"}
    parsed = parse_judge(res.text)
    status = "ok" if parsed["score"] is not None else "parse_error"
    return {**out, "judge_score": parsed["score"], "judge_reason": parsed["reason"],
            "judge_status": status}


def sample_for_human_validation(results, n: int = 60, seed: int = 42):
    """
    Stratified sample (by question type and score band) of judged answers for a human to
    label. Fill the empty ``human_score`` column (0–1), then call :func:`judge_agreement`.
    """
    import pandas as pd

    df = results.dropna(subset=["judge_score"]).copy()
    df["band"] = pd.cut(df["judge_score"], [-0.01, 0.1, 0.4, 0.7, 0.999, 1.0],
                        labels=["0-0.1", "0.1-0.4", "0.4-0.7", "0.7-1", "1"])
    groups = df.groupby(["question_type", "band"], observed=True)
    per_group = max(1, n // max(1, groups.ngroups))
    sample = (groups.apply(lambda g: g.sample(min(len(g), per_group), random_state=seed))
                    .reset_index(drop=True))
    cols = [c for c in ["company", "fiscal_year", "question_id", "question_type", "question",
                        "ground_truth", "llm_answer", "answer", "judge_score", "judge_reason"]
            if c in sample.columns]
    out = sample[cols].copy()
    out["human_score"] = ""
    return out


def judge_agreement(labelled) -> dict:
    """Agreement between judge and human scores on a labelled validation sample."""
    import pandas as pd
    from scipy import stats

    df = labelled.copy()
    df["human_score"] = pd.to_numeric(df["human_score"], errors="coerce")
    df = df.dropna(subset=["human_score", "judge_score"])
    if len(df) < 3:
        return {"n": len(df)}
    rho, p = stats.spearmanr(df["judge_score"], df["human_score"])
    return {
        "n": len(df),
        "spearman_rho": float(rho), "spearman_p": float(p),
        "mean_abs_error": float((df["judge_score"] - df["human_score"]).abs().mean()),
        "mean_bias_judge_minus_human": float((df["judge_score"] - df["human_score"]).mean()),
        "agreement_within_0.2": float(((df["judge_score"] - df["human_score"]).abs() <= 0.2).mean()),
    }
