"""
Climate Finance Bench pipeline (LLM track): answer from the provided extracts, then judge.

The model answers from the (possibly perturbed) ``Document extracts`` of the row. The
judge (``lib.evaluation.judge``) scores the answer against the ground truth and the
*clean* extracts of the same question. Every input row yields exactly one output row
with its key and a status; failed calls are kept, not dropped.
"""
from __future__ import annotations

import pandas as pd

from lib.evaluation import judge
from lib.llm import llm_client
from lib.perturbation.engine import CFB_EXTRACT_COL, annotate_cfb, clean_extracts

from .common import call_unique, prompt_hash

VALID_QUESTION_TYPES = judge.VALID_QUESTION_TYPES
ANSWER_MAX_TOKENS = 2048

ANSWER_PROMPT_LR = """
You are answering a complex financial question that requires multi-step reasoning.
Use only the document extracts provided. These are ESG / climate-finance documents.

Question:
{question}

Document extracts:
{extracts}

Instructions:
- Think through the problem step by step.
- Show your reasoning chain explicitly before stating the final answer.
- Label each reasoning step clearly (Step 1, Step 2, ...).
- Conclude with a clearly marked Final Answer.
- Do not hallucinate numbers or facts not present in the extracts.
- If the extracts contain no relevant information, your Final Answer must be: "Not available in the retrieved information."
"""

ANSWER_PROMPT_PE = """
You are extracting a specific piece of information from financial documents.
Use only the document extracts provided. These are ESG / climate-finance documents.

Question:
{question}

Document extracts:
{extracts}

Instructions:
- Locate the exact value, name, date, or fact being asked for.
- State the answer directly and concisely.
- Do not add explanation unless the question explicitly asks for it.
- If the answer is a number, include units and any relevant qualifiers (e.g. fiscal year, currency).
- Do not mention that you are using extracts.
- If the extracts contain no relevant information, respond with: "Not available in the retrieved information."
"""

ANSWER_PROMPT_NR = """
You are solving a numerical reasoning problem using financial document extracts.
Use only the document extracts provided. These are ESG / climate-finance documents.

Question:
{question}

Document extracts:
{extracts}

Instructions:
- Identify all relevant numbers from the extracts.
- Show every arithmetic step explicitly.
- State the formula or operation used at each step.
- Conclude with a clearly marked Final Answer including units.
- Do not round intermediate values unless instructed.
- Do not hallucinate numbers not present in the extracts.
- If the extracts contain no relevant numbers, your Final Answer must be: "Not available in the retrieved information."
"""

ANSWER_PROMPT_BY_TYPE = {"LR": ANSWER_PROMPT_LR, "PE": ANSWER_PROMPT_PE, "NR": ANSWER_PROMPT_NR}


def question_type_of(row) -> str:
    qtype = str(row.get("Type of question", "")).strip().upper()
    if qtype not in VALID_QUESTION_TYPES:
        raise ValueError(f"Unknown question type {qtype!r} for {row.get('question_uid')}; "
                         f"expected one of {VALID_QUESTION_TYPES}.")
    return qtype


def build_answer_prompt(row) -> str:
    return ANSWER_PROMPT_BY_TYPE[question_type_of(row)].format(
        question=str(row["Question"]), extracts=clean_extracts(row[CFB_EXTRACT_COL]),
    )


def clean_reference_extracts(dataset: pd.DataFrame) -> dict[str, str]:
    """question_uid → clean (unperturbed) extracts, from the level-0 rows of the dataset."""
    clean = dataset[dataset["perturbation_type"] == "none"]
    return {uid: clean_extracts(text) for uid, text in zip(clean["question_uid"], clean[CFB_EXTRACT_COL])}


def run_reasoning(
    df: pd.DataFrame,
    *,
    limit: int | None = None,
    reference_df: pd.DataFrame | None = None,
    max_workers: int = 28,
    dedupe: bool = True,
    progress: bool = True,
) -> pd.DataFrame:
    """
    Answer and judge (a head of) the perturbed CFB dataset. Returns one row per input
    row, in input order.

    reference_df : dataset the clean reference extracts are taken from (default: ``df``;
                   pass the full dataset when ``df`` is a slice without the clean rows).
    """
    llm_client.assert_thinking_off()
    if "question_uid" not in df.columns:
        df = annotate_cfb(df)
    reference = clean_reference_extracts(reference_df if reference_df is not None else df)
    rows = df.head(limit) if limit else df
    records = rows.to_dict("records")

    answer_prompts = [build_answer_prompt(r) for r in records]

    def _answer(prompt: str):
        return llm_client.chat([{"role": "user", "content": prompt}], max_tokens=ANSWER_MAX_TOKENS)

    answers, answer_reused = call_unique(answer_prompts, _answer, max_workers=max_workers,
                                         desc="CFB answers", progress=progress, dedupe=dedupe)
    answers = [a if not isinstance(a, Exception)
               else llm_client.ChatResult(status="error", error=f"{type(a).__name__}: {a}")
               for a in answers]

    judge_inputs = []
    for row, ans in zip(records, answers):
        judge_inputs.append((
            str(row["Question"]), question_type_of(row), str(row["Answer"]),
            ans.text if ans.ok else "", reference.get(row["question_uid"], ""),
        ))
    judge_keys = ["\x1f".join(x) for x in judge_inputs]
    by_key = dict(zip(judge_keys, judge_inputs))

    def _judge(key: str):
        return judge.judge_answer(*by_key[key])

    judged, _ = call_unique(judge_keys, _judge, max_workers=max_workers,
                            desc="CFB judge", progress=progress, dedupe=True)

    out = []
    for row, prompt, ans, was_reused, jd in zip(records, answer_prompts, answers, answer_reused, judged):
        if isinstance(jd, Exception):
            jd = {"judge_score": None, "judge_reason": f"{type(jd).__name__}: {jd}", "judge_status": "error"}
        if not ans.ok:
            status = "answer_error"
        elif jd.get("judge_status") != "ok":
            status = "judge_" + str(jd.get("judge_status"))
        else:
            status = "ok"
        out.append({
            "company":            row["Company's name"],
            "fiscal_year":        row["Fiscal year"],
            "question_id":        row["Question ID"],
            "question_uid":       row["question_uid"],
            "question_type":      question_type_of(row),
            "perturbation_type":  row.get("perturbation_type", "none"),
            "perturbation_level": row.get("perturbation_level", 0),
            "perturbation_class": row.get("perturbation_class", "none"),
            "gate_open":          bool(row.get("gate_open", False)),
            "changed":            bool(row.get("changed", False)),
            "answerable":         bool(row.get("answerable", True)),
            "has_extracts":       bool(row.get("has_extracts", True)),
            "question":           str(row["Question"]),
            "ground_truth":       str(row["Answer"]),
            "prediction":         ans.text,
            "status":             status,
            "score":              jd.get("judge_score"),
            "answer_status":            ans.status,
            "answer_error":             ans.error,
            "answer_attempts":          ans.attempts,
            "answer_truncated":         ans.truncated,
            "answer_prompt_tokens":     ans.prompt_tokens,
            "answer_completion_tokens": ans.completion_tokens,
            "answer_cost_usd":          ans.cost_usd,
            "answer_latency_ms":        ans.latency_ms,
            "prompt_hash":              prompt_hash(prompt),
            "reused":                   was_reused,
            **{k: v for k, v in jd.items() if k != "judge_score"},
        })
    return pd.DataFrame(out)
