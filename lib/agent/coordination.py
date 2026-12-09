"""
Multi-agent question answering over the CFB reports (agent track).

supervisor ── routes the question to 1–3 sub-agents depending on its type
   └─ sub-agent (ReAct loop) ── calls retrieval tools, then answers with sources
supervisor ── synthesises the sub-agents' findings into the final answer
judge      ── the same judge as the LLM track (``lib.evaluation.judge``)

How this track receives perturbed data: every piece of evidence the tools return for a
question is passed through that question's perturbation (type, level and gate taken from
the perturbed CFB dataset row — the same rows the LLM track perturbs). The question and
the ground truth are never perturbed.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from lib.evaluation import judge
from lib.llm import llm_client
from lib.perturbation.engine import annotate_cfb, perturb_evidence
from lib.pipelines.common import run_concurrent
from lib.pipelines.reasoning import clean_reference_extracts, question_type_of

from .extraction import parse_json_object
from .retrieval import TOOLS_SCHEMA, EvidenceStore, Toolbox

MAX_TOOL_STEPS = 4
OBSERVATION_CHARS = 9000
NOT_AVAILABLE = "Not available in the retrieved information."

SUB_AGENT_SYSTEM = """You are a financial document research agent. Answer the question by calling tools that search the company's sustainability / climate report.

{tools_schema}

At each step output ONLY valid JSON in one of these formats:

To call a tool:
{{"action": "tool", "tool": "tool_name", "args": {{...}}}}

When done:
{{"action": "answer", "answer": "precise answer", "sources": [{{"document": "...", "page": 0, "extract": "short quote"}}]}}

Rules:
- Use only what the tools return. Do not use prior knowledge about the company.
- Be precise: quote figures with their unit, year and scope. Cite the pages you used.
- You may make at most {max_steps} tool calls. Then you must answer.
- If the tools return nothing relevant, answer exactly: "{not_available}" """

SUPERVISOR_SYSTEM = """You are a supervisor coordinating sub-agents to answer financial document questions.

Synthesize sub-agent findings into one precise answer. Use only the findings.
If the findings do not contain the information, the answer must be exactly: "{not_available}"

Return ONLY valid JSON:
{{
  "answer": "final answer",
  "company": "company name",
  "fiscal_year": "year",
  "documents_used": ["doc1"],
  "pages_used": ["12", "13"],
  "document_extracts": ["key extract 1"],
  "extract_types": ["table", "narrative"],
  "confidence": 0.0-1.0
}}"""

SUB_AGENT_STRATEGIES = {
    "figures":   "Search for exact figures, KPIs, and numeric data mentioned in the question.",
    "narrative": "Search for narrative context and qualitative explanations around the topic.",
    "tables":    "Search for tables and structured data related to the question.",
}

ROUTING = {
    "PE": ["figures"],
    "NR": ["figures", "tables"],
    "LR": ["figures", "narrative", "tables"],
}


class UsageMeter:
    """Thread-safe total of every LLM call made for one question."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls = self.errors = 0
        self.prompt_tokens = self.completion_tokens = 0
        self.cost_usd = 0.0
        self.llm_latency_ms = 0.0
        self.cost_known = True

    def add(self, res: llm_client.ChatResult) -> None:
        with self._lock:
            self.calls += res.attempts or 1
            self.errors += int(not res.ok)
            self.prompt_tokens += res.prompt_tokens or 0
            self.completion_tokens += res.completion_tokens or 0
            self.llm_latency_ms += res.total_latency_ms or 0.0
            if res.cost_usd is None:
                self.cost_known = self.cost_known and not res.ok
            else:
                self.cost_usd += res.cost_usd


_NOT_ARGUMENTS = {"action", "tool", "args", "arguments", "parameters", "answer", "sources",
                  "thought", "reasoning"}


def interpret_reply(parsed: dict | None) -> tuple[str, dict] | None:
    """
    Read a sub-agent reply as ("tool", {"tool", "args"}) or ("answer", {"answer", "sources"}).

    Besides the two documented formats, the variants models commonly produce are accepted:
    the tool name given directly as the action ({"action": "search_documents", "args": …}),
    a bare {"tool": …, "args": …}, "arguments"/"parameters" instead of "args", arguments
    written next to the action ({"action": "search_documents", "query": …}, as UTM2 does),
    and a bare {"answer": …}. Returns None when the reply is neither.
    """
    if not isinstance(parsed, dict):
        return None
    action = str(parsed.get("action", "")).strip()
    args = parsed.get("args", parsed.get("arguments", parsed.get("parameters")))
    if not isinstance(args, dict) or not args:
        # arguments written next to the action instead of under "args"
        args = {k: v for k, v in parsed.items() if k not in _NOT_ARGUMENTS}
    if action in Toolbox.TOOL_NAMES:
        return "tool", {"tool": action, "args": args}
    if action.lower() in ("tool", "call", "tool_call", "") and parsed.get("tool"):
        return "tool", {"tool": str(parsed["tool"]), "args": args}
    if action.lower() in ("answer", "final", "final_answer", "finish", "done", "") and "answer" in parsed:
        sources = parsed.get("sources", [])
        return "answer", {"answer": str(parsed.get("answer", "")).strip(),
                          "sources": sources if isinstance(sources, list) else []}
    return None


def _observation(result) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > OBSERVATION_CHARS:
        text = text[:OBSERVATION_CHARS] + ' …[observation truncated]'
    return text


def run_sub_agent(question: str, company: str, fiscal_year: str, strategy: str,
                  toolbox: Toolbox, meter: UsageMeter, max_steps: int = MAX_TOOL_STEPS) -> dict:
    """
    ReAct loop. The sub-agent makes up to ``max_steps`` tool calls and is then asked for
    its answer, so a sub-agent that keeps searching still returns what it found. One
    malformed-JSON reply is repaired by asking again. Never raises.
    """
    system = SUB_AGENT_SYSTEM.format(tools_schema=TOOLS_SCHEMA, max_steps=max_steps,
                                     not_available=NOT_AVAILABLE)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Company: {company}\nFiscal year: {fiscal_year}\n"
                                    f"Strategy: {strategy}\nQuestion: {question}\n\nBegin."},
    ]
    tools_used: list[str] = []
    repaired = False
    steps = 0

    while True:
        must_answer = steps >= max_steps
        res = llm_client.chat(messages, max_tokens=900)
        meter.add(res)
        if not res.ok:
            return {"answer": "", "sources": [], "tools_used": tools_used, "steps": steps,
                    "status": "llm_error", "error": res.error}
        reply = interpret_reply(parse_json_object(res.text))
        messages.append({"role": "assistant", "content": res.text})

        if reply is None:
            if repaired:
                return {"answer": res.text.strip()[:1500], "sources": [], "tools_used": tools_used,
                        "steps": steps, "status": "unparsed_answer", "error": None}
            repaired = True
            messages.append({"role": "user", "content":
                             "Your last message was not valid JSON in one of the two formats. Reply again "
                             'with ONLY one JSON object: {"action": "tool", "tool": "<tool name>", "args": {...}} '
                             'or {"action": "answer", "answer": "...", "sources": [...]}.'})
            continue

        kind, payload = reply
        if kind == "answer":
            return {"answer": payload["answer"], "sources": payload["sources"],
                    "tools_used": tools_used, "steps": steps, "status": "ok", "error": None}

        if must_answer:
            messages.append({"role": "user", "content":
                             "You have used all your tool calls. Reply now with the answer JSON "
                             '({"action": "answer", ...}) based on what you found.'})
            if steps > max_steps:
                return {"answer": "", "sources": [], "tools_used": tools_used, "steps": steps,
                        "status": "no_answer", "error": "kept calling tools after the limit"}
            steps += 1
            continue

        tools_used.append(payload["tool"])
        result = toolbox.call(payload["tool"], payload["args"])
        steps += 1
        remaining = max_steps - steps
        hint = (f"\n({remaining} tool call(s) left.)" if remaining > 0
                else "\n(No tool calls left: reply with the answer JSON now.)")
        messages.append({"role": "user", "content": f"Observation: {_observation(result)}{hint}"})


def run_supervisor(question: str, company: str, question_type: str, fiscal_year: str,
                   toolbox: Toolbox, meter: UsageMeter, n_sub_agents: int | None = None) -> dict:
    """Route to sub-agents (by question type unless ``n_sub_agents`` is given) and synthesise."""
    strategies = ROUTING.get(question_type.upper(), ROUTING["LR"])
    if n_sub_agents is not None:
        strategies = list(SUB_AGENT_STRATEGIES)[:max(1, min(n_sub_agents, len(SUB_AGENT_STRATEGIES)))]

    with ThreadPoolExecutor(max_workers=len(strategies)) as ex:
        futures = [ex.submit(run_sub_agent, question, company, fiscal_year,
                             SUB_AGENT_STRATEGIES[s], toolbox, meter) for s in strategies]
        sub_results = [f.result() for f in futures]

    findings = "\n\n".join(
        f"Sub-agent {i} (strategy: {SUB_AGENT_STRATEGIES[s]}):\n"
        f"Answer: {r['answer'] or '(no answer)'}\nSources: {json.dumps(r['sources'], ensure_ascii=False, default=str)[:3000]}"
        for i, (s, r) in enumerate(zip(strategies, sub_results))
    )
    messages = [
        {"role": "system", "content": SUPERVISOR_SYSTEM.format(not_available=NOT_AVAILABLE)},
        {"role": "user", "content": f"Company: {company}\nFiscal Year: {fiscal_year or 'unknown'}\n"
                                    f"Question Type: {question_type}\nQuestion: {question}\n\n"
                                    f"Sub-agent Findings:\n{findings}"},
    ]
    res = llm_client.chat(messages, max_tokens=1200)
    meter.add(res)
    parsed = parse_json_object(res.text) if res.ok else None
    well_formed = bool(parsed and str(parsed.get("answer", "")).strip())
    if parsed is None:
        parsed = {"answer": res.text.strip() if res.ok else ""}
    try:
        confidence = float(parsed.get("confidence"))
    except (TypeError, ValueError):
        confidence = None
    return {
        "answer":            str(parsed.get("answer", "")).strip(),
        "well_formed":       well_formed,
        "status":            "ok" if res.ok else "agent_error",
        "error":             res.error,
        "confidence":        confidence,
        "documents_used":    parsed.get("documents_used", []),
        "pages_used":        parsed.get("pages_used", []),
        "document_extracts": parsed.get("document_extracts", []),
        "extract_types":     parsed.get("extract_types", []),
        "agents_called":     [f"sub_agent_{s}" for s in strategies],
        "sub_agent_status":  [r["status"] for r in sub_results],
        "tools_used":        sorted({t for r in sub_results for t in r["tools_used"]}),
        "n_tool_calls":      sum(len(r["tools_used"]) for r in sub_results),
    }


def _row_base(row: dict) -> dict:
    """Columns every output row carries over from its dataset row."""
    return {
        "company":            row["Company's name"],
        "fiscal_year":        row["Fiscal year"],
        "question_id":        row["Question ID"],
        "question_uid":       row["question_uid"],
        "question_type":      question_type_of(row),
        "perturbation_type":  row.get("perturbation_type", "none"),
        "perturbation_level": row.get("perturbation_level", 0),
        "perturbation_class": row.get("perturbation_class", "none"),
        "gate_open":          bool(row.get("gate_open", False)),
        "answerable":         bool(row.get("answerable", True)),
        "has_extracts":       bool(row.get("has_extracts", True)),
        "question":           str(row["Question"]),
        "ground_truth":       str(row["Answer"]),
    }


def answer_question(row: dict, store: EvidenceStore, assets: dict | None,
                    n_sub_agents: int | None = None) -> dict:
    """Run the agent pipeline for one dataset row (no judging). Never raises."""
    base = _row_base(row)
    company = base["company"]
    if not store.has_documents(company):
        return {**base, "changed": False, "corpus_available": False, "prediction": "",
                "status": "no_corpus", "error": "no document of this company in the corpus",
                "well_formed": False, "n_llm_calls": 0}

    def perturb(text: str) -> str:
        return perturb_evidence(text, ptype=base["perturbation_type"],
                                level=int(base["perturbation_level"]), gate_open=base["gate_open"],
                                row_key=base["question_uid"], assets=assets)

    toolbox = store.toolbox(company, perturb=perturb)
    meter = UsageMeter()
    t0 = time.perf_counter()
    try:
        sup = run_supervisor(base["question"], company, base["question_type"],
                             str(base["fiscal_year"]), toolbox, meter, n_sub_agents)
    except Exception as exc:
        sup = {"answer": "", "well_formed": False, "status": "agent_error",
               "error": f"{type(exc).__name__}: {exc}"}
    wall_ms = (time.perf_counter() - t0) * 1000

    return {
        **base,
        "changed":                 toolbox.evidence_changed,
        "corpus_available":        True,
        "prediction":              sup.get("answer", ""),
        "status":                  sup.get("status", "agent_error"),
        "error":                   sup.get("error"),
        "well_formed":             bool(sup.get("well_formed", False)),
        "supervisor_confidence":   sup.get("confidence"),
        "documents":               json.dumps(sup.get("documents_used", []), default=str),
        "pages":                   json.dumps(sup.get("pages_used", []), default=str),
        "document_extracts":       json.dumps(sup.get("document_extracts", []), default=str),
        "extract_type":            json.dumps(sup.get("extract_types", []), default=str),
        "agents_called":           json.dumps(sup.get("agents_called", [])),
        "sub_agent_status":        json.dumps(sup.get("sub_agent_status", [])),
        "tools_used":              json.dumps(sup.get("tools_used", [])),
        "n_tool_calls":            sup.get("n_tool_calls", 0),
        "n_evidence_items":        toolbox.n_evidence_items,
        "n_evidence_changed":      toolbox.n_evidence_changed,
        "n_llm_calls":             meter.calls,
        "n_llm_errors":            meter.errors,
        "agent_prompt_tokens":     meter.prompt_tokens,
        "agent_completion_tokens": meter.completion_tokens,
        "agent_cost_usd":          meter.cost_usd if meter.cost_known else None,
        "agent_llm_latency_ms":    meter.llm_latency_ms,
        "agent_latency_ms":        wall_ms,
    }


def _needs_own_run(row: dict) -> bool:
    """A row whose evidence cannot be perturbed is, by construction, its clean row."""
    return row.get("perturbation_type", "none") == "none" or bool(row.get("gate_open", False))


def run_agent_qa(
    df: pd.DataFrame,
    store: EvidenceStore,
    assets: dict | None,
    *,
    limit: int | None = None,
    reference_df: pd.DataFrame | None = None,
    n_sub_agents: int | None = None,
    max_workers: int = 8,
    reuse_unperturbed: bool = True,
    progress: bool = True,
) -> pd.DataFrame:
    """
    Answer and judge (a head of) the perturbed CFB dataset with the agent pipeline.
    Returns one row per input row, in input order.

    reuse_unperturbed : a perturbed row whose gate is closed gives the agent exactly the
        clean row's evidence. Such rows reuse the clean row's result (``reused = True``)
        instead of being run again, so they cannot differ from it by sampling noise.
    """
    llm_client.assert_thinking_off()
    if "question_uid" not in df.columns:
        df = annotate_cfb(df)
    ref_df = reference_df if reference_df is not None else df
    reference = clean_reference_extracts(ref_df)
    rows = df.head(limit) if limit else df
    records = rows.to_dict("records")
    for r in records:
        question_type_of(r)

    clean_pos = {r["question_uid"]: i for i, r in enumerate(records)
                 if r.get("perturbation_type", "none") == "none"}
    own_run = [not reuse_unperturbed or _needs_own_run(r) or r["question_uid"] not in clean_pos
               for r in records]
    to_run = [i for i, flag in enumerate(own_run) if flag]

    answered = run_concurrent(lambda i: answer_question(records[i], store, assets, n_sub_agents),
                              to_run, max_workers, "Agent QA", progress)
    results: list[dict | None] = [None] * len(records)
    for i, res in zip(to_run, answered):
        if isinstance(res, Exception):
            res = {**_row_base(records[i]), "changed": False, "corpus_available": True,
                   "prediction": "", "status": "agent_error", "well_formed": False,
                   "error": f"{type(res).__name__}: {res}", "n_llm_calls": 0}
        res["reused"] = False
        results[i] = res

    def _judge(i: int) -> dict:
        r = results[i]
        if r["status"] != "ok":
            return judge.judge_answer(r["question"], r["question_type"], r["ground_truth"], "")
        return judge.judge_answer(r["question"], r["question_type"], r["ground_truth"],
                                  r["prediction"], reference.get(r["question_uid"], ""))

    for i, jd in zip(to_run, run_concurrent(_judge, to_run, max_workers, "Agent judge", progress)):
        r = results[i]
        if isinstance(jd, Exception):
            jd = {"judge_score": None, "judge_reason": f"{type(jd).__name__}: {jd}", "judge_status": "error"}
        r["score"] = jd.get("judge_score")
        r.update({k: v for k, v in jd.items() if k != "judge_score"})
        if r["status"] == "ok" and jd.get("judge_status") != "ok":
            r["status"] = "judge_" + str(jd.get("judge_status"))

    for i, rec in enumerate(records):
        if results[i] is None:
            clean = results[clean_pos[rec["question_uid"]]]
            results[i] = {**clean, **_row_base(rec), "changed": False, "reused": True}

    out = pd.DataFrame(results)
    front = ["company", "fiscal_year", "question_id", "question_uid", "question_type",
             "perturbation_type", "perturbation_level", "perturbation_class", "gate_open",
             "changed", "reused", "answerable", "has_extracts", "corpus_available",
             "question", "ground_truth", "prediction", "status", "score", "well_formed"]
    return out[[c for c in front if c in out.columns] + [c for c in out.columns if c not in front]]


def build_store(cfb: pd.DataFrame, pages: pd.DataFrame | None = None,
                extractions: pd.DataFrame | None = None) -> EvidenceStore:
    """EvidenceStore from the saved corpus (and the latest extraction store, if any)."""
    from .corpus import company_documents, load_corpus
    from .extraction import load_latest_extraction

    pages = load_corpus() if pages is None else pages
    if extractions is None:
        extractions = load_latest_extraction()
    return EvidenceStore(pages, company_documents(cfb), extractions)
