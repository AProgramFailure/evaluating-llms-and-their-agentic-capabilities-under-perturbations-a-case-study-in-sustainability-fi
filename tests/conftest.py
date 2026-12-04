"""Shared fixtures. No test calls a real LLM: ``fake_llm`` replaces ``llm_client.chat``."""
import json
import re
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.llm import llm_client


_QUANTITY = re.compile(r"(\d[\d,.]*\d|\d)\s+(?:tCO2e|million|tonnes)")


class FakeLLM:
    """
    Deterministic stand-in for ``llm_client.chat``. What it returns depends only on the
    prompt, like a temperature-0 model:

    MCQ prompt        the letter of the option whose text contains "RIGHT"
                      ("Z" if the source text does not contain "EVIDENCE")
    CFB answer prompt "Final Answer: <first number in the extracts>" or "Not available …"
    judge prompt      {"score": 1.0} if the model answer contains the ground truth, else 0.2
    sub-agent         one search_documents call, then an answer quoting the first hit
    supervisor        JSON answer built from the sub-agent findings
    division / extraction agents   valid JSON

    Any prompt containing "FAIL_CALL" returns a failed call (status "error").
    Any prompt containing "BAD_JSON" returns text that is not JSON.
    """

    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, messages, *, n=None, max_tokens=None, **kwargs):
        prompt = "\n".join(m["content"] for m in messages)
        with self._lock:
            self.calls.append({"messages": messages, "n": n, "prompt": prompt})
        res = llm_client.ChatResult(attempts=1, latency_ms=10.0, total_latency_ms=10.0,
                                    prompt_tokens=len(prompt) // 4, completion_tokens=5,
                                    model="fake", model_n=n or 1)
        res.cost_usd = llm_client.cost_usd(res.prompt_tokens, res.completion_tokens, 1)
        if "FAIL_CALL" in prompt:
            res.status, res.error, res.latency_ms = "error", "APITimeoutError: Request timed out.", None
            res.attempts = 3
            return res
        res.text = self._reply(messages, prompt)
        return res

    def _reply(self, messages, prompt: str) -> str:
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "BAD_JSON" in prompt and "expert evaluator" in prompt:
            return "I cannot score this."
        if "multiple-choice" in prompt:
            if "Source Text:" in prompt and "EVIDENCE" not in prompt.split("Source Text:")[1]:
                return "Z"
            for letter in "ABCD":
                m = re.search(rf"^{letter}\. (.*)$", prompt, flags=re.MULTILINE)
                if m and "RIGHT" in m.group(1):
                    return letter
            return "Z"
        if "expert evaluator" in prompt:
            truth = prompt.split("Ground Truth:")[1].split("Model Answer:")[0].strip()
            answer = prompt.split("Model Answer:")[1].strip()
            score = 1.0 if truth and truth.lower() in answer.lower() else 0.2
            return json.dumps({"score": score, "reason": "fake judge"})
        if "Document extracts:" in prompt:
            extracts = prompt.split("Document extracts:")[1].split("Instructions:")[0]
            m = _QUANTITY.search(extracts)
            return f"Step 1: read.\nFinal Answer: {m.group(1)}" if m else "Not available in the retrieved information."
        if "document analyst" in system:
            return json.dumps({"strategy": "page", "reason": "fake", "split_points": [2, "Intro", 999]})
        if "financial document extractor" in system:
            return json.dumps({"chunks": [{"title": "t", "content": prompt[-80:], "type": "kpi",
                                           "relevance_score": 0.9}]})
        if "research agent" in system:
            observations = [m["content"] for m in messages if m["content"].startswith("Observation:")]
            if "LOOP_FOREVER" in prompt:
                return json.dumps({"action": "tool", "tool": "search_documents", "args": {"query": "emissions"}})
            if "BAD_JSON" in prompt and not any("not valid JSON" in m["content"] for m in messages):
                return "let me think about this"
            if not observations:
                return "```json\n" + json.dumps({"action": "tool", "tool": "search_documents",
                                                 "args": {"query": "emissions total", "top_k": 2}}) + "\n```"
            m = re.search(r'"text": "([^"]{0,200})', observations[-1])
            found = m.group(1) if m else ""
            num = _QUANTITY.search(found)
            return json.dumps({"action": "answer", "answer": num.group(1) if num else "Not available in the retrieved information.",
                               "sources": [{"document": "doc", "page": 1, "extract": found[:60]}]})
        if "supervisor" in system:
            m = re.search(r"Answer: (.+)", prompt)
            return json.dumps({"answer": m.group(1).strip() if m else "", "company": "X",
                               "fiscal_year": "2023", "documents_used": ["doc"], "pages_used": ["1"],
                               "document_extracts": [], "extract_types": [], "confidence": 0.9})
        return "ok"


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm_client, "chat", fake)
    monkeypatch.setattr(llm_client, "_thinking_verified", {1: True, 2: True, 3: True})
    return fake


@pytest.fixture(scope="session")
def esg_raw():
    return pd.read_csv(ROOT / "datasets" / "ESGenius_w_ref_1136q.csv")


@pytest.fixture(scope="session")
def cfb_raw():
    return pd.read_excel(ROOT / "datasets" / "Climate Finance Bench - Dataset.xlsx")


@pytest.fixture
def mini_esg():
    """Three MCQ rows; the correct option text contains RIGHT, the source contains EVIDENCE."""
    rows = []
    for i, key in enumerate(["A", "C", "D"]):
        opts = {o: f"wrong option {o}{i}" for o in "ABCD"}
        opts[key] = f"RIGHT option {i}"
        rows.append({"query_id": 100 + i, "new_id": i, "query": f"Question {i}?", "answer": key, **opts,
                     "Z": "Not sure", "ref_page": 1, "ref_doc": "d",
                     "source_text": f"EVIDENCE sentence one about item {i}. Second sentence with 1,250 tonnes. "
                                    f"Third sentence stating high confidence in 42.5 percent."})
    return pd.DataFrame(rows)


@pytest.fixture
def mini_cfb():
    """Four CFB questions: three with extracts, one without (ground truth "Not available")."""
    rows = [
        ("Acme", 2023, "Q1", "What are Scope 1 emissions?", "PE", "1,250",
         "acme_report.pdf", "doc1{page1}", "doc1{\nScope 1 emissions were 1,250 tCO2e in FY2023. Other sites reported 310.5, 420.5, 530.5 and 640.5 units. Acme operates in France.}"),
        ("Acme", 2023, "Q2", "Does Acme have a plan?", "LR", "Yes",
         "acme_report.pdf", "doc1{page2}", "doc1{\nAcme has adopted a transition plan. It covers 3 sites. The board reviews it.}"),
        ("Beta", 2022, "Q1", "What is the intensity?", "NR", "Not available in the retrieved information.",
         "beta_report.pdf", "doc1{}", "doc1{}"),
        ("Beta", 2022, "Q2", "What is revenue?", "PE", "500",
         "beta_report.pdf", "doc1{page1}", "doc1{\nRevenue was 500 million EUR. Beta is based in Berlin.}"),
    ]
    cols = ["Company's name", "Fiscal year", "Question ID", "Question", "Type of question", "Answer",
            "Documents", "Pages", "Document extracts"]
    df = pd.DataFrame(rows, columns=cols)
    df["Extract type"] = "narrative"
    return df


@pytest.fixture
def mini_pages():
    return pd.DataFrame([
        {"document": "acme_report", "index_group": "Other", "source": "pdf", "page": 1, "ocr": False,
         "text": "Acme sustainability report. Total Scope 1 emissions were 1,250 tCO2e in FY2023. "
                 "Site figures: 310.5, 420.5, 530.5, 640.5, 750.5, 860.5 and 970.5 units."},
        {"document": "acme_report", "index_group": "Other", "source": "pdf", "page": 2, "ocr": False,
         "text": "Acme has adopted a transition plan covering 3 sites. Governance is described here."},
        {"document": "beta_report", "index_group": "Other", "source": "pdf", "page": 1, "ocr": False,
         "text": "Beta annual report. Revenue was 500 million EUR and total emissions were 77 tonnes."},
    ])
