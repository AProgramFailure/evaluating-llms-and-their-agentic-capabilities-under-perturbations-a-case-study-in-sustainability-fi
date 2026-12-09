"""
Retrieval tools for the agent track.

``EvidenceStore`` holds the page corpus (and, when available, the LLM-extracted snippet
store). ``Toolbox`` is the set of tools handed to the sub-agents for ONE question:

* it is bound to the question's company — the agent cannot search other companies'
  reports and never has to guess a file name;
* every piece of evidence a tool returns passes through the question's perturbation
  (``perturb``), which is how the agent track receives perturbed data;
* tool outputs are bounded per item, never by cutting the serialised list, so every hit
  the agent asked for is visible to it;
* it records what was called and whether any returned evidence was actually changed.
"""
from __future__ import annotations

import math
import re
import threading
from collections import Counter

import pandas as pd

PASSAGE_CHARS = 1200
PASSAGE_OVERLAP = 150
PAGE_CHARS = 6000
SNIPPET_CHARS = 600
MAX_TOP_K = 8

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(str(text).lower())


def split_passages(text: str, max_chars: int = PASSAGE_CHARS, overlap: int = PASSAGE_OVERLAP) -> list[str]:
    """Split a page into overlapping passages, cutting at whitespace."""
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return [text] if text else []
    passages, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            cut = text.rfind(" ", start + max_chars // 2, end)
            end = cut if cut > start else end
        passages.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in passages if p]


class BM25:
    """Okapi BM25 over a small list of passages (pure Python, no dependencies)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.docs else 0.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        """BM25 score of every passage for the query (0 when no query term occurs)."""
        terms = [t for t in tokenize(query) if t in self.idf]
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = d.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
                    s += self.idf[t] * tf * (self.k1 + 1) / norm
            out.append(s)
        return out


class EvidenceStore:
    """Page corpus + optional extraction store, indexed per company on demand."""

    def __init__(self, pages: pd.DataFrame, company_docs: dict[str, list[str]],
                 extractions: pd.DataFrame | None = None):
        self.pages = pages
        self.company_docs = company_docs
        self.extractions = extractions if extractions is not None and len(extractions) else None
        self._docs_in_corpus = set(pages["document"].unique())
        self._index: dict[str, tuple[pd.DataFrame, BM25]] = {}
        self._lock = threading.Lock()

    def documents_for(self, company: str) -> list[str]:
        return [d for d in self.company_docs.get(company, []) if d in self._docs_in_corpus]

    def has_documents(self, company: str) -> bool:
        return bool(self.documents_for(company))

    def _company_index(self, company: str) -> tuple[pd.DataFrame, BM25]:
        with self._lock:
            if company not in self._index:
                docs = self.documents_for(company)
                rows = []
                for r in self.pages[self.pages["document"].isin(docs)].itertuples(index=False):
                    for i, passage in enumerate(split_passages(r.text)):
                        rows.append({"document": r.document, "page": int(r.page), "part": i, "text": passage})
                passages = pd.DataFrame(rows, columns=["document", "page", "part", "text"])
                self._index[company] = (passages, BM25(passages["text"].tolist()))
            return self._index[company]

    def toolbox(self, company: str, perturb=None) -> "Toolbox":
        return Toolbox(self, company, perturb)


TOOLS_SCHEMA = """
Available tools (the company's reports are already selected — never pass a company name):

1. search_documents(query, top_k)
   Full-text search over every page of the company's report(s). `query` is a short list of
   keywords (e.g. "Scope 1 emissions tCO2e 2023"). Returns the best passages with document and page.
2. get_page(page, document)
   Full text of one page (use a page number returned by search_documents; `document` is optional
   when the company has a single report).
3. search_extractions(keyword, extract_type, top_k)
   Search the pre-extracted key facts (type: table | narrative | kpi | header | footnote | other).
4. get_document_metadata()
   The company's report(s): name and number of pages.
"""


class Toolbox:
    """Tools for one question. Thread-safe: sub-agents share it and call it concurrently."""

    def __init__(self, store: EvidenceStore, company: str, perturb=None):
        self.store = store
        self.company = company
        self._perturb = perturb
        self._lock = threading.Lock()
        self.calls: list[str] = []
        self.n_evidence_items = 0
        self.n_evidence_changed = 0

    def _evidence(self, text: str) -> str:
        # every tool returns its text through here, so the agent only ever sees the perturbed version
        text = "" if text is None else str(text)
        out = self._perturb(text) if (self._perturb and text) else text
        with self._lock:
            self.n_evidence_items += 1
            self.n_evidence_changed += int(out != text)
        return out

    @property
    def evidence_changed(self) -> bool:
        return self.n_evidence_changed > 0

    # the model sometimes adds arguments of its own; **_ignored drops them instead of failing the call
    def search_documents(self, query: str = "", top_k: int = 5, **_ignored) -> list[dict]:
        """Best-matching pages of the company's reports for a keyword query."""
        passages, bm25 = self.store._company_index(self.company)
        if not str(query or "").strip():
            return [{"error": "search_documents needs a 'query' with keywords, e.g. \"Scope 1 emissions 2023\""}]
        if passages.empty:
            return []
        top_k = max(1, min(int(top_k or 5), MAX_TOP_K))
        scores = bm25.scores(str(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        hits = []
        for i in order:
            if scores[i] <= 0:
                continue
            row = passages.iloc[i]
            hits.append({"document": row["document"], "page": int(row["page"]),
                         "score": round(float(scores[i]), 2), "text": self._evidence(row["text"])})
        return hits

    def get_page(self, page: int = None, document: str = None, **_ignored) -> dict:
        """Full text of one page (a partial document name is enough)."""
        docs = self.store.documents_for(self.company)
        if document:
            matches = [d for d in docs if d == document or str(document).lower() in d.lower()]
            docs = matches or docs
        try:
            page = int(page)
        except (TypeError, ValueError):
            return {"error": "page must be a page number"}
        pages = self.store.pages
        row = pages[pages["document"].isin(docs) & (pages["page"] == page)]
        if row.empty:
            return {"error": f"page {page} not found in {docs}"}
        r = row.iloc[0]
        text = " ".join(str(r["text"]).split())
        return {"document": r["document"], "page": int(r["page"]),
                "truncated": len(text) > PAGE_CHARS, "text": self._evidence(text[:PAGE_CHARS])}

    def search_extractions(self, keyword: str = None, extract_type: str = None, top_k: int = 8, **_ignored) -> list[dict]:
        """Pre-extracted facts (KPIs, tables, narrative) that mention the keyword, most relevant first."""
        ext = self.store.extractions
        if ext is None:
            return [{"note": "no pre-extracted facts available; use search_documents"}]
        df = ext[ext["document"].isin(self.store.documents_for(self.company))]
        if keyword:
            kw = str(keyword)
            mask = (df["content"].fillna("").str.contains(kw, case=False, regex=False)
                    | df["title"].fillna("").str.contains(kw, case=False, regex=False))
            df = df[mask]
        if extract_type:
            df = df[df["type"].fillna("").str.contains(str(extract_type), case=False, regex=False)]
        top_k = max(1, min(int(top_k or 8), MAX_TOP_K))
        df = df.sort_values("relevance_score", ascending=False).head(top_k)
        return [{"document": r.document, "pages": f"{int(r.page_start)}-{int(r.page_end)}",
                 "type": r.type, "relevance_score": r.relevance_score,
                 "title": self._evidence(str(r.title)[:150]),
                 "content": self._evidence(str(r.content)[:SNIPPET_CHARS])}
                for r in df.itertuples(index=False)]

    def get_document_metadata(self, **_ignored) -> list[dict]:
        pages = self.store.pages
        out = []
        for doc in self.store.documents_for(self.company):
            d = pages[pages["document"] == doc]
            out.append({"document": doc, "pages_with_text": int(d["page"].nunique()),
                        "last_page": int(d["page"].max())})
        return out

    TOOL_NAMES = ("search_documents", "get_page", "search_extractions", "get_document_metadata")

    def call(self, name: str, args: dict | None):
        """Run a tool by name. Unknown tools and bad arguments return an error payload."""
        with self._lock:
            self.calls.append(str(name))
        if name not in self.TOOL_NAMES:
            return {"error": f"Unknown tool: {name}. Available: {list(self.TOOL_NAMES)}"}
        try:
            return getattr(self, name)(**(args if isinstance(args, dict) else {}))
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
