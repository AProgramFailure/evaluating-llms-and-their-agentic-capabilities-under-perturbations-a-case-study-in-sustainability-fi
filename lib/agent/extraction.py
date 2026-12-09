"""
Division + extraction agents: turn every report into a store of key facts.

Division agent    looks at an outline of the whole report (the opening of every page)
                  and proposes where to split it.
Chunking          honours the proposed page split points when they are valid page
                  numbers, and always caps the chunk size, so that **every character of
                  every page reaches the extraction agent** — nothing is truncated.
Extraction agent  extracts the meaningful facts of each chunk as typed snippets.

The store produced here backs the ``search_extractions`` tool. The agent can always
fall back to full-text search (``search_documents``), which needs no LLM.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from lib.evaluation.runs import EXPERIMENTS, git_commit
from lib.llm import llm_client
from lib.pipelines.common import run_concurrent

TASKS_DIR = EXPERIMENTS / "agent" / "tasks"
EXTRACTION_DIR = TASKS_DIR / "extraction"
CHUNK_CHARS = 7000
OUTLINE_CHARS_PER_PAGE = 160
OUTLINE_MAX_CHARS = 14000

DIVISION_SYSTEM = """You are a document analyst. You are given an outline of a PDF report: one line per page with the opening words of that page. Decide the best splitting strategy.
Return ONLY valid JSON, no markdown, no explanation.
Schema:
{
  "strategy": "page | section | semantic | fixed",
  "reason": "short justification",
  "split_points": [list of PAGE NUMBERS (integers) at which a new part starts]
}"""

EXTRACTION_SYSTEM = """You are a financial document extractor. Given a text chunk from a PDF, extract the most meaningful content.
Keep every figure exactly as written, with its unit, year and scope.
Return ONLY valid JSON, no markdown, no explanation.
Schema:
{
  "chunks": [
    {
      "title": "short label",
      "content": "extracted meaningful text",
      "type": "table | narrative | kpi | header | footnote | other",
      "relevance_score": 0.0-1.0
    }
  ]
}"""


def parse_json_object(text: str) -> dict | None:
    """First JSON object in ``text`` (markdown fences tolerated). None if there is none."""
    text = re.sub(r"```(?:json)?", "", text or "").strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def document_outline(pages: pd.DataFrame) -> str:
    lines = [f"[Page {int(r.page)}] {' '.join(str(r.text).split())[:OUTLINE_CHARS_PER_PAGE]}"
             for r in pages.itertuples(index=False)]
    outline = "\n".join(lines)
    if len(outline) > OUTLINE_MAX_CHARS:
        step = len(outline) // OUTLINE_MAX_CHARS + 1
        outline = "\n".join(lines[::step])
    return outline


def valid_split_points(split_points, page_numbers: list[int]) -> list[int]:
    """Keep only split points that are real page numbers of this document."""
    pages = set(page_numbers)
    out = set()
    for x in split_points or []:
        try:
            p = int(str(x).strip())
        except (TypeError, ValueError):
            continue
        if p in pages:
            out.add(p)
    return sorted(out)


def chunk_document(pages: pd.DataFrame, split_points: list[int] | None = None,
                   max_chars: int = CHUNK_CHARS) -> list[dict]:
    """
    Split a document into chunks of at most ``max_chars`` characters.

    A new chunk starts at every valid split point, and whenever adding the next page
    would exceed ``max_chars``. A single page longer than ``max_chars`` is cut into
    consecutive pieces. The concatenation of all chunk texts is the whole document.
    """
    splits = set(split_points or [])
    chunks, current, size = [], [], 0

    def flush():
        nonlocal current, size
        if current:
            chunks.append({
                "chunk_idx": len(chunks),
                "page_start": current[0][0], "page_end": current[-1][0],
                "text": "\n\n".join(f"[Page {p}]\n{t}" for p, t in current),
                "n_chars": sum(len(t) for _, t in current),
            })
        current, size = [], 0

    for r in pages.sort_values("page").itertuples(index=False):
        page, text = int(r.page), str(r.text)
        pieces = [text[i:i + max_chars] for i in range(0, len(text), max_chars)] or [""]
        for k, piece in enumerate(pieces):
            if current and ((k == 0 and page in splits) or size + len(piece) > max_chars):
                flush()
            current.append((page, piece))
            size += len(piece)
    flush()
    return chunks


def run_division_agent(document: str, pages: pd.DataFrame) -> tuple[dict, llm_client.ChatResult]:
    messages = [{"role": "system", "content": DIVISION_SYSTEM},
                {"role": "user", "content": f"PDF: {document}\n\n{document_outline(pages)}"}]
    res = llm_client.chat(messages, max_tokens=600)
    parsed = parse_json_object(res.text) if res.ok else None
    if parsed is None:
        parsed = {"strategy": "fixed", "reason": res.error or "unparseable division output", "split_points": []}
    return parsed, res


def run_extraction_agent(chunk_text: str, document: str) -> tuple[list[dict], str, llm_client.ChatResult]:
    messages = [{"role": "system", "content": EXTRACTION_SYSTEM},
                {"role": "user", "content": f"Source: {document}\n\n{chunk_text}"}]
    res = llm_client.chat(messages, max_tokens=2500)
    if not res.ok:
        return [], "error", res
    parsed = parse_json_object(res.text)
    if parsed is None or not isinstance(parsed.get("chunks"), list):
        return [], "parse_error", res
    items = [c for c in parsed["chunks"] if isinstance(c, dict)]
    return items, "ok", res


def run_extraction_pipeline(pages: pd.DataFrame, *, documents: list[str] | None = None,
                            max_workers: int = 12, progress: bool = True
                            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run division + extraction over the corpus. Returns (division, extraction, meta).

    meta has one row per document with ``chars_total`` and ``chars_sent``; they are equal
    by construction (asserted), i.e. the whole report was sent to the extraction agent.
    """
    llm_client.assert_thinking_off([llm_client.MODEL_N])
    documents = documents or sorted(pages["document"].unique())
    by_doc = {d: pages[pages["document"] == d] for d in documents}

    def _divide(doc):
        parsed, res = run_division_agent(doc, by_doc[doc])
        return doc, parsed, res

    division_rows, jobs, meta = [], [], {}
    for doc, parsed, res in run_concurrent(_divide, documents, max_workers, "Division", progress):
        page_numbers = by_doc[doc]["page"].astype(int).tolist()
        splits = valid_split_points(parsed.get("split_points"), page_numbers)
        chunks = chunk_document(by_doc[doc], splits)
        chars_total = int(by_doc[doc]["text"].str.len().sum())
        chars_sent = sum(c["n_chars"] for c in chunks)
        assert chars_sent == chars_total, f"{doc}: {chars_sent} of {chars_total} characters chunked"
        division_rows.append({
            "document": doc, "strategy": parsed.get("strategy"), "reason": parsed.get("reason"),
            "split_points_proposed": json.dumps(parsed.get("split_points", []), default=str),
            "split_points_used": json.dumps(splits), "num_chunks": len(chunks),
            "status": res.status, "input_tokens": res.prompt_tokens,
            "output_tokens": res.completion_tokens, "latency_ms": res.latency_ms, "model": res.model,
        })
        meta[doc] = {"document": doc, "index_group": by_doc[doc]["index_group"].iloc[0],
                     "total_pages": len(page_numbers), "num_chunks": len(chunks),
                     "chars_total": chars_total, "chars_sent": chars_sent,
                     "strategy": parsed.get("strategy")}
        jobs += [(doc, c) for c in chunks]

    def _extract(job):
        doc, chunk = job
        items, status, res = run_extraction_agent(chunk["text"], doc)
        return doc, chunk, items, status, res

    extraction_rows = []
    failed = {d: 0 for d in documents}
    n_items = {d: 0 for d in documents}
    for doc, chunk, items, status, res in run_concurrent(_extract, jobs, max_workers, "Extraction", progress):
        if status != "ok":
            failed[doc] += 1
        n_items[doc] += len(items)
        for item in items:
            extraction_rows.append({
                "document": doc, "chunk_idx": chunk["chunk_idx"],
                "page_start": chunk["page_start"], "page_end": chunk["page_end"],
                "title": item.get("title"), "content": item.get("content"),
                "type": item.get("type"), "relevance_score": item.get("relevance_score"),
                "input_tokens": res.prompt_tokens, "output_tokens": res.completion_tokens,
                "latency_ms": res.latency_ms, "model": res.model,
            })
    for doc in documents:
        meta[doc].update({"num_extractions": n_items[doc], "chunks_failed": failed[doc]})

    extraction = pd.DataFrame(extraction_rows, columns=[
        "document", "chunk_idx", "page_start", "page_end", "title", "content", "type",
        "relevance_score", "input_tokens", "output_tokens", "latency_ms", "model"])
    extraction["relevance_score"] = pd.to_numeric(extraction["relevance_score"], errors="coerce")
    return pd.DataFrame(division_rows), extraction, pd.DataFrame(list(meta.values()))


def save_extraction(division: pd.DataFrame, extraction: pd.DataFrame, meta: pd.DataFrame,
                    tasks_dir: Path = TASKS_DIR) -> dict:
    """Save the three tables under one timestamp, with a manifest next to the extraction table."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = {}
    for name, df in (("division", division), ("extraction", extraction), ("meta", meta)):
        d = tasks_dir / name
        d.mkdir(parents=True, exist_ok=True)
        paths[name] = d / f"{name}_{ts}.csv"
        df.to_csv(paths[name], index=False)
    manifest = {"created_at": datetime.now().isoformat(timespec="seconds"),
                "files": {k: v.name for k, v in paths.items()},
                "n_documents": int(len(meta)), "n_chunks": int(meta["num_chunks"].sum()),
                "n_extractions": int(len(extraction)),
                "chunks_failed": int(meta["chunks_failed"].sum()),
                "git_commit": git_commit(), "llm": llm_client.describe()}
    (tasks_dir / "extraction" / f"extraction_{ts}.manifest.json").write_text(json.dumps(manifest, indent=2))
    return paths


def load_latest_extraction(extraction_dir: Path = EXTRACTION_DIR) -> pd.DataFrame | None:
    """Latest extraction store written by :func:`save_extraction`, or None if there is none."""
    manifests = sorted(Path(extraction_dir).glob("extraction_*.manifest.json"))
    if not manifests:
        return None
    manifest = json.loads(manifests[-1].read_text())
    path = Path(extraction_dir) / manifest["files"]["extraction"]
    return pd.read_csv(path) if path.exists() else None


def extraction_cost(extraction_dir: Path = EXTRACTION_DIR) -> float | None:
    """
    One-time LLM cost of the latest extraction store: one division call per report plus one call per
    chunk. A chunk that failed or yielded no fact left no row, so this slightly undercounts.
    """
    manifests = sorted(Path(extraction_dir).glob("extraction_*.manifest.json"))
    if not manifests:
        return None
    manifest = json.loads(manifests[-1].read_text())
    tasks = Path(extraction_dir).parent
    extraction = pd.read_csv(Path(extraction_dir) / manifest["files"]["extraction"])
    calls = [extraction.drop_duplicates(["document", "chunk_idx"])]
    division = tasks / "division" / manifest["files"]["division"]
    if division.exists():
        calls.append(pd.read_csv(division))
    tokens = pd.concat(calls)[["input_tokens", "output_tokens"]].sum()
    return llm_client.cost_usd(tokens["input_tokens"], tokens["output_tokens"], manifest["llm"]["model_n"])
