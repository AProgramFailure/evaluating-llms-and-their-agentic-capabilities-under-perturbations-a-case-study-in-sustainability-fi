"""
Document corpus for the agent track: the full text of every CFB report, page by page.

The corpus is the ground the agent retrieves from. It is built from the source PDFs
(``documents/cfb``) when they are on disk. The PDFs are not in the repository, so for
documents whose PDF is missing the builder falls back to the page text that was
extracted from the same PDFs with PyMuPDF during the first extraction run and is stored
in ``datasets/experiments/legacy_v1/agent/tasks/extraction`` (the ``original_chunk``
column holds the complete text of each report with ``[Page N]`` markers).

Company → document mapping comes from the benchmark itself (the ``Documents`` column
of the CFB dataset), never from matching company names against file names.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from lib.evaluation.runs import EXPERIMENTS, PROJECT_ROOT

CORPUS_DIR = EXPERIMENTS / "agent" / "corpus"
PAGES_FILE = CORPUS_DIR / "pages.csv.gz"
CORPUS_MANIFEST = CORPUS_DIR / "corpus.manifest.json"
PDF_ROOT = PROJECT_ROOT / "documents" / "cfb"
LEGACY_EXTRACTION = EXPERIMENTS / "legacy_v1" / "agent" / "tasks" / "extraction" / "extraction_20260624_143048.csv"

_PAGE_MARK = re.compile(r"^\[Page (\d+)\]\n", flags=re.MULTILINE)


def document_id(filename: str) -> str:
    """Document id = PDF file name without the .pdf extension."""
    name = str(filename).strip()
    return name[:-4] if name.lower().endswith(".pdf") else name


def load_pdf_pages(pdf_path: Path) -> list[dict]:
    """[{page, text, ocr}] for every page with text. Tries OCR on pages without a text layer."""
    import fitz

    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text, used_ocr = page.get_text().strip(), False
            if not text:
                try:
                    text = page.get_textpage_ocr(full=True).extractText().strip()
                    used_ocr = bool(text)
                except Exception:
                    text = ""
            if text:
                pages.append({"page": i + 1, "text": text, "ocr": used_ocr})
    return pages


def build_corpus_from_pdfs(pdf_root: Path = PDF_ROOT) -> pd.DataFrame:
    rows = []
    for pdf in sorted(Path(pdf_root).rglob("*.pdf")):
        group = pdf.relative_to(pdf_root).parts[0]
        for p in load_pdf_pages(pdf):
            rows.append({"document": pdf.stem, "index_group": group, "source": "pdf", **p})
    return pd.DataFrame(rows, columns=["document", "index_group", "source", "page", "text", "ocr"])


def build_corpus_from_legacy_text(path: Path = LEGACY_EXTRACTION) -> pd.DataFrame:
    """Rebuild page text from the stored full-document text of the first extraction run."""
    if not Path(path).exists():
        return pd.DataFrame(columns=["document", "index_group", "source", "page", "text", "ocr"])
    df = (pd.read_csv(path, usecols=["document", "index", "original_chunk"])
            .drop_duplicates(subset="document"))
    rows = []
    for _, r in df.iterrows():
        parts = _PAGE_MARK.split(str(r["original_chunk"]))
        for page_no, text in zip(parts[1::2], parts[2::2]):
            text = text.strip()
            if text:
                rows.append({"document": r["document"], "index_group": r["index"],
                             "source": "legacy_text", "page": int(page_no), "text": text, "ocr": False})
    return pd.DataFrame(rows, columns=["document", "index_group", "source", "page", "text", "ocr"])


def build_corpus(pdf_root: Path = PDF_ROOT, legacy_path: Path = LEGACY_EXTRACTION) -> pd.DataFrame:
    """PDF text where the PDF is on disk, stored legacy text for the other documents."""
    from_pdf = build_corpus_from_pdfs(pdf_root) if Path(pdf_root).exists() else build_corpus_from_legacy_text(Path("/nonexistent"))
    legacy = build_corpus_from_legacy_text(legacy_path)
    legacy = legacy[~legacy["document"].isin(set(from_pdf["document"]))]
    pages = pd.concat([from_pdf, legacy], ignore_index=True)
    return pages.sort_values(["document", "page"]).reset_index(drop=True)


def save_corpus(pages: pd.DataFrame, cfb: pd.DataFrame | None = None,
                pages_file: Path = PAGES_FILE, manifest_file: Path = CORPUS_MANIFEST) -> dict:
    """Save the pages (gzipped CSV) and a manifest of what the corpus covers."""
    pages_file.parent.mkdir(parents=True, exist_ok=True)
    pages.to_csv(pages_file, index=False, compression="gzip")
    per_doc = pages.groupby("document").agg(pages=("page", "nunique"),
                                            chars=("text", lambda s: int(s.str.len().sum())),
                                            source=("source", "first"))
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_documents": int(per_doc.shape[0]),
        "n_pages": int(len(pages)),
        "n_chars": int(pages["text"].str.len().sum()),
        "sources": pages.groupby("source")["document"].nunique().to_dict(),
        "ocr_pages": int(pages["ocr"].sum()),
        "documents": {d: {"pages": int(r.pages), "chars": int(r.chars), "source": r.source}
                      for d, r in per_doc.iterrows()},
    }
    if cfb is not None:
        cov = corpus_coverage(pages, cfb)
        manifest["companies_without_documents"] = sorted(cov.loc[~cov["in_corpus"], "company"].unique())
    manifest_file.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_corpus(pages_file: Path = PAGES_FILE) -> pd.DataFrame:
    if not Path(pages_file).exists():
        raise FileNotFoundError(
            f"{pages_file} not found. Build it with notebooks/agent/extraction.ipynb "
            "(or lib.agent.corpus.build_corpus + save_corpus)."
        )
    return pd.read_csv(pages_file, compression="gzip")


def company_documents(cfb: pd.DataFrame) -> dict[str, list[str]]:
    """company → document ids, from the benchmark's ``Documents`` column."""
    col_company = "Company's name" if "Company's name" in cfb.columns else "company"
    col_docs = "Documents" if "Documents" in cfb.columns else "documents_src"
    mapping: dict[str, list[str]] = {}
    for company, docs in cfb[[col_company, col_docs]].dropna().drop_duplicates().itertuples(index=False):
        for name in re.split(r"[;\n]+", str(docs)):
            if name.strip():
                mapping.setdefault(company, [])
                doc = document_id(name)
                if doc not in mapping[company]:
                    mapping[company].append(doc)
    return mapping


def corpus_coverage(pages: pd.DataFrame, cfb: pd.DataFrame) -> pd.DataFrame:
    """One row per (company, document): is the document in the corpus, with how much text."""
    per_doc = pages.groupby("document").agg(n_pages=("page", "nunique"),
                                            n_chars=("text", lambda s: int(s.str.len().sum())))
    rows = []
    for company, docs in sorted(company_documents(cfb).items()):
        for doc in docs:
            found = doc in per_doc.index
            rows.append({"company": company, "document": doc, "in_corpus": found,
                         "n_pages": int(per_doc.at[doc, "n_pages"]) if found else 0,
                         "n_chars": int(per_doc.at[doc, "n_chars"]) if found else 0})
    return pd.DataFrame(rows)
