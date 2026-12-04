"""
Experiment perturbation engine — the single source of truth for both tracks.

The LLM track perturbs the evidence that is put in the prompt (ESGenius ``source_text``
and options, CFB ``Document extracts``). The agent track perturbs the evidence its
retrieval tools return. Both go through :func:`perturb_text`, with the same levels,
the same gate and the same seeds, so "numeric level 2" means the same thing everywhere.

Design
------
Level → (alpha, confidence), see ``LEVEL_TO_PARAMS``:

* ``confidence`` is the row gate: the probability that a row is left untouched.
  For ``numeric`` the gate is applied per number instead of per row.
* ``alpha`` is the magnitude once a row is perturbed.

Rigor guarantees
----------------
* **Reproducible.** Every (dataset, type, level, row) gets its own stable seed
  (:func:`lib.perturbation._rng.stable_seed`); no global random state is used.
* **Nested gate.** One uniform draw per (row, type) decides the gate for all levels, so
  the rows perturbed at level 1 are a subset of those at level 2, which are a subset of
  level 3. The same draw is reused by the agent track, so both tracks treat the same
  questions.
* **Ground truth stays valid.** The correct answer *text* is never altered. When MCQ
  option texts move, the answer key moves with them (``answer_original`` keeps the old key).
* **Treatment is recorded.** ``gate_open`` says a row was selected, ``changed`` says the
  model input actually differs from the clean row. Drift must be read on ``changed`` rows.
* **Classes are explicit.** ``perturbation_class`` separates surface ``noise`` (meaning
  preserved; the right answer does not change), ``information_loss`` (evidence removed;
  abstaining can be the right behaviour) and ``fact_altering`` (evidence now contradicts
  the ground truth; the score measures error propagation, not model fragility).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from ._rng import make_pyrng, make_rng
from .domain.esg_pertubators import swap_confidence_phrases
from .domain.mcq_pertubators import permute_options
from .text.character_pertubators import _char_corrupt
from .text.entity_pertubators import build_entity_pools, get_nlp, swap_entities
from .text.sentence_pertubators import drop_sentences, format_text, jitter_numbers
from .text.token_pertubators import _build_vocab, _detokenize, _token_corrupt, _tokenize

BASE_SEED = 42
LEVELS = (1, 2, 3)

LEVEL_TO_PARAMS = {
    1: {"alpha": 0.10, "confidence": 0.90},
    2: {"alpha": 0.25, "confidence": 0.75},
    3: {"alpha": 0.50, "confidence": 0.50},
}

ESG_TYPES = ("numeric", "missing", "label", "format", "char", "token")
CFB_TYPES = ("numeric", "missing", "entity", "format", "char", "token")

PERTURBATION_CLASS = {
    "none":    "none",
    "char":    "noise",
    "token":   "noise",
    "format":  "noise",
    "label":   "noise",
    "missing": "information_loss",
    "numeric": "fact_altering",
    "entity":  "fact_altering",
}

ESG_OPTIONS = ["A", "B", "C", "D"]
CFB_EXTRACT_COL = "Document extracts"
CFB_KEY_COLS = ["Company's name", "Fiscal year", "Question ID"]

_EMPTY_DOC_RE = re.compile(r"doc\d+\{\s*\}")
_NOT_AVAILABLE_RE = re.compile(r"^\W*not available\b", re.IGNORECASE)

_NLP_LOCK = threading.Lock()


def gate_uniform(dataset: str, ptype: str, row_key: str, base_seed: int = BASE_SEED) -> float:
    """One U(0,1) draw per (dataset, type, row), shared by all levels and both tracks."""
    return float(make_rng(base_seed, "gate", dataset, ptype, row_key).random())


def gate_is_open(ptype: str, level: int, u: float) -> bool:
    """True if the row is selected for perturbation at this level (nested across levels)."""
    if ptype == "none" or level == 0:
        return False
    if ptype == "numeric":
        return True
    return u < 1.0 - LEVEL_TO_PARAMS[level]["confidence"]


def _n_corruptions(n_units: int, alpha: float, confidence: float, rng) -> int:
    """Number of edits ~ Normal(n·alpha, n·alpha·(1-confidence)), clipped to [0, n]."""
    mean = n_units * alpha
    return int(np.clip(rng.normal(mean, mean * (1 - confidence)), 0, n_units))


def perturb_text(
    text: str,
    ptype: str,
    level: int,
    *,
    seed_parts: tuple,
    vocab: list[str] | None = None,
    pools: dict | None = None,
    doc=None,
    confidence_phrases: bool = False,
    confidence_phrases_gate: bool = True,
) -> str:
    """
    Apply perturbation ``ptype`` at ``level`` to one text. No row gate is applied here
    (``numeric`` keeps its per-number gate). Deterministic for given ``seed_parts``.

    vocab  : token vocabulary for ``token`` (insert / replace draw from it).
    pools  : spaCy entity pools for ``entity``.
    doc    : pre-parsed spaCy doc for ``entity`` (parsed on demand if None).
    confidence_phrases : ESGenius ``numeric`` also swaps IPCC confidence phrases
        (only if ``confidence_phrases_gate`` is True, i.e. the row gate is open).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return text
    text = str(text)
    if ptype == "none" or level == 0 or not text:
        return text
    params = LEVEL_TO_PARAMS[level]
    alpha, confidence = params["alpha"], params["confidence"]
    rng = make_rng(*seed_parts, ptype, level)

    if ptype == "char":
        n = _n_corruptions(len(text), alpha, confidence, rng)
        return _char_corrupt(text, n, rng=make_pyrng(*seed_parts, ptype, level, "py"))
    if ptype == "token":
        tokens = _tokenize(text)
        n = _n_corruptions(len(tokens), alpha, confidence, rng)
        corrupted = _token_corrupt(tokens, n, vocab or sorted(set(tokens)) or ["[UNK]"],
                                   rng=make_pyrng(*seed_parts, ptype, level, "py"))
        return _detokenize(corrupted)
    if ptype == "missing":
        return drop_sentences(text, alpha, rng)
    if ptype == "format":
        return format_text(text, level, rng)
    if ptype == "numeric":
        out = text
        if confidence_phrases and confidence_phrases_gate:
            out = swap_confidence_phrases(out, alpha, rng)
        return jitter_numbers(out, alpha, confidence, rng)
    if ptype == "entity":
        if doc is None:
            with _NLP_LOCK:
                doc = get_nlp()(text)
        return swap_entities(text, doc, pools or {}, alpha, rng)
    raise ValueError(f"Unknown text perturbation type: {ptype!r}")


def esg_row_key(row) -> str:
    return str(row["query_id"])


def cfb_row_key(row) -> str:
    return f"{row[CFB_KEY_COLS[0]]}|{row[CFB_KEY_COLS[1]]}|{row[CFB_KEY_COLS[2]]}"


def clean_extracts(value) -> str:
    """Extract text as shown to the model: NaN → '', empty ``docN{}`` placeholders removed."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    return _EMPTY_DOC_RE.sub("", str(value)).strip()


def annotate_cfb(cfb: pd.DataFrame) -> pd.DataFrame:
    """
    Add analysis flags that do not depend on the perturbation:

    question_uid   stable key "company|fiscal year|question id"
    has_extracts   the benchmark provides evidence text for this question
    answerable     the ground truth is a real answer (not "Not available …")
    """
    out = cfb.copy()
    out["question_uid"] = out.apply(cfb_row_key, axis=1)
    out["has_extracts"] = out[CFB_EXTRACT_COL].map(lambda v: clean_extracts(v) != "")
    out["answerable"] = ~out["Answer"].fillna("").astype(str).map(
        lambda a: bool(_NOT_AVAILABLE_RE.search(a))
    )
    return out


def build_esgenius_variants(esg: pd.DataFrame, base_seed: int = BASE_SEED) -> pd.DataFrame:
    """ESGenius: clean rows + 6 perturbation types × 3 levels (19 variants per question)."""
    base = esg.copy()
    base["answer_original"] = base["answer"]
    keys = base.apply(esg_row_key, axis=1).tolist()

    clean = base.assign(perturbation_type="none", perturbation_level=0,
                        perturbation_class="none", gate_open=False, changed=False)
    frames = [clean]

    for ptype in ESG_TYPES:
        gates = [gate_uniform("esgenius", ptype, k, base_seed) for k in keys]
        for level in LEVELS:
            variant = base.copy()
            gate_open, changed = [], []
            for pos, (idx, row) in enumerate(base.iterrows()):
                is_open = gate_is_open(ptype, level, gates[pos])
                seed_parts = (base_seed, "esgenius", keys[pos])
                row_changed = False
                if ptype == "label":
                    if is_open and row["answer"] in ESG_OPTIONS:
                        texts = [row[o] for o in ESG_OPTIONS]
                        new_texts, new_idx = permute_options(
                            texts, ESG_OPTIONS.index(row["answer"]), level,
                            make_rng(*seed_parts, ptype, level),
                        )
                        for o, t in zip(ESG_OPTIONS, new_texts):
                            variant.at[idx, o] = t
                        variant.at[idx, "answer"] = ESG_OPTIONS[new_idx]
                        row_changed = [str(t) for t in new_texts] != [str(t) for t in texts]
                elif is_open:
                    old = row["source_text"]
                    new = perturb_text(
                        old, ptype, level, seed_parts=seed_parts,
                        confidence_phrases=(ptype == "numeric"),
                        confidence_phrases_gate=(
                            gates[pos] < 1.0 - LEVEL_TO_PARAMS[level]["confidence"]
                        ),
                    )
                    variant.at[idx, "source_text"] = new
                    row_changed = str(new) != str(old)
                gate_open.append(is_open)
                changed.append(bool(row_changed))
            variant["perturbation_type"] = ptype
            variant["perturbation_level"] = level
            variant["perturbation_class"] = PERTURBATION_CLASS[ptype]
            variant["gate_open"] = gate_open
            variant["changed"] = changed
            frames.append(variant)

    return pd.concat(frames, ignore_index=True)


def build_cfb_assets(cfb: pd.DataFrame) -> dict:
    """
    Token vocabulary and spaCy entity pools built from the clean CFB extracts.
    Words glued to the ``docN{ … }`` wrapper of the extracts are left out of the vocabulary,
    so that token noise inserts report words, not markup.
    """
    texts = cfb[CFB_EXTRACT_COL]
    vocab = [w for w in _build_vocab(texts) if "{" not in w and "}" not in w]
    return {"vocab": vocab or ["[UNK]"], "pools": build_entity_pools(texts)}


def build_cfb_variants(
    cfb: pd.DataFrame, base_seed: int = BASE_SEED, assets: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Climate Finance Bench: clean rows + 6 perturbation types × 3 levels.
    Returns (variants, assets). ``assets`` (vocab + entity pools) is also what the agent
    track needs to perturb retrieved evidence the same way.
    """
    base = annotate_cfb(cfb)
    assets = assets or build_cfb_assets(base)
    keys = base["question_uid"].tolist()

    valid = base[CFB_EXTRACT_COL].notna()
    with _NLP_LOCK:
        docs_list = list(get_nlp().pipe(base.loc[valid, CFB_EXTRACT_COL].astype(str).tolist()))
    docs = dict(zip(base.loc[valid].index, docs_list))

    clean = base.assign(perturbation_type="none", perturbation_level=0,
                        perturbation_class="none", gate_open=False, changed=False)
    frames = [clean]

    for ptype in CFB_TYPES:
        gates = [gate_uniform("cfb", ptype, k, base_seed) for k in keys]
        for level in LEVELS:
            variant = base.copy()
            gate_open, changed = [], []
            for pos, (idx, row) in enumerate(base.iterrows()):
                is_open = gate_is_open(ptype, level, gates[pos])
                old = row[CFB_EXTRACT_COL]
                row_changed = False
                if is_open and row["has_extracts"]:
                    new = perturb_text(
                        old, ptype, level, seed_parts=(base_seed, "cfb", keys[pos]),
                        vocab=assets["vocab"], pools=assets["pools"], doc=docs.get(idx),
                    )
                    variant.at[idx, CFB_EXTRACT_COL] = new
                    row_changed = str(new) != str(old)
                gate_open.append(is_open)
                changed.append(bool(row_changed))
            variant["perturbation_type"] = ptype
            variant["perturbation_level"] = level
            variant["perturbation_class"] = PERTURBATION_CLASS[ptype]
            variant["gate_open"] = gate_open
            variant["changed"] = changed
            frames.append(variant)

    return pd.concat(frames, ignore_index=True), assets


def perturb_evidence(
    text: str,
    *,
    ptype: str,
    level: int,
    gate_open: bool,
    row_key: str,
    assets: dict | None = None,
    base_seed: int = BASE_SEED,
) -> str:
    """
    Perturb one piece of evidence returned by an agent tool, for the question ``row_key``.

    ``gate_open`` comes from the perturbed CFB dataset row, so the agent track perturbs
    exactly the questions the LLM track perturbs. The seed depends on the text itself,
    so the same passage is always corrupted the same way for a given question and level,
    whatever the order or thread in which tools are called.
    """
    if not gate_open or ptype == "none" or level == 0 or not text:
        return text
    assets = assets or {}
    digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]
    return perturb_text(
        text, ptype, int(level),
        seed_parts=(base_seed, "cfb-agent", row_key, digest),
        vocab=assets.get("vocab"), pools=assets.get("pools"),
    )


def save_assets(assets: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(assets, ensure_ascii=False, sort_keys=True))
    return path


def load_assets(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def file_sha256(path: Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n_hex]


def verify_esgenius(variants: pd.DataFrame) -> dict:
    """
    Invariants of the ESGenius variants. Raises AssertionError if one is violated.

    1. Every variant has the same questions as the clean rows.
    2. The answer key always points at the original correct option text.
    3. Options are a permutation of the clean options (no text lost or invented).
    4. Only ``label`` touches options / the key; only the other types touch ``source_text``.
    5. ``changed`` is exactly "the model input differs from the clean row".
    6. Gate is nested: changed at level L implies gate open at every higher level.
    """
    clean = variants[variants.perturbation_type == "none"].set_index("query_id")
    correct_text = pd.Series(
        [clean.at[q, clean.at[q, "answer"]] for q in clean.index], index=clean.index
    ).astype(str)
    n_checked = 0
    for (ptype, level), g in variants.groupby(["perturbation_type", "perturbation_level"]):
        g = g.set_index("query_id")
        assert g.index.equals(clean.index), f"row mismatch in {ptype} L{level}"
        pointed = pd.Series([str(g.at[q, g.at[q, "answer"]]) for q in g.index], index=g.index)
        assert (pointed == correct_text).all(), f"answer key broken in {ptype} L{level}"
        assert (g["answer_original"] == clean["answer"]).all()
        same_opts = (g[ESG_OPTIONS].astype(str).values == clean[ESG_OPTIONS].astype(str).values).all(axis=1)
        same_src = (g["source_text"].astype(str).values == clean["source_text"].astype(str).values)
        sorted_g = np.sort(g[ESG_OPTIONS].astype(str).values, axis=1)
        sorted_c = np.sort(clean[ESG_OPTIONS].astype(str).values, axis=1)
        assert (sorted_g == sorted_c).all(), f"options not a permutation in {ptype} L{level}"
        if ptype == "label":
            assert same_src.all()
            assert (g["changed"].values == ~same_opts).all()
        else:
            assert same_opts.all() and (g["answer"] == clean["answer"]).all()
            assert (g["changed"].values == ~same_src).all()
        assert not (g["changed"] & ~g["gate_open"]).any()
        n_checked += len(g)
    for ptype in variants.perturbation_type.unique():
        if ptype in ("none", "numeric"):
            continue
        opened = {lvl: set(variants[(variants.perturbation_type == ptype) &
                                    (variants.perturbation_level == lvl) &
                                    variants.gate_open].query_id) for lvl in LEVELS}
        assert opened[1] <= opened[2] <= opened[3], f"gate not nested for {ptype}"
    return {"rows_checked": n_checked, "ok": True}


def verify_cfb(variants: pd.DataFrame) -> dict:
    """Invariants of the CFB variants (question, answer and keys never change)."""
    clean = variants[variants.perturbation_type == "none"].set_index("question_uid")
    fixed = ["Question", "Answer", "Type of question", "Documents", "Pages", "answerable", "has_extracts"]
    n_checked = 0
    for (ptype, level), g in variants.groupby(["perturbation_type", "perturbation_level"]):
        g = g.set_index("question_uid")
        assert g.index.equals(clean.index), f"row mismatch in {ptype} L{level}"
        for col in fixed:
            assert (g[col].fillna("∅").astype(str) == clean[col].fillna("∅").astype(str)).all(), \
                f"{col} modified in {ptype} L{level}"
        same = (g[CFB_EXTRACT_COL].fillna("∅").astype(str).values
                == clean[CFB_EXTRACT_COL].fillna("∅").astype(str).values)
        assert (g["changed"].values == ~same).all()
        assert not (g["changed"] & ~g["gate_open"]).any()
        assert not (g["changed"] & ~g["has_extracts"]).any()
        n_checked += len(g)
    for ptype in variants.perturbation_type.unique():
        if ptype in ("none", "numeric"):
            continue
        opened = {lvl: set(variants[(variants.perturbation_type == ptype) &
                                    (variants.perturbation_level == lvl) &
                                    variants.gate_open].question_uid) for lvl in LEVELS}
        assert opened[1] <= opened[2] <= opened[3], f"gate not nested for {ptype}"
    return {"rows_checked": n_checked, "ok": True}


def changed_counts(variants: pd.DataFrame) -> pd.DataFrame:
    """Rows selected by the gate and rows actually changed, per type × level."""
    v = variants[variants.perturbation_type != "none"]
    return (v.groupby(["perturbation_type", "perturbation_level"])
             .agg(n=("changed", "size"), gate_open=("gate_open", "sum"), changed=("changed", "sum"))
             .reset_index())
