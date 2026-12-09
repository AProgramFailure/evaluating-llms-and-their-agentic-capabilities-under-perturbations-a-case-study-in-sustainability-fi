"""Perturbation engine: determinism, the nested gate, each perturbation type and the shipped datasets."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib.perturbation import engine
from lib.perturbation._rng import make_rng, stable_seed
from lib.perturbation.domain.mcq_pertubators import permute_options, perturb_mcq_label_column
from lib.perturbation.text.sentence_pertubators import jitter_numbers

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_permute_options_tracks_correct_text(level):
    texts = ["a", "b", "c", "d"]
    for correct in range(4):
        for seed in range(50):
            new, idx = permute_options(texts, correct, level, make_rng(seed, correct, level))
            assert sorted(new) == sorted(texts)
            assert new[idx] == texts[correct]
            assert new != texts
            moved = sum(a != b for a, b in zip(new, texts))
            assert moved == {1: 2, 2: 3}.get(level, moved)


def test_label_column_updates_answer_key(mini_esg):
    out = perturb_mcq_label_column(df=mini_esg, option_columns=list("ABCD"), answer_column="answer",
                                   alpha=0.5, confidence=0.0, rng=make_rng(1))
    for (_, before), (_, after) in zip(mini_esg.iterrows(), out.iterrows()):
        assert after[after["answer"]] == before[before["answer"]]
        assert after["answer_original"] == before["answer"]


def _jit(text, seed=0, alpha=0.5):
    return jitter_numbers(text, alpha, 0.0, make_rng(seed))


def test_jitter_keeps_thousands_separator_and_decimals():
    for seed in range(30):
        out = _jit("more than 10,000 comments and 2,500.75 EUR, intensity 0.05", seed)
        nums = re.findall(r"\d[\d,]*\.?\d*", out)
        assert len(nums) == 3
        assert re.fullmatch(r"\d{1,3}(,\d{3})+", nums[0])
        assert re.fullmatch(r"\d{1,3}(,\d{3})*\.\d{2}", nums[1])
        assert re.fullmatch(r"\d+\.\d{2}", nums[2])
        assert nums[0] != "10,000" and nums[1] != "2,500.75" and nums[2] != "0.05"


@pytest.mark.parametrize("text", [
    "As of March 31, 2024 the plan was approved",
    "published on 31/12/2023 and 2023-12-31 at 14:30",
    "Scope 1, 2 and 3 emissions (GRI 305-1), see page 7 and Table 3",
    "FY2023, CO2, H2O, the 1st and 22nd, 5G, 24/7, code 007, 0 incidents",
    "between 2019 and 2030",
])
def test_jitter_leaves_identifiers_dates_and_years_alone(text):
    for seed in range(20):
        assert _jit(text, seed) == text


def test_jitter_changes_quantities_next_to_protected_text():
    out = _jit("In 2023 Scope 1 emissions were 12.5 MtCO2e, down 3% (page 7).", 3)
    assert "2023" in out and "Scope 1" in out and "page 7" in out
    assert "12.5" not in out and "3%" not in out


def test_jitter_respects_per_number_gate_and_bounds():
    text = " ".join(str(1000 + i) + ".0" for i in range(400))
    out = jitter_numbers(text, 0.10, 0.90, make_rng(5))
    before = np.array([float(x) for x in text.split()])
    after = np.array([float(x) for x in out.split()])
    changed = before != after
    assert 0.05 < changed.mean() < 0.16
    assert (np.abs(after / before - 1) <= 0.10 + 1e-3).all()


def test_stable_seed_is_stable_and_distinct():
    assert stable_seed(42, "cfb", "x") == stable_seed(42, "cfb", "x")
    assert stable_seed(42, "cfb", "x") != stable_seed(42, "cfb", "y")


@pytest.mark.parametrize("ptype", ["char", "token", "missing", "format", "numeric"])
def test_perturb_text_is_deterministic(ptype):
    text = " ".join(f"Sentence {i} reports {100 + i}.5 million EUR for site {i}." for i in range(12))
    a = engine.perturb_text(text, ptype, 3, seed_parts=(42, "t", "row1"), vocab=["x", "y"])
    b = engine.perturb_text(text, ptype, 3, seed_parts=(42, "t", "row1"), vocab=["x", "y"])
    c = engine.perturb_text(text, ptype, 3, seed_parts=(42, "t", "row2"), vocab=["x", "y"])
    assert a == b
    assert a != text
    assert a != c or ptype == "format"


def test_gate_is_nested_across_levels():
    for i in range(300):
        u = engine.gate_uniform("cfb", "char", f"row{i}")
        opened = [engine.gate_is_open("char", lvl, u) for lvl in (1, 2, 3)]
        assert opened == sorted(opened)
    rates = [np.mean([engine.gate_is_open("char", lvl, engine.gate_uniform("cfb", "char", f"r{i}"))
                      for i in range(4000)]) for lvl in (1, 2, 3)]
    assert rates == pytest.approx([0.10, 0.25, 0.50], abs=0.03)


def test_esgenius_variants_invariants_and_reproducibility(esg_raw):
    sample = esg_raw.head(60)
    v1 = engine.build_esgenius_variants(sample)
    v2 = engine.build_esgenius_variants(sample.iloc[::-1])
    assert engine.verify_esgenius(v1)["ok"]
    assert len(v1) == 60 * 19
    key = ["query_id", "perturbation_type", "perturbation_level"]
    pd.testing.assert_frame_equal(v1.sort_values(key).reset_index(drop=True),
                                  v2.sort_values(key).reset_index(drop=True))


def test_cfb_variants_invariants(cfb_raw):
    pytest.importorskip("spacy")
    variants, assets = engine.build_cfb_variants(cfb_raw.head(40))
    assert engine.verify_cfb(variants)["ok"]
    assert assets["vocab"] == sorted(assets["vocab"])
    assert not variants.loc[~variants.has_extracts, "changed"].any()


def test_shipped_datasets_satisfy_invariants_and_match_the_code(esg_raw, cfb_raw):
    """The CSVs in datasets/ are exactly what the engine produces from the raw files."""
    esg = pd.read_csv(ROOT / "datasets" / "esgenius_perturbed.csv")
    assert len(esg) == 1136 * 19 and engine.verify_esgenius(esg)["ok"]
    cfb = pd.read_csv(ROOT / "datasets" / "cfb_perturbed.csv")
    assert len(cfb) == 330 * 19 and engine.verify_cfb(cfb)["ok"]

    rebuilt = engine.build_esgenius_variants(esg_raw.head(40))
    shipped = esg[esg.query_id.isin(rebuilt.query_id)]
    key = ["query_id", "perturbation_type", "perturbation_level"]
    cols = ["answer", "A", "B", "C", "D", "source_text", "gate_open", "changed"]
    a = rebuilt.sort_values(key).reset_index(drop=True)[key + cols]
    b = shipped.sort_values(key).reset_index(drop=True)[key + cols]
    assert (a.astype(str).values == b.astype(str).values).all()


def test_perturb_evidence_gate_and_determinism():
    text = "Total Scope 1 emissions were 1,250 tCO2e. The plan covers 3 sites. Revenue grew."
    kw = dict(ptype="char", level=3, row_key="Acme|2023|Q1", assets={"vocab": ["x"], "pools": {}})
    assert engine.perturb_evidence(text, gate_open=False, **kw) == text
    assert engine.perturb_evidence(text, gate_open=True, ptype="none", level=0, row_key="k") == text
    out = engine.perturb_evidence(text, gate_open=True, **kw)
    assert out != text
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: engine.perturb_evidence(text, gate_open=True, **kw), range(32)))
    assert set(outs) == {out}
    other = engine.perturb_evidence(text, gate_open=True, **{**kw, "row_key": "Beta|2022|Q1"})
    assert other != out
