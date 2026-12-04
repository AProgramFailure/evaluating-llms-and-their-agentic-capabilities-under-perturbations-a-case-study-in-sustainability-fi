import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from lib.evaluation import clear, drift, judge, runs, scoring


def _mcq(preds, truths):
    return pd.DataFrame({"prediction": preds, "ground_truth": truths, "question_type": "MCQ",
                         "status": ["ok" if p in "ABCDZ" else "invalid" for p in preds]})


def test_classification_metrics_separate_abstention_from_error():
    df = _mcq(["A", "B", "Z", "Z", "INVALID", "C"], ["A", "C", "A", "B", "D", "C"])
    m = scoring.classification_metrics(df)
    assert m["accuracy"] == pytest.approx(2 / 6)
    assert m["abstention_rate"] == pytest.approx(2 / 6)
    assert m["invalid_rate"] == pytest.approx(1 / 6)
    assert m["selective_accuracy"] == pytest.approx(2 / 3)


def test_confusion_matrix_accuracy_equals_mean_score():
    df = scoring.score_dataframe(_mcq(["A", "B", "Z", "D", "C", "Z"], ["A", "C", "A", "D", "C", "B"]))
    cm = scoring.confusion_matrix_report(df)
    assert cm["accuracy"] == pytest.approx(df["score"].mean())
    assert np.array(cm["confusion_matrix"]).sum() == len(df)
    assert cm["pred_labels"][-2:] == ["Z", "other"]


def test_assurance_counts_z_as_well_formed_and_failures_as_not():
    df = _mcq(["A", "Z", "INVALID", "B"], ["A", "A", "A", "A"])
    df.loc[3, "status"] = "error"
    assert scoring.assurance_score(df) == pytest.approx(0.5)
    cfb = pd.DataFrame({
        "question_type": ["PE", "NR", "NR", "LR", "LR"],
        "prediction": ["1,250 tCO2e", "Step 1 ... Final Answer: 5", "5", "", "Not available in the retrieved information."],
        "status": ["ok"] * 5,
    })
    assert scoring.assurance_score(cfb) == pytest.approx(3 / 5)


def test_efficacy_macro_averages_types_and_maps_nr_to_reasoning():
    df = pd.DataFrame({"question_type": ["PE"] * 2 + ["NR"] * 10 + ["LR"] * 2,
                       "score": [1.0, 1.0] + [0.0] * 10 + [1.0, 1.0]})
    w = scoring.TASK_EFFICACY_WEIGHTS
    expected = (w["extraction"] * 1.0 + w["reasoning"] * 0.5) / (w["extraction"] + w["reasoning"])
    assert scoring.efficacy_score(df) == pytest.approx(expected)
    assert scoring.QUESTION_TYPE_NAMES == {"PE": "Pure Extraction", "NR": "Numerical Reasoning",
                                           "LR": "Logical Reasoning"}


@pytest.mark.parametrize("text,score", [
    ('{"score": 0.7, "reason": "ok"}', 0.7),
    ('```json\n{"score": 1.4, "reason": "too high"}\n```', 1.0),
    ('Here is my verdict {"score": 0.25, "reason": "uses {braces} inside"} thanks', 0.25),
    ('"score": 0.5 but the JSON is broken', 0.5),
    ("no score at all", None),
])
def test_parse_judge(text, score):
    assert judge.parse_judge(text)["score"] == score


def test_judge_prompt_uses_reference_evidence_and_official_type_names():
    prompt = judge.build_judge_prompt("Q?", "NR", "42", "41", "clean evidence 42")
    assert "Numerical Reasoning (NR)" in prompt and "clean evidence 42" in prompt
    assert "Logical Reasoning" in judge.build_judge_prompt("Q?", "LR", "a", "b")
    assert "Pure Extraction" in judge.build_judge_prompt("Q?", "PE", "a", "b")


def test_judge_does_not_score_a_missing_answer(fake_llm):
    out = judge.judge_answer("Q?", "PE", "42", "")
    assert out["judge_score"] is None and out["judge_status"] == "skipped_no_answer"
    assert fake_llm.calls == []


def test_judge_reports_unparseable_output(fake_llm):
    out = judge.judge_answer("Q? BAD_JSON", "PE", "42", "42")
    assert out["judge_score"] is None and out["judge_status"] == "parse_error"


def _paired_frame(n=200, effect=0.05, changed_share=0.5, seed=0):
    """Scores with large between-question spread and a small within-question effect."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 1, n)
    changed = rng.random(n) < changed_share
    pert = np.clip(base - np.where(changed, effect + rng.normal(0, 0.01, n), 0.0), 0, 1)
    clean = pd.DataFrame({"qid": range(n), "perturbation_type": "none", "perturbation_level": 0,
                          "changed": False, "score": base})
    p = pd.DataFrame({"qid": range(n), "perturbation_type": "char", "perturbation_level": 3,
                      "changed": changed, "score": pert})
    return pd.concat([clean, p], ignore_index=True)


def test_paired_test_finds_effect_the_unpaired_test_misses():
    df = _paired_frame()
    clean = df[df.perturbation_level == 0].score.values
    pert = df[df.perturbation_level == 3].score.values
    unpaired_p = stats.mannwhitneyu(clean, pert, alternative="greater").pvalue
    report = drift.full_drift_report(df, ["qid"], changed_only=True, n_bootstrap=2000)
    row = report.iloc[0]
    assert unpaired_p > 0.05
    assert row["p_holm"] < 0.001 and row["significant"]
    assert row["ci_lower"] > 0 and row["delta"] == pytest.approx(0.05, abs=0.01)
    assert row["n_used"] == row["n_changed"] < row["n_pairs"]


def test_changed_only_versus_all_rows():
    df = _paired_frame(changed_share=0.2)
    treated = drift.full_drift_report(df, ["qid"], changed_only=True, n_bootstrap=500).iloc[0]
    diluted = drift.full_drift_report(df, ["qid"], changed_only=False, n_bootstrap=500).iloc[0]
    assert treated["delta"] == pytest.approx(0.05, abs=0.01)
    assert diluted["delta"] == pytest.approx(0.05 * treated["n_changed"] / diluted["n_pairs"], abs=0.005)


def test_no_effect_is_not_significant_and_holm_is_monotone():
    df = _paired_frame(effect=0.0)
    assert not drift.full_drift_report(df, ["qid"], n_bootstrap=500)["significant"].any()
    adj = drift.holm_adjust([0.001, 0.02, 0.03, 0.8])
    assert adj == pytest.approx([0.004, 0.06, 0.06, 0.8])
    assert (drift.holm_adjust([0.01, 0.01]) == 0.02).all()


def test_binary_scores_use_exact_sign_test():
    res = drift.paired_test(np.array([1, 1, 1, 1, 1, 1, 0, 0, -1]))
    assert res["test"].startswith("exact sign")
    assert res["p_value"] == pytest.approx(stats.binomtest(6, 7, 0.5, alternative="greater").pvalue)
    assert drift.paired_test(np.zeros(5))["p_value"] == 1.0


def test_noise_floor_from_repeated_runs():
    a = pd.DataFrame({"k": [1, 2, 3, 4], "score": [1.0, 0.0, 0.5, 1.0]})
    b = a.assign(score=[1.0, 0.0, 0.7, 1.0])
    nf = drift.noise_floor([a, b], ["k"])
    assert nf["mean_abs_diff"] == pytest.approx(0.05) and nf["share_differing"] == pytest.approx(0.25)


def test_clear_normalisation_and_reliability():
    assert clear._normalize_cost(0.0005, 0.001) == 1.0
    assert clear._normalize_cost(0.0055, 0.001) == pytest.approx(0.5)
    assert clear._normalize_latency(120_000, 60_000) == pytest.approx(0.5)
    assert clear.reliability_from_runs([[1, 0, 1], [1, 0, 1]]) == 1.0
    assert np.isnan(clear.reliability_from_runs([[1, 0, 1]]))
    rob = clear.reliability_from_drift({1: np.array([0.8, 0.8]), 3: np.array([0.8, 0.8])},
                                       {1: np.array([0.8, 0.8]), 3: np.array([0.4, 0.4])})
    assert rob == pytest.approx(0.5)
    assert clear.combined_reliability(float("nan"), 0.5) == 0.5
    out = clear.compute_clear_score(efficacy=0.8, reliability=float("nan"), assurance=1.0,
                                    latency_ms=1000, cost_usd=0.0001, cost_budget_usd=0.001)
    w = clear.DEFAULT_WEIGHTS
    expected = (w["efficacy"] * 0.8 + w["assurance"] + w["latency"] + w["cost"]) / (1 - w["reliability"])
    assert out["clear_score"] == pytest.approx(expected)


def test_runs_are_selected_by_manifest(tmp_path):
    df = pd.DataFrame({"query_id": [1, 2], "status": ["ok", "error"], "score": [1.0, np.nan]})
    runs.save_run(df, "classification", n_expected=2, out_dir=tmp_path, timestamp="20270101_000000")
    runs.save_run(df.head(1), "classification", n_expected=2, out_dir=tmp_path, timestamp="20270102_000000")
    stale = runs.save_run(df, "classification", n_expected=2, out_dir=tmp_path, timestamp="20270103_000000")
    m = stale.with_suffix(".manifest.json")
    m.write_text(json.dumps({**json.loads(m.read_text()), "dataset_sha256": "0" * 16}))
    (tmp_path / "esgenius_classification_stray.csv").write_text("query_id\n1\n")

    found = runs.list_runs("classification", run_dir=tmp_path)
    assert [r["file"] for r in found] == ["esgenius_classification_20270101_000000.csv"]
    assert found[0]["status_counts"] == {"ok": 1, "error": 1} and found[0]["llm"]["temperature"] == 0.0
    assert len(runs.list_runs("classification", run_dir=tmp_path, complete_only=False,
                              current_dataset_only=False)) == 3


def test_aggregate_runs_counts_scored_runs():
    a = pd.DataFrame({"k": [1, 2], "score": [1.0, np.nan], "txt": ["a", "b"]})
    b = pd.DataFrame({"k": [1, 2], "score": [0.0, np.nan], "txt": ["c", "d"]})
    agg = runs.aggregate_runs([a, b], ["k"], ["score"]).set_index("k")
    assert agg.loc[1, "score"] == 0.5 and agg.loc[1, "n_runs_scored"] == 2 and agg.loc[1, "txt"] == "c"
    assert np.isnan(agg.loc[2, "score"]) and agg.loc[2, "n_runs_scored"] == 0 and agg.loc[2, "n_runs"] == 2


def test_legacy_adapters_restore_every_row():
    frames, infos = runs.load_legacy_reasoning(n_last=1)
    if not frames:
        pytest.skip("legacy runs not present")
    f = frames[0]
    assert len(f) == 6270 and not f.duplicated(["question_uid", "perturbation_type", "perturbation_level"]).any()
    assert (f["status"] == "answer_error").sum() == infos[0]["rows_restored_as_failed"] > 0
    assert f.loc[f["status"] != "ok", "score"].isna().all()
    esg, _ = runs.load_legacy_classification(n_last=1)
    label = esg[0][esg[0].perturbation_type == "label"]
    moved = label[label.ground_truth != label.ground_truth_legacy]
    assert len(moved) > 500 and moved["score"].mean() > 0.7
    agent, _ = runs.load_legacy_agent()
    assert not agent[0]["changed"].any()


def test_report_helpers_handle_empty_groups_and_subsets():
    from lib.evaluation import report
    df = pd.DataFrame({"question_type": ["PE", "PE", "LR"], "score": [1.0, 0.0, np.nan],
                       "answerable": [True, True, False], "has_extracts": [True, False, False]})
    subsets = report.cfb_subsets(df)
    assert [len(subsets[k]) for k in ("answerable_with_evidence", "not_available", "answerable_no_evidence")] == [1, 1, 1]
    assert report.score_by_type(df.iloc[0:0]).empty
    table = report.score_by_type(df)
    assert table.loc["PE", "mean"] == 0.5 and table.loc["LR", "n"] == 0
    m, lo, hi = report.mean_ci([0.0, 1.0, 1.0, 1.0])
    assert lo <= m == 0.75 <= hi
    cmp = report.paired_comparison(pd.DataFrame({"k": [1, 2, 3], "score": [1.0, 0.5, 0.0]}),
                                   pd.DataFrame({"k": [2, 3, 4], "score": [0.0, 0.0, 1.0]}), ["k"])
    assert cmp["n"] == 2 and cmp["diff"] == pytest.approx(0.25)
