"""
Run storage and loading.

Every pipeline run is saved as ``<prefix>_<timestamp>.csv`` plus a
``<prefix>_<timestamp>.manifest.json`` that records what produced it: the dataset file
and its hash, the models, the request settings, the git commit, the number of rows
expected and the status counts. The evaluation notebooks select runs through the
manifests, never by file name or file size, and only use complete runs made from the
*current* perturbed dataset.

Runs made before the pipeline was fixed (``datasets/experiments/legacy_v1``) have no
manifest. They can still be analysed with the corrected methodology through the
``load_legacy_*`` adapters, which rebuild what the old files lack (which rows were really
changed, where the correct MCQ option really was) from ``datasets/legacy/v1``.
"""
from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from lib.perturbation.engine import PERTURBATION_CLASS, file_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = PROJECT_ROOT / "datasets"
EXPERIMENTS = DATASETS / "experiments"
LEGACY = EXPERIMENTS / "legacy_v1"
LEGACY_FLAGS = DATASETS / "legacy" / "v1"

ESG_DATASET = DATASETS / "esgenius_perturbed.csv"
CFB_DATASET = DATASETS / "cfb_perturbed.csv"

RUN_KINDS = {
    "classification": {"dir": EXPERIMENTS / "llm" / "classification", "prefix": "esgenius_classification", "dataset": ESG_DATASET},
    "closed_book":    {"dir": EXPERIMENTS / "llm" / "classification", "prefix": "esgenius_closedbook",      "dataset": ESG_DATASET},
    "reasoning":      {"dir": EXPERIMENTS / "llm" / "reasoning",      "prefix": "cfb_judged",               "dataset": CFB_DATASET},
    "agent":          {"dir": EXPERIMENTS / "agent" / "results",      "prefix": "qa_results",               "dataset": CFB_DATASET},
}

ESG_KEY = ["query_id"]
CFB_KEY = ["question_uid"]
VARIANT = ["perturbation_type", "perturbation_level"]


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return None


def save_run(df: pd.DataFrame, kind: str, *, n_expected: int, extra: dict | None = None,
             out_dir: Path | None = None, timestamp: str | None = None) -> Path:
    """Write the run CSV and its manifest. Returns the CSV path."""
    from lib.llm import llm_client

    spec = RUN_KINDS[kind]
    out_dir = Path(out_dir) if out_dir else spec["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{spec['prefix']}_{timestamp}.csv"
    df.to_csv(path, index=False, quoting=csv.QUOTE_NONNUMERIC)

    status = df["status"].fillna("missing").value_counts().to_dict() if "status" in df.columns else {}
    manifest = {
        "kind": kind,
        "file": path.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(len(df)),
        "n_expected": int(n_expected),
        "complete": bool(len(df) == n_expected),
        "status_counts": {str(k): int(v) for k, v in status.items()},
        "dataset_file": spec["dataset"].name,
        "dataset_sha256": file_sha256(spec["dataset"]),
        "git_commit": git_commit(),
        "llm": llm_client.describe(),
        **(extra or {}),
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return path


def list_runs(kind: str, *, complete_only: bool = True, current_dataset_only: bool = True,
              run_dir: Path | None = None) -> list[dict]:
    """Manifests of saved runs, oldest first. Each has an extra 'path' entry (the CSV)."""
    spec = RUN_KINDS[kind]
    run_dir = Path(run_dir) if run_dir else spec["dir"]
    current_sha = file_sha256(spec["dataset"]) if current_dataset_only and spec["dataset"].exists() else None
    runs = []
    for mpath in sorted(run_dir.glob(f"{spec['prefix']}_*.manifest.json")):
        manifest = json.loads(mpath.read_text())
        csv_path = mpath.with_name(manifest["file"])
        if not csv_path.exists():
            continue
        if complete_only and not manifest.get("complete", False):
            continue
        if current_sha and manifest.get("dataset_sha256") != current_sha:
            continue
        manifest["path"] = csv_path
        runs.append(manifest)
    return runs


def load_runs(kind: str, n_last: int = 3, **kwargs) -> tuple[list[pd.DataFrame], list[dict]]:
    """The last ``n_last`` complete runs made from the current dataset: (frames, manifests)."""
    manifests = list_runs(kind, **kwargs)[-n_last:]
    return [pd.read_csv(m["path"]) for m in manifests], manifests


def aggregate_runs(frames: list[pd.DataFrame], key_cols: list[str], mean_cols: list[str],
                   score_col: str = "score") -> pd.DataFrame:
    """
    One row per key: numeric columns averaged over the runs in which the row has a value,
    all other columns taken from the last run. Adds

    n_runs          runs that contain the row
    n_runs_scored   runs in which the row has a score (rows with 0 are listed, not hidden)
    score_sd        run-to-run standard deviation of the score (0 with a single scored run)
    """
    if not frames:
        return pd.DataFrame()
    stacked = pd.concat([f.assign(_run=i) for i, f in enumerate(frames)], ignore_index=True)
    mean_cols = [c for c in mean_cols if c in stacked.columns]
    grouped = stacked.groupby(key_cols, sort=False, dropna=False)
    means = grouped[mean_cols].mean()
    means["n_runs"] = grouped["_run"].nunique()
    if score_col in stacked.columns:
        means["n_runs_scored"] = grouped[score_col].count()
        means["score_sd"] = grouped[score_col].std(ddof=0)
    other_cols = [c for c in frames[-1].columns if c not in mean_cols and c not in key_cols]
    last = (stacked.sort_values("_run").drop_duplicates(subset=key_cols, keep="last")
                   .set_index(key_cols)[other_cols])
    return means.join(last).reset_index()


LEGACY_NOTES = {
    "classification": [
        "Legacy v1 runs (made before the fixes), re-scored: the MCQ answer key was re-pointed "
        "at the letter that held the correct option text in the old label-perturbed rows.",
        "Old number jitter (thousands separators and years corrupted) and unseeded char/token "
        "noise were in effect when these runs were made.",
    ],
    "reasoning": [
        "Legacy v1 runs: the judge was the answering model itself and saw the perturbed extracts.",
        "Calls that timed out were saved without their row key; they are restored here as "
        "failed rows (no score) so that they are counted instead of silently dropped.",
        "Old number jitter and unseeded char/token noise were in effect.",
    ],
    "agent": [
        "Legacy v1 agent run: the agent was never given perturbed input, so every row is "
        "marked unchanged and no perturbation effect can be estimated from it.",
        "Judged on a 0–10 scale by a generic prompt (rescaled to 0–1); retrieval covered only "
        "the first ~8,000 characters of each report; token use and cost were not logged.",
        "The code that produced this file is not in the repository.",
    ],
}


def _cfb_question_flags() -> pd.DataFrame:
    """answerable / has_extracts / question_uid per question from the current CFB dataset."""
    cols = ["Company's name", "Fiscal year", "Question ID", "question_uid", "answerable",
            "has_extracts", "perturbation_type"]
    d = pd.read_csv(CFB_DATASET, usecols=cols)
    d = d[d.perturbation_type == "none"].drop(columns="perturbation_type")
    return d.rename(columns={"Company's name": "company", "Fiscal year": "fiscal_year",
                             "Question ID": "question_id"})


def load_legacy_classification(n_last: int = 3) -> tuple[list[pd.DataFrame], list[dict]]:
    flags = pd.read_csv(LEGACY_FLAGS / "esgenius_row_flags.csv")
    files = sorted((LEGACY / "llm" / "classification").glob("esgenius_classification_*.csv"))[-n_last:]
    frames, infos = [], []
    for f in files:
        r = pd.read_csv(f).merge(flags, on=["query_id"] + VARIANT, how="left", validate="one_to_one")
        guess = r["llm_guess"].astype(str).str.strip().str.upper()
        out = pd.DataFrame({
            "query_id":             r["query_id"],
            "perturbation_type":    r["perturbation_type"],
            "perturbation_level":   r["perturbation_level"].astype(int),
            "perturbation_class":   r["perturbation_type"].map(PERTURBATION_CLASS),
            "changed":              r["changed"].astype(bool),
            "question_type":        "MCQ",
            "ground_truth":         r["answer_true"],
            "ground_truth_legacy":  r["ground_truth"],
            "prediction":           guess,
            "status":               np.where(guess.isin(list("ABCDZ")), "ok",
                                             np.where(guess == "ERROR", "error", "invalid")),
            "latency_ms":           r["llm_latency"].where(guess != "ERROR"),
            "prompt_tokens":        r.get("prompt_tokens"),
            "completion_tokens":    r.get("completion_tokens"),
            "cost_usd":             r.get("cost_usd"),
        })
        out["score"] = (out["prediction"] == out["ground_truth"].astype(str).str.upper()).astype(float)
        frames.append(out)
        infos.append({"file": f.name, "path": f, "legacy": True})
    return frames, infos


def load_legacy_reasoning(n_last: int = 3) -> tuple[list[pd.DataFrame], list[dict]]:
    flags = pd.read_csv(LEGACY_FLAGS / "cfb_row_flags.csv")
    qflags = _cfb_question_flags()
    grid = flags.merge(qflags, on=["company", "fiscal_year", "question_id"], how="left", validate="many_to_one")
    types = (pd.read_csv(CFB_DATASET, usecols=["question_uid", "Type of question"])
               .drop_duplicates("question_uid").rename(columns={"Type of question": "question_type"}))
    grid = grid.merge(types, on="question_uid", how="left")
    files = [f for f in sorted((LEGACY / "llm" / "reasoning").glob("cfb_judged_*.csv"))
             if f.stat().st_size > 1_000_000][-n_last:]
    frames, infos = [], []
    for f in files:
        r = pd.read_csv(f)
        n_ghost = int(r["company"].isna().sum())
        r = r.dropna(subset=["company", "question_id"]).copy()
        r["fiscal_year"] = r["fiscal_year"].astype(int)
        r["perturbation_level"] = r["perturbation_level"].astype(int)
        r = r.drop(columns=["question_type"], errors="ignore")
        m = grid.merge(r, on=["company", "fiscal_year", "question_id"] + VARIANT, how="left",
                       validate="one_to_one", indicator=True)
        missing = m["_merge"] == "left_only"
        unparsed = ~missing & m["judge_score"].isna()
        m["status"] = np.where(missing, "answer_error", np.where(unparsed, "judge_parse_error", "ok"))
        m = m.rename(columns={"llm_answer": "prediction", "judge_score": "score"})
        m["perturbation_class"] = m["perturbation_type"].map(PERTURBATION_CLASS)
        m["changed"] = m["changed"].astype(bool)
        frames.append(m.drop(columns="_merge"))
        infos.append({"file": f.name, "path": f, "legacy": True, "rows_without_key": n_ghost,
                      "rows_restored_as_failed": int(missing.sum())})
    return frames, infos


def load_legacy_agent() -> tuple[list[pd.DataFrame], list[dict]]:
    files = sorted((LEGACY / "agent" / "results").glob("qa_results_*.csv"))[-1:]
    qflags = _cfb_question_flags()
    frames, infos = [], []
    for f in files:
        r = pd.read_csv(f)
        r["fiscal_year"] = r["fiscal_year"].astype(int)
        r = r.merge(qflags, on=["company", "fiscal_year", "question_id"], how="left", validate="many_to_one")
        empty = r["answer"].fillna("").astype(str).str.strip() == ""
        timed_out = r["judge_reasoning"].fillna("").astype(str).str.strip() == "Request timed out."
        r["status"] = np.where(empty, "answer_error", np.where(timed_out, "judge_error", "ok"))
        r["score"] = (r["judge_score"] / 10.0).where(r["status"] == "ok")
        r["well_formed"] = ~empty
        r["changed"] = False
        r["perturbation_class"] = r["perturbation_type"].map(PERTURBATION_CLASS)
        r = r.rename(columns={"answer": "prediction"})
        r["agent_latency_ms"] = np.nan
        r["agent_prompt_tokens"] = np.nan
        r["agent_completion_tokens"] = np.nan
        r["agent_cost_usd"] = np.nan
        frames.append(r)
        infos.append({"file": f.name, "path": f, "legacy": True})
    return frames, infos


_LEGACY_LOADERS = {
    "classification": load_legacy_classification,
    "reasoning":      load_legacy_reasoning,
    "agent":          lambda n_last=1: load_legacy_agent(),
}


def load_track(kind: str, n_last: int = 3, allow_legacy: bool = True) -> tuple[list[pd.DataFrame], dict]:
    """
    Load the runs to analyse for one track.

    Uses the last ``n_last`` complete runs made from the current perturbed dataset. If
    there are none yet and ``allow_legacy`` is True, falls back to the legacy v1 runs,
    re-scored through the adapters above. ``info`` says which source was used.
    """
    frames, manifests = load_runs(kind, n_last=n_last)
    if frames:
        return frames, {"source": "current", "files": [m["file"] for m in manifests],
                        "manifests": manifests, "notes": []}
    if allow_legacy and kind in _LEGACY_LOADERS:
        frames, infos = _LEGACY_LOADERS[kind](n_last)
        if frames:
            return frames, {"source": "legacy_v1", "files": [i["file"] for i in infos],
                            "manifests": infos, "notes": LEGACY_NOTES[kind]}
    return [], {"source": "none", "files": [], "manifests": [], "notes": []}


def describe_source(kind: str, info: dict) -> str:
    """Text banner for notebooks: which runs are being analysed and with what caveats."""
    if info["source"] == "none":
        return f"[{kind}] no runs found — run the pipeline notebook first."
    head = "CURRENT runs" if info["source"] == "current" else "LEGACY v1 runs (pre-fix), re-scored"
    lines = [f"[{kind}] {head}: {len(info['files'])} run(s)"] + [f"    {f}" for f in info["files"]]
    lines += [f"  ! {note}" for note in info["notes"]]
    return "\n".join(lines)
