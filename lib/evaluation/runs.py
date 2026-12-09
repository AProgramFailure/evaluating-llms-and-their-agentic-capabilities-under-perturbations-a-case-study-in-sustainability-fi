"""
Run storage and loading.

Every pipeline run is saved as ``<prefix>_<timestamp>.csv`` plus a
``<prefix>_<timestamp>.manifest.json`` that records what produced it: the dataset file
and its hash, the models, the request settings, the git commit, the number of rows
expected and the status counts. The evaluation notebooks select runs through the
manifests, never by file name or file size, and only use complete runs made from the
*current* perturbed dataset.
"""
from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from lib.perturbation.engine import file_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS = PROJECT_ROOT / "datasets"
EXPERIMENTS = DATASETS / "experiments"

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


def load_track(kind: str, n_last: int = 3) -> tuple[list[pd.DataFrame], dict]:
    """The runs to analyse for one track (the last ``n_last`` complete ones) and which files they are."""
    frames, manifests = load_runs(kind, n_last=n_last)
    return frames, {"files": [m["file"] for m in manifests], "manifests": manifests}


def describe_source(kind: str, info: dict) -> str:
    """Text banner for notebooks: which runs are being analysed."""
    if not info["files"]:
        return f"[{kind}] no runs found — run the pipeline notebook first."
    return "\n".join([f"[{kind}] {len(info['files'])} run(s)"] + [f"    {f}" for f in info["files"]])
