# LLMs for Business Analytics — Group 1

## Setup

Install all dependencies from `uv.lock` (exact pinned versions, fully reproducible):

```bash
uv sync
```

If you don't have `uv`, install it first with `pip install uv` or follow the [uv docs](https://docs.astral.sh/uv/).
All dependencies are declared in `pyproject.toml` and locked in `uv.lock`. The lock file ensures everyone on the team runs identical package versions.

After syncing, download the spaCy language model used by the perturbation engine:

```bash
uv run python -m spacy download en_core_web_sm
```

> `en_core_web_sm` is only needed if you want to run the perturbation engine. It is not installed by `uv sync` and must be downloaded once per machine.

## Environment variables

Create a `.env` file at the root of the project with the following structure:

```env
IPKERNELAPP_LOG_LEVEL=ERROR
IPYTHONDIR=.ipython

# Model 1 — Qwen  (pricing: $0.15 input / $0.95 output per 1M tokens)
LLM_MODEL_1=UTM2
LLM_API_KEY_1=your_qwen_api_key
LLM_BASE_URL_1=http://grading-llm.eemcs.utwente.nl:8801/v1/

# Model 2 — MiniMax  (pricing: $0.15 input / $1.15 output per 1M tokens)
LLM_MODEL_2=UTM
LLM_API_KEY_2=your_minimax_api_key
LLM_BASE_URL_2=http://grading-llm.eemcs.utwente.nl:8801/v1/

# Model 3 — OpenAI (to be configured)
LLM_MODEL_3=
LLM_API_KEY_3=
LLM_BASE_URL_3=
```

The active default model is set in `lib/llm/llm_client.py` via the `MODEL` variable.

---

## Notebooks

### `notebooks/llm/`

**`classification.ipynb`** — Runs the ESGenius multiple-choice questions through the LLM. Each question is paired with its source text and the model selects the best answer (A–Z). Results, token usage, latency, and cost are saved to `datasets/experiments/llm/classification/`.

**`reasoning.ipynb`** — Runs the Climate Finance Bench (CFB) open-ended questions through the LLM. The LLM produces a free-text answer, which is then scored by a second LLM acting as a judge (0–10). Outputs are saved to `datasets/experiments/llm/reasoning/`.

**`evaluation.ipynb`** — The main analysis notebook. Loads classification and reasoning results from the three most recent runs, averages them, and produces all charts and tables. Covers accuracy decay under perturbation, CLEAR radar, cost & latency breakdown, footprint tradeoff, and run stability. All plots are saved as PNGs to `datasets/experiments/llm/figures/`.

### `notebooks/agent/`

**`coordination.ipynb`** — Launches the multi-agent pipeline. A supervisor agent receives a CFB question and routes it to specialised sub-agents (extraction, numerical reasoning, long reasoning) that use retrieval tools to read the source PDFs. Results are saved to `datasets/experiments/agent/results/`.

**`evaluation.ipynb`** — Evaluates the agent run results. Computes per-question scores, agent-specific metrics (supervisor confidence, tools used, agents called), and aggregated statistics per question type.

**`insights.ipynb`** — Comparison between the LLM-only track and the agent track on the same CFB questions. Uses the 3-run average of the LLM results as a stable baseline. Shows score by question type with delta annotations, and analyses whether supervisor confidence predicts answer quality.

**`capabilities.ipynb`** — Exploratory notebook for testing individual agent capabilities in isolation.

**`extraction.ipynb`** — Notebook for the extraction sub-task: retrieving specific numeric or factual values from PDF documents before passing them to the reasoning agents.

### `notebooks/perturbation/`

**`perturbation_engine.ipynb`** — Applies perturbations to the raw datasets. You can configure which perturbation types and severity levels to apply, then run this notebook to generate `esgenius_perturbed.csv` and `cfb_perturbed.csv` in `datasets/`.

### `notebooks/main.ipynb`

Top-level orchestration notebook that ties the full pipeline together — from raw data through perturbation, LLM inference, and evaluation.

---

## Datasets

**`datasets/ESGenius_w_ref_1136q.csv`** — Raw ESGenius benchmark: 1,136 ESG multiple-choice questions, each with answer options, the correct answer, and a reference source text passage.

**`datasets/Climate Finance Bench - Dataset.xlsx`** — Raw Climate Finance Bench (CFB) dataset: open-ended questions on climate disclosures from major corporates, with ground-truth answers and company/fiscal-year metadata.

**`datasets/esgenius_perturbed.csv`** — ESGenius questions after perturbation across multiple types (char, label, numeric, entity, semantic…) and severity levels (0–3). This is the input to `classification.ipynb`.

**`datasets/cfb_perturbed.csv`** — CFB questions after perturbation. This is the input to `reasoning.ipynb` and `coordination.ipynb`.

**`datasets/experiments/llm/classification/`** — One CSV per LLM classification run, timestamped. Contains the model's answer, latency, token counts, and cost per question.

**`datasets/experiments/llm/reasoning/`** — One CSV per LLM reasoning run, timestamped. Contains the model's free-text answer, the judge's score and reasoning, and full token/cost breakdown for both calls.

**`datasets/experiments/llm/figures/`** — All plot and table images exported by `evaluation.ipynb`. Includes `01_` through `11_` chart PNGs and `T01_` through `T09_` styled table PNGs.

**`datasets/experiments/agent/results/`** — One CSV per agent run, timestamped. Contains the supervisor's final answer, judge score, confidence, latency, tools used, and which agents were called.

**`datasets/experiments/agent/tasks/`** — Intermediate per-sub-task outputs from a single run: `extraction/` (raw retrieved values), `division/` (numerical sub-answers), `meta/` (agent pipeline metrics and step-level logs).

**`datasets/experiments/agent/figures/`** — Comparison plots exported by `insights.ipynb`: `plot1_agent_vs_llm.png` and `plot2_confidence_vs_score.png`.

---

## Documents

**`documents/cfb/`** — Source PDF climate reports used by the CFB benchmark, organised by stock index and company (CAC40, DAX, Other). These are the documents the agent reads during retrieval.

**`documents_cfb.zip`** and **`documents_esgenius.zip`** — Compressed archives of the CFB and ESGenius document collections. Useful for sharing or re-downloading the full document set without cloning all the large PDFs.

---

## Library (`lib/`)

### `lib/llm/llm_client.py`

Central LLM client. To switch the active model, change the `MODEL` variable at the top of this file (`MODEL = MODEL_1` for Qwen, `MODEL = MODEL_2` for MiniMax). Exposes `timed_completion()` for synchronous calls, `compute_cost()` for per-query USD cost, and `strip_thinking()` to remove `<think>` blocks from model output. Pricing is defined in the `COSTS` dict.

### `lib/perturbation/`

Perturbation engine, split by data type. Each sub-module contains perturbators that can be applied at severity levels 0–3:

- `text/` — character-level typos, entity swaps, semantic paraphrasing, sentence reordering, token deletions
- `numerical/` — numeric value scaling and rounding perturbations
- `boolean/` — boolean flip perturbations
- `categorical/` — label and category swap perturbations
- `datetime/` and `timedelta/` — date shifting perturbations
- `complex/` — compound perturbations combining multiple types
- `domain/` — ESG-specific and MCQ-specific perturbators (e.g. wrong answer injection, answer option shuffling)

### `lib/evaluation/`

Evaluation metrics used by `evaluation.ipynb`:

- **`scoring.py`** — per-task scoring functions (classification accuracy, extraction relative error, reasoning judge score) and the `efficacy_score()` / `assurance_score()` aggregators
- **`clear.py`** — CLEAR composite metric (Correctness, Latency, Efficacy, Assurance, Reliability). Combines five weighted dimensions into a single 0–1 score
- **`drift.py`** — robustness / drift analysis: computes score decay across perturbation levels and bootstrap confidence intervals for the delta
- **`footprint.py`** — resource footprint score based on token usage and latency, normalised against configurable budgets

---

## Root scripts

**`esgenius_pdf_downloader.py`** — Downloads all 222 PDFs referenced in the ESGenius dataset. Handles open sources (IPCC, TCFD, CDP) directly, and uses your browser session cookies (via `browser-cookie3`) for sources that require a free account (GRI, SASB, IFRS/ISSB). Run with `python esgenius_pdf_downloader.py`.
