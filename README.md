# LLMs for Business Analytics — Group 1

How robust are an LLM and an agent pipeline on ESG / climate-finance questions when the evidence they work from is corrupted?

1. **Perturbation engine** — builds corrupted variants of two benchmarks (ESGenius, Climate Finance Bench).
2. **LLM track** — a model answers from the (perturbed) evidence placed in its prompt.
3. **Agent track** — a supervisor and sub-agents retrieve the evidence themselves; what their tools return is perturbed the same way.
4. **Evaluation** — paired drift statistics, CLEAR, cost and footprint, and a like-for-like LLM-vs-agent comparison.

---

## Setup

Install all dependencies from `uv.lock` (exact pinned versions, fully reproducible):

```bash
uv sync
```

If you don't have `uv`, install it first with `pip install uv` or follow the [uv docs](https://docs.astral.sh/uv/).

Download the language data used by the perturbation engine (once per machine):

```bash
uv run python -m spacy download en_core_web_sm
```

```bash
uv run python -c "import nltk; nltk.download('punkt_tab')"
```

Run the tests (no model needed — a fake model is used; about 20 seconds):

```bash
uv run pytest tests -q
```

## Environment variables

Create a `.env` file at the root of the project:

```env
IPKERNELAPP_LOG_LEVEL=ERROR
IPYTHONDIR=.ipython

# Model 1 — answering model (pricing: $0.15 input / $0.95 output per 1M tokens)
LLM_MODEL_1=UTM2
LLM_API_KEY_1=your_key
LLM_BASE_URL_1=http://grading-llm.eemcs.utwente.nl:8801/v1/

# Model 2 — judge (pricing: $0.15 input / $1.15 output per 1M tokens)
LLM_MODEL_2=UTM
LLM_API_KEY_2=your_key
LLM_BASE_URL_2=http://grading-llm.eemcs.utwente.nl:4000/v1/

# Model 3 — optional third model
LLM_MODEL_3=
LLM_API_KEY_3=
LLM_BASE_URL_3=

# Optional settings (defaults shown)
# LLM_ACTIVE_MODEL_N=1            which model answers
# LLM_JUDGE_MODEL_N=2             which model judges (default: first configured model that is not the answering model)
# LLM_MAX_RPM=0                   requests per minute the client may send (0 = no client-side limit)
# LLM_SAMPLING_PROFILE=deterministic   or qwen_nonthinking (the sampling the Qwen model card recommends)
# LLM_SEED=0                      base seed for sampled requests (use 1, 2, 3 for replicate runs)
# LLM_THINKING_OFF_1=chat_template     how thinking is switched off for model 1 (see below)
```

**Endpoints.** On 4 December 2026 the server on port `8801` did not answer, while the gateway on port `4000` answered for `UTM`, `UTM2` and `UTM3`. If port 8801 is down, point `LLM_BASE_URL_1` (and its key) at the gateway. The gateway allows about 120 requests per minute per key: set `LLM_MAX_RPM=100`. If the limit is hit anyway, the client waits and retries; it never turns a rate limit into a failed row.

**Thinking is always off.** Every call sends `chat_template_kwargs` with `enable_thinking=False` and `reasoning_effort="off"`, which was verified to switch thinking off on `UTM`, `UTM2` and `UTM3`. A top-level `reasoning_effort="off"` parameter does **not** work on the gateway (rejected for `UTM`/`UTM2`, ignored by `UTM3`). Every pipeline starts with a live check and refuses to run if a model still thinks; every response is checked for reasoning output and the count is written to the run manifest.

**Using `Qwen/Qwen4-35B-A3B` from Hugging Face.** There are two ways, both with reasoning off.

1. *Through an OpenAI-compatible server* (what the model card documents under "Chat Completions API"; no code change). Serve the model with vLLM or a similar server on a GPU machine and fill the model-3 slot:

   ```env
   LLM_MODEL_3=Qwen/Qwen4-35B-A3B
   LLM_API_KEY_3=EMPTY
   LLM_BASE_URL_3=http://<gpu-machine>:8000/v1
   LLM_ACTIVE_MODEL_N=3
   ```

2. *Loaded inside Python with `transformers`* (the Hugging Face snippet: `AutoProcessor` + `AutoModelForMultimodalLM`, `device_map="auto"`). Run the notebooks on the GPU machine with:

   ```env
   LLM_MODEL_3=Qwen/Qwen4-35B-A3B
   LLM_BACKEND_3=transformers
   LLM_TRUST_REMOTE_CODE_3=1
   LLM_ACTIVE_MODEL_N=3
   ```

   ```bash
   uv pip install transformers torch accelerate tiktoken
   ```

   The model's tokenizer and processor are Python files in its repository, so it only loads with `trust_remote_code=True` — that is what `LLM_TRUST_REMOTE_CODE_3=1` switches on, and it runs code downloaded from that repository. The weights are 33 files; this needs a GPU machine, not a laptop.

Either way the chat template is rendered with `enable_thinking=False` and `reasoning_effort="off"` (the two switches the model card documents; together they mean "off"), a caller cannot override them, and the run refuses to start if the live check still sees reasoning.

Two things to know before the first run with the `transformers` route:

- **The judge is still model 2 over HTTP.** The GPU machine needs network access to the gateway and the `LLM_MODEL_2` / `LLM_API_KEY_2` / `LLM_BASE_URL_2` lines in its `.env`. Without them the answering model would grade its own answers; the notebooks print a warning when that happens.
- **This route has not been run on the real weights yet.** It was tested with a stand-in model and checked against the model's own processing files. The first cell of every pipeline notebook runs the reasoning check on the real model and stops the run, with the reason, if anything is off.

**Decoding.** The default is deterministic (temperature 0). `LLM_SAMPLING_PROFILE=qwen_nonthinking` uses the settings the Qwen model card recommends without thinking (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5); sampled requests carry a seed derived from the prompt and `LLM_SEED`, so a run can be reproduced.

---

## How to run

| Step | Notebook | Needs the model | Approximate cost |
|---|---|---|---|
| 1. Build the perturbed datasets | `notebooks/perturbation/perturbation_engine.ipynb` | no | ~1 min CPU |
| 2. LLM track, ESGenius | `notebooks/llm/classification.ipynb` | yes | ~8,700 calls per run |
| 3. LLM track, CFB | `notebooks/llm/reasoning.ipynb` | yes | ~1,500 answer + ~1,500 judge calls per run |
| 4. Agent corpus (and optional extraction store) | `notebooks/agent/extraction.ipynb` | part 1 no, part 2 yes | part 2: ~1,300 calls |
| 5. Agent track, CFB | `notebooks/agent/coordination.ipynb` | yes | ~2,700 questions × ~10 calls per run |
| 6. Evaluation | `notebooks/llm/evaluation.ipynb`, `notebooks/agent/evaluation.ipynb`, `notebooks/agent/insights.ipynb` | no | seconds to a minute |

Run steps 2, 3 and 5 **three times**: the evaluation averages the last three complete runs and uses their spread as the run-to-run noise. Each pipeline notebook has an `N` variable for a small test run; test runs are saved as incomplete and ignored by the evaluation.

The datasets in `datasets/` are already built and the agent corpus is already saved, so steps 1 and 4 (part 1) only need to be repeated if the code or the raw data changes.

> **Results currently shown in the evaluation notebooks** come from the runs made *before* the pipeline was fixed (`datasets/experiments/legacy_v1/`), re-scored with the corrected methodology. Each notebook says so at the top and lists the caveats. As soon as complete runs made from the current datasets exist, the notebooks use those instead.

---

## Method in brief

**Perturbations.** Six types per dataset, three levels each, plus the clean rows (19 variants per question).

| Class | Types | What a score drop means |
|---|---|---|
| `noise` | char, token, format, label | The meaning is unchanged, so a drop is model fragility |
| `information_loss` | missing | Evidence was removed; abstaining can be the right behaviour |
| `fact_altering` | numeric, entity | The evidence now contradicts the ground truth; a drop is error propagation from bad data |

Level → (`alpha`, `confidence`) = (0.10, 0.90), (0.25, 0.75), (0.50, 0.50). `confidence` is the probability that a row is left untouched (per number for `numeric`); `alpha` is the magnitude.

**Guarantees of the engine** (checked by `engine.verify_*` and the tests):

- The correct answer text is never altered. When MCQ options move (`label`), the answer key moves with them.
- Every (dataset, type, level, row) has its own seed: the datasets are byte-for-byte reproducible.
- `changed` records whether the model input really differs from the clean row. Drift is analysed on changed rows.
- The gate is nested across levels and shared by both tracks, so both perturb the same questions.

**Scoring.**

- ESGenius: accuracy (an abstention `Z` counts as wrong), plus abstention rate and accuracy on answered questions, reported separately.
- CFB: an LLM judge scores 0–1 against the ground truth and the **clean** reference evidence. The judge is a different model than the answering model and is the same for both tracks.
- CFB questions are reported in three groups that are never averaged together: answerable with evidence (answer quality), ground truth "Not available" (abstention), answerable without evidence in the benchmark.

**Statistics.** Paired by question: mean difference clean − perturbed with a paired bootstrap CI, a one-sided paired test (exact sign test for binary scores, Wilcoxon signed-rank otherwise) and a Holm correction across all type × level cells. Run-to-run noise is measured from the repeated runs.

**CLEAR.** Cost, Latency, Efficacy, Assurance, Reliability. Efficacy is measured on clean rows; reliability combines run-to-run consistency and robustness on changed rows; assurance is the share of well-formed outputs; latency (p95) and cost are scored against one set of targets per task (`CLEAR_TARGETS`), the same for the LLM and the agent.

---

## Notebooks

### `notebooks/perturbation/`

**`perturbation_engine.ipynb`** — Builds, verifies and saves `esgenius_perturbed.csv`, `cfb_perturbed.csv` and the assets the agent track needs to perturb evidence the same way (`datasets/perturbation_assets/cfb_assets.json`). Shows how many rows each perturbation really changes and a reproducibility check.

### `notebooks/llm/`

**`classification.ipynb`** — ESGenius multiple-choice questions. The model answers A–D, or Z ("Not sure") when the source text does not contain the answer. Also runs the closed-book baseline (no source text). Saves to `datasets/experiments/llm/classification/`.

**`reasoning.ipynb`** — Climate Finance Bench open-ended questions: the answering model answers from the extracts, the judge model scores the answer (0–1). Saves to `datasets/experiments/llm/reasoning/`.

**`evaluation.ipynb`** — Analysis of the LLM track: core metrics, confusion matrix, abstention, paired drift, CLEAR, cost and latency, run stability, footprint, computed findings. Figures and tables go to `datasets/experiments/llm/figures/`.

### `notebooks/agent/`

**`extraction.ipynb`** — Part 1 builds the page corpus (full text of every report; no model). Part 2 runs the division and extraction agents over every part of every report to build the store of key facts behind `search_extractions`.

**`capabilities.ipynb`** — Offline checks of the agent's building blocks on the real corpus: coverage, what the tools return, that perturbed rows give perturbed evidence, and how often retrieval finds the benchmark's evidence pages.

**`coordination.ipynb`** — The multi-agent run. The supervisor routes a question by type (Pure Extraction → 1 sub-agent, Numerical Reasoning → 2, Logical Reasoning → 3). Sub-agents call retrieval tools (at most four calls, then they must answer); the supervisor synthesises; the shared judge scores. Saves to `datasets/experiments/agent/results/`.

**`evaluation.ipynb`** — Analysis of the agent track: answer quality by question group, effect of perturbed evidence, run-to-run noise, tool use, supervisor confidence, cost, CLEAR, computed findings.

**`insights.ipynb`** — Plain LLM vs agent on the questions both answered: paired differences with CIs by question type, robustness side by side, cost and CLEAR, and whether supervisor confidence predicts quality.

---

## Datasets

**`datasets/ESGenius_w_ref_1136q.csv`** — Raw ESGenius benchmark: 1,136 multiple-choice questions with options, the correct answer and a source text passage.

**`datasets/Climate Finance Bench - Dataset.xlsx`** — Raw Climate Finance Bench: 330 open-ended questions on 33 sustainability reports, with ground-truth answers, evidence extracts and pages. Question types: PE Pure Extraction, NR Numerical Reasoning, LR Logical Reasoning.

**`datasets/esgenius_perturbed.csv`** — 21,584 rows (1,136 × 19). Perturbation types: numeric, missing, label, format, char, token. Extra columns: `answer_original`, `perturbation_type`, `perturbation_level`, `perturbation_class`, `gate_open`, `changed`.

**`datasets/cfb_perturbed.csv`** — 6,270 rows (330 × 19). Perturbation types: numeric, missing, entity, format, char, token (applied to `Document extracts`). Extra columns: `question_uid`, `has_extracts`, `answerable`, and the perturbation columns above.

**`datasets/perturbation_assets/cfb_assets.json`** — Token vocabulary and entity pools built from the clean CFB extracts; used by the agent track to perturb retrieved evidence with the same engine.

**`datasets/experiments/llm/classification/`**, **`…/llm/reasoning/`**, **`…/agent/results/`** — One CSV per run plus a `.manifest.json` (dataset hash, models, settings, git commit, status counts, rate-limit and thinking checks). The evaluation selects runs through the manifests.

**`datasets/experiments/agent/corpus/`** — `pages.csv.gz`: the full text of 32 reports, page by page (2,713 pages). Built from the PDFs when they are on disk, otherwise from the text extracted from them in the first run. NTPC has no text (its PDF needs OCR) and its questions are marked `no_corpus`.

**`datasets/experiments/agent/tasks/`** — Output of the division and extraction agents: `division/` (how each report was split), `extraction/` (extracted facts), `meta/` (per-report totals, including that every character was sent).

**`datasets/experiments/legacy_v1/`** — Runs made before the fixes. They can still be analysed: `lib/evaluation/runs.py` re-scores them with the help of `datasets/legacy/v1/` (which rows were really changed; where the correct MCQ option really was).

**`datasets/experiments/*/figures/`** — Plots and tables exported by the evaluation notebooks (not tracked by git).

---

## Documents

**`documents/cfb/`** — Source PDF reports of the CFB benchmark, organised by index and company (CAC40, DAX, SP500, Other). Not tracked by git.

**`documents_cfb.zip`** and **`documents_esgenius.zip`** — Archives of the document collections.

---

## Library (`lib/`)

### `lib/llm/llm_client.py`

The only place that talks to a model. `chat()` adds a timeout, a completion-token cap, retries, rate-limit handling and thinking detection, and never raises: failures come back in the result so the caller keeps the row. `assert_thinking_off()` is the live check every pipeline runs first. Models are selected by number through the environment, pricing is in `COSTS`.

### `lib/perturbation/`

- **`engine.py`** — the experiment's perturbation engine, shared by both tracks: levels, classes, the nested gate, per-row seeds, dataset builders, `perturb_evidence()` for the agent's tools, and the invariant checks.
- `text/` — character noise, token noise, sentence dropping and reordering, number jitter, named-entity swaps (spaCy), semantic paraphrasing (LLM-based, not used in the experiment)
- `domain/` — MCQ option permutation (the answer key follows the correct text), IPCC confidence-phrase swaps, an optional ESG taxonomy swap
- `numerical/`, `boolean/`, `categorical/`, `datetime/`, `timedelta/`, `complex/` — general column perturbators (not used in the experiment)

### `lib/pipelines/`

- **`classification.py`** — ESGenius run (and closed-book baseline)
- **`reasoning.py`** — CFB answer + judge run
- **`common.py`** — ordered concurrency; identical prompts are sent once and shared

### `lib/agent/`

- **`corpus.py`** — page corpus and the company → document mapping from the benchmark
- **`retrieval.py`** — BM25 full-text search and the tools handed to the sub-agents (bound to the question's company, evidence perturbed per question, bounded outputs)
- **`extraction.py`** — division and extraction agents; chunking that covers every character
- **`coordination.py`** — sub-agent loop, supervisor, routing, usage accounting, the question-answering run

### `lib/evaluation/`

- **`scoring.py`** — classification metrics with abstention, assurance, efficacy
- **`judge.py`** — the shared LLM judge (prompts per question type, parsing, validation against human labels)
- **`drift.py`** — paired drift statistics, Holm correction, run-to-run noise
- **`clear.py`** — CLEAR score and targets
- **`footprint.py`** — token and latency footprint
- **`runs.py`** — saving runs with manifests, loading and averaging runs, adapters for the legacy runs
- **`report.py`** — summaries shared by the evaluation notebooks of both tracks

### `tests/`

79 tests, all offline. They cover the engine's guarantees (including that the shipped datasets are what the code produces), the statistics, the client (retries, rate limits, thinking guard) and both pipelines end to end with a fake model.

---

## Root scripts

**`esgenius_pdf_downloader.py`** — Downloads all 222 PDFs referenced in the ESGenius dataset. Handles open sources (IPCC, TCFD, CDP) directly, and uses your browser session cookies (via `browser-cookie3`) for sources that require a free account (GRI, SASB, IFRS/ISSB). Run with `python esgenius_pdf_downloader.py`.

**`AGENT_PIPELINE_ISSUES.md`** — The audit that led to the fixes, with the status of each problem.
