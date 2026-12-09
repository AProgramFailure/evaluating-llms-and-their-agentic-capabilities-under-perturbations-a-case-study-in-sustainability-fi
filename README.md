# Evaluating LLMs and Their Agentic Capabilities under Perturbations

A case study in sustainability finance. The project measures how a single LLM and a multi-agent retrieval pipeline hold up when the evidence they work from is degraded, on two benchmarks: ESGenius (multiple-choice questions on ESG standards) and Climate Finance Bench (open questions on company sustainability reports).

It consists of four parts:

1. **Perturbation engine:** builds perturbed variants of both benchmarks: six perturbation types at three severity levels, plus the clean version.
2. **LLM track:** the model answers each question from the (perturbed) evidence placed in its prompt.
3. **Agent track:** a manager agent routes each question to sub-agents that search the company's reports with tools; everything the tools return is perturbed the same way.
4. **Evaluation:** paired drift statistics, CLEAR scores (cost, latency, efficacy, assurance, reliability), cost and latency, and a like-for-like comparison of the LLM and the agent.

---

## Project structure

```
├── notebooks/                 run everything from here (see "Running the experiments")
│   ├── perturbation/          builds the perturbed datasets
│   ├── llm/                   LLM track: classification, reasoning, evaluation
│   └── agent/                 agent track: corpus and extraction, coordination, evaluation, insights
├── lib/                       the code the notebooks call
│   ├── llm/                   model client
│   ├── perturbation/          perturbation engine and perturbators
│   ├── pipelines/             LLM-track runs
│   ├── agent/                 corpus, retrieval tools, extraction, multi-agent run
│   └── evaluation/            scoring, judge, drift statistics, CLEAR, run storage, reports
├── datasets/                  raw and perturbed benchmarks, experiment results
├── documents/cfb/             source PDF reports (not in git)
├── tests/                     offline tests
├── pyproject.toml, uv.lock    dependencies
└── .env                       model endpoints and keys (not in git)
```

---

## Setup

**Requirements:** Python 3.13, [uv](https://docs.astral.sh/uv/) 0.9 or newer, and an API key for the LLM gateway.

Install the dependencies (exact versions from `uv.lock`):

```bash
uv sync
```

Download the language data used by the perturbation engine:

```bash
uv run python -m spacy download en_core_web_sm
uv run python -c "import nltk; nltk.download('punkt_tab')"
```

`uv sync` removes packages that are not in the lock file, including the spaCy model, so run the spaCy download again after every `uv sync`.

Check the installation (no model needed, about 20 seconds):

```bash
uv run pytest tests -q
```

### Environment variables

Create a `.env` file in the project root:

```env
IPKERNELAPP_LOG_LEVEL=ERROR
IPYTHONDIR=.ipython

# Model 1: answers the questions (pricing: $0.15 input / $0.95 output per 1M tokens)
LLM_MODEL_1=UTM2
LLM_API_KEY_1=your_key
LLM_BASE_URL_1=http://grading-llm.eemcs.utwente.nl:4000/v1/

# Model 2: the judge (pricing: $0.15 input / $1.15 output per 1M tokens)
LLM_MODEL_2=UTM
LLM_API_KEY_2=your_key
LLM_BASE_URL_2=http://grading-llm.eemcs.utwente.nl:4000/v1/

# Model 3: optional
LLM_MODEL_3=
LLM_API_KEY_3=
LLM_BASE_URL_3=

LLM_ACTIVE_MODEL_N=1
LLM_JUDGE_MODEL_N=2
LLM_MAX_RPM=115

# Optional settings (defaults shown)
# LLM_SAMPLING_PROFILE=deterministic   or qwen_nonthinking
# LLM_SEED=0                           base seed for sampled requests
# LLM_THINKING_OFF_1=chat_template     how thinking is switched off for model 1
```

- **Rate limit.** The gateway allows about 120 requests per minute per key, so keep `LLM_MAX_RPM` between 100 and 115. If the limit is reached, the client waits and retries; a rate limit never becomes a failed row.
- **Thinking is off.** Every call sends `enable_thinking=False` and `reasoning_effort="off"` through the chat template. Each pipeline first checks live that the model does not think and refuses to run otherwise, and every response is checked for reasoning output (the count goes into the run's manifest).
- **Decoding.** Deterministic by default (temperature 0). `LLM_SAMPLING_PROFILE=qwen_nonthinking` uses the Qwen model card's settings without thinking (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5), with a seed derived from the prompt and `LLM_SEED`.

### Running Qwen4-35B-A3B yourself (optional)

Instead of the gateway, the model can run on your own GPU machine, in one of two ways:

1. **Through an OpenAI-compatible server** such as vLLM (no code change):

   ```env
   LLM_MODEL_3=Qwen/Qwen4-35B-A3B
   LLM_API_KEY_3=EMPTY
   LLM_BASE_URL_3=http://<gpu-machine>:8000/v1
   LLM_ACTIVE_MODEL_N=3
   ```

2. **Inside Python with `transformers`:**

   ```env
   LLM_MODEL_3=Qwen/Qwen4-35B-A3B
   LLM_BACKEND_3=transformers
   LLM_TRUST_REMOTE_CODE_3=1
   LLM_ACTIVE_MODEL_N=3
   ```

   ```bash
   uv pip install transformers torch accelerate tiktoken
   ```

   The model's tokenizer and processor are code in its repository, so it needs `trust_remote_code=True` (`LLM_TRUST_REMOTE_CODE_3=1`), which runs that code. This route has only been tested with a small stand-in model.

In both cases thinking stays off. The judge stays model 2 over HTTP, so the machine needs access to the gateway and the model-2 lines in its `.env`.

---

## Running the experiments

Everything runs from the notebooks. In VS Code or Jupyter, open a notebook, select the project's `.venv` as the kernel, and run all cells. To stop a running pipeline, restart the kernel: interrupting does not stop the worker threads that send requests.

| Step | Notebook (in `notebooks/`) | Needs the model | Size of one run |
|---|---|---|---|
| 1. Build the perturbed datasets | `perturbation/perturbation_engine.ipynb` | no | ~1 min |
| 2. LLM track, ESGenius | `llm/classification.ipynb` | yes | ~8,700 calls |
| 3. LLM track, Climate Finance Bench | `llm/reasoning.ipynb` | yes | ~1,400 answer + ~1,400 judge calls |
| 4. Agent corpus and extraction store | `agent/extraction.ipynb` | part 1 no, part 2 yes | part 2: ~1,800 calls |
| 5. Agent track, Climate Finance Bench | `agent/coordination.ipynb` | yes | ~2,700 questions × ~11 calls, about 5 hours |
| 6. Evaluation | `llm/evaluation.ipynb`, `agent/evaluation.ipynb`, `agent/insights.ipynb` | no | under a minute |

- **Three runs.** Run steps 2, 3 and 5 three times; step 5 does this in one go with `RUNS = 3`. The evaluation averages the last three complete runs and uses their spread as run-to-run noise.
- **Test runs.** Each pipeline notebook has an `N` variable for a small test run. Test runs are saved as incomplete and the evaluation ignores them.
- **Steps 1 and 4 are already done.** The perturbed datasets and the agent corpus are in the repository, so only repeat these steps if the code or the raw data changes.
- **Identical inputs are sent once.** A row whose input is identical to its clean row (the perturbation left it unchanged) reuses the clean answer.

Results go to `datasets/experiments/`, and the figures and tables made by the evaluation notebooks go to `datasets/experiments/*/figures/`.

---

## Method

### Perturbations

Each benchmark gets six perturbation types at three levels, plus the clean rows: 19 variants per question.

| Class | Types | What a score drop means |
|---|---|---|
| `noise` | char, token, format, label | The meaning is unchanged, so a drop is model fragility |
| `information_loss` | missing | Evidence was removed; abstaining can be the right behaviour |
| `fact_altering` | numeric, entity | The evidence now contradicts the ground truth; a drop is error propagation from bad data |

`label` applies to ESGenius and `entity` to Climate Finance Bench. Level 1, 2, 3 set (`alpha`, `confidence`) to (0.10, 0.90), (0.25, 0.75), (0.50, 0.50): `alpha` is the strength of the perturbation and `confidence` the probability that a row is left untouched (per number for `numeric`).

The engine guarantees, checked by `engine.verify_*` and the tests:

- The question and the correct answer are never altered. When MCQ options move (`label`), the answer key moves with them.
- Every (dataset, type, level, row) has its own seed, so the datasets are reproducible byte for byte.
- `changed` records whether the model input really differs from the clean row; drift is measured on changed rows.
- The selection of rows is nested across levels and shared by both tracks, so both perturb the same questions.

### Scoring

- **ESGenius:** accuracy, where an abstention (`Z`, "not sure") counts as wrong. The abstention rate and the accuracy on answered questions are reported separately.
- **Climate Finance Bench:** an LLM judge scores each answer from 0 to 1 against the ground truth, with a rubric per question type. The judge is a different model from the answering model, and both tracks use the same judge.
- **Three CFB question groups, never averaged together:**
  - answerable with evidence (answer quality);
  - ground truth "Not available" (whether the model says so);
  - answerable without evidence in the benchmark.

### Statistics

Every comparison is paired by question:
- the mean difference clean − perturbed, with a paired bootstrap confidence interval;
- a one-sided paired test (exact sign test for binary scores, Wilcoxon signed-rank otherwise);
- a Holm correction across the type × level cells.

Run-to-run noise comes from the repeated runs.

### CLEAR

The five dimensions are measured as follows:
- **Efficacy:** measured on clean rows.
- **Reliability:** combines run-to-run consistency with robustness on changed rows.
- **Assurance:** the share of well-formed outputs.
- **Latency (p95) and cost:** scored against one set of targets per task (`CLEAR_TARGETS`), the same for the LLM and the agent.

---

## Notebooks

**`perturbation/perturbation_engine.ipynb`** builds, verifies and saves `esgenius_perturbed.csv`, `cfb_perturbed.csv` and the assets the agent track uses to perturb evidence the same way. It shows how many rows each perturbation really changes and checks reproducibility.

**`llm/classification.ipynb`** runs ESGenius. The model answers A–D, or Z when the source text does not contain the answer. It also runs the closed-book baseline, where the model gets no source text.

**`llm/reasoning.ipynb`** runs Climate Finance Bench. The answering model answers from the document extracts; the judge scores the answer.

**`llm/evaluation.ipynb`** analyses the LLM track:
- core metrics, confusion matrix and abstention;
- paired drift and CLEAR;
- cost and latency, run stability and token footprint.

**`agent/extraction.ipynb`** has two parts. Part 1 builds the page corpus: the full text of every report, without a model. Part 2 runs the division and extraction agents over every report to build the store of key facts that `search_extractions` searches.

**`agent/capabilities.ipynb`** runs offline checks of the agent's building blocks on the real corpus:
- coverage and what each tool returns;
- that perturbed rows give perturbed evidence;
- how often retrieval finds the benchmark's evidence pages.

**`agent/coordination.ipynb`** is the multi-agent run:
- The manager routes each question by type: PE to 1 sub-agent, NR to 2, LR to 3.
- Each sub-agent makes at most four tool calls and then answers.
- The manager combines the sub-agents' answers, and the shared judge scores the result.

**`agent/evaluation.ipynb`** analyses the agent track:
- answer quality by question group and the effect of perturbed evidence;
- run-to-run noise, tool use and supervisor confidence;
- cost and CLEAR.

**`agent/insights.ipynb`** compares the LLM and the agent on the questions both answered:
- paired differences by question type;
- robustness side by side;
- cost and CLEAR;
- whether the supervisor's confidence predicts quality.

---

## Data

| Path | Contents |
|---|---|
| `datasets/ESGenius_w_ref_1136q.csv` | ESGenius: 1,136 multiple-choice questions with options, correct answer and source passage |
| `datasets/Climate Finance Bench - Dataset.xlsx` | Climate Finance Bench: 330 questions on 33 sustainability reports, with ground truth, evidence extracts and pages. Question types: PE point estimate, NR numerical reasoning, LR long-form reasoning |
| `datasets/esgenius_perturbed.csv` | 21,584 rows (1,136 × 19); perturbation columns: `answer_original`, `perturbation_type`, `perturbation_level`, `perturbation_class`, `gate_open`, `changed` |
| `datasets/cfb_perturbed.csv` | 6,270 rows (330 × 19), perturbations applied to the document extracts; adds `question_uid`, `has_extracts`, `answerable` |
| `datasets/perturbation_assets/cfb_assets.json` | Vocabulary and entity pools from the clean extracts, used to perturb the agent's evidence |
| `datasets/experiments/llm/`, `…/agent/results/` | One CSV per run plus a `.manifest.json` (dataset hash, models, settings, git commit, status counts, rate-limit and thinking checks); the evaluation selects runs through the manifests |
| `datasets/experiments/agent/corpus/` | `pages.csv.gz`: the text of 32 reports, page by page (2,713 pages). NTPC's report has no text layer, so its questions are marked `no_corpus` |
| `datasets/experiments/agent/tasks/` | Output of the division and extraction agents: how each report was split, the 10,998 extracted facts, and per-report totals |
| `datasets/experiments/legacy_v1/agent/tasks/extraction/` | Page text extracted from the CFB PDFs; the page corpus is built from it when the PDFs are not on disk |
| `documents/cfb/` | Source PDF reports, by index and company (not in git) |

---

## Library (`lib/`)

| Module | Contents |
|---|---|
| `llm/llm_client.py` | The only code that talks to a model. `chat()` adds a timeout, a token cap, retries, rate limiting and thinking detection, and returns failures instead of raising them. `assert_thinking_off()` is the live check every pipeline runs first |
| `perturbation/engine.py` | Levels, classes, the nested row selection, per-row seeds, dataset builders, `perturb_evidence()` for the agent's tools, and the invariant checks |
| `perturbation/text/` | Character and token noise, sentence dropping and reordering, number jitter, named-entity swaps (spaCy) |
| `perturbation/domain/` | MCQ option permutation, IPCC confidence-phrase swaps, an optional ESG-term swap |
| `pipelines/classification.py`, `reasoning.py` | The ESGenius run (with the closed-book baseline) and the CFB answer-and-judge run |
| `pipelines/common.py` | Ordered concurrency; identical prompts are sent once |
| `agent/corpus.py` | Page corpus and the mapping from company to report |
| `agent/retrieval.py` | BM25 search and the four tools: `search_documents`, `get_page`, `search_extractions`, `get_document_metadata` |
| `agent/extraction.py` | Division and extraction agents |
| `agent/coordination.py` | Sub-agent loop, manager, routing, usage accounting, the question-answering run |
| `evaluation/scoring.py` | Classification metrics with abstention, assurance, efficacy |
| `evaluation/judge.py` | The shared judge: prompts per question type, parsing, and helpers to check it against human labels |
| `evaluation/drift.py` | Paired drift statistics, Holm correction, run-to-run noise |
| `evaluation/clear.py` | CLEAR score and targets |
| `evaluation/footprint.py` | Token and latency footprint |
| `evaluation/runs.py` | Saving runs with manifests, loading and averaging them |
| `evaluation/report.py` | Summaries and table export shared by the evaluation notebooks |

## Tests

78 offline tests (`uv run pytest tests -q`). They cover:
- the perturbation engine's guarantees, including that the shipped datasets match what the code produces;
- the statistics;
- the model client: retries, rate limits and the thinking check;
- both pipelines end to end, with a fake model.

## License

MIT. See `license`.
