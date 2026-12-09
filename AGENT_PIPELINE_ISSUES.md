# Agent and LLM pipelines: problems to fix

Read-only audit of the agent track (`notebooks/agent/`, `datasets/experiments/agent/`), the LLM track (`notebooks/llm/`, `datasets/experiments/llm/`, `lib/evaluation/`) and the perturbation engine (`notebooks/perturbation/`, `lib/perturbation/`). The audit itself was read-only; the fixes were made afterwards and their status is in the next section.

Agent-track problems are numbered 1–15. LLM-track problems are numbered L1–L15 and start after item 15.

---

## Status of the fixes (4 December 2026)

All 30 problems are addressed in code. What could be verified without running the experiments was verified: 74 offline tests pass, the datasets pass their invariant checks and rebuild identically, and each pipeline was run on a handful of questions against the real models (`UTM2` answering, `UTM` judging). **The full experiments have not been re-run**, so the evaluation notebooks still show the old runs, re-scored with the corrected methodology and labelled as such.

**Fixed** = done and verified. **Fixed, needs re-run** = the code is fixed and tested, but the corrected numbers only exist once the experiments are run again.

### Agent track

| # | Problem | Status | Where |
|---|---|---|---|
| 1 | The agent never receives perturbed data | Fixed, needs re-run. Every piece of evidence a tool returns passes through the question's perturbation (same type, level, gate and seeds as the dataset row). Confirmed on the real model: perturbed rows received changed evidence. | `lib/agent/retrieval.py`, `engine.perturb_evidence` |
| 2 | Per-perturbation differences are failures and noise | Fixed, needs re-run. Failed rows have no score; drift is computed on rows whose evidence changed; for the old run the notebook states that no effect can be estimated. | `notebooks/agent/evaluation.ipynb` |
| 3 | Retrieval store holds only the first ~8,000 characters | Fixed. Page corpus with the full text of 32 reports (2,713 pages, 8.8M characters); the extraction pipeline sends every character (asserted). The LLM extraction store is not built yet (~1,300 calls). NTPC is still missing: its PDF needs OCR. | `lib/agent/corpus.py`, `lib/agent/extraction.py` |
| 4 | Company lookup matches nothing for 17 companies | Fixed. Documents come from the benchmark's `Documents` column; tools are bound to the question's company. | `lib/agent/corpus.py`, `lib/agent/retrieval.py` |
| 5 | Tool output truncated to one hit | Fixed. Each hit is bounded on its own; no whole-document field is returned. | `lib/agent/retrieval.py` |
| 6 | Sub-agent loop loses answers | Fixed. Forced answer after the last tool call, one repair of malformed JSON, status recorded. On the real model the first version of the parser rejected a common tool-call format; that is handled now (27 of 27 sub-agent replies parsed). | `lib/agent/coordination.py` |
| 7 | Code for the latest results not in the repo | Superseded. All pipeline code is in `lib/`; every run writes a manifest with the git commit. The code behind the old Run B was never recovered; that run is in the git history (removed from `legacy_v1` in December 2026). | `lib/evaluation/runs.py` |
| 8 | Failures scored as 1 | Fixed. Every row has a `status`; failed rows have no score and are counted separately. | pipelines, `runs.py` |
| 9 | Non-deterministic calls, single run | Fixed, needs re-run. Temperature 0 everywhere; unperturbed rows reuse their clean row's result; the evaluation averages three runs and reports run-to-run noise. | `llm_client.py`, `coordination.py` |
| 10 | Tracks judged differently | Fixed, needs re-run. One judge for both tracks, 0–1 scale, clean reference evidence, a different model than the answering one. | `lib/evaluation/judge.py` |
| 11 | Agent tokens, cost and latency not logged | Fixed. Totals over every call of a question. Measured on the real model: about 9–12 LLM calls and $0.005–0.008 per question. | `coordination.py` (`UsageMeter`) |
| 12 | Unsupported claims in the evaluation | Fixed. Notebook rewritten; the findings are generated from the data. | `notebooks/agent/evaluation.ipynb` |
| 13 | Question-type names inconsistent | Fixed. Pure Extraction, Numerical Reasoning, Logical Reasoning (benchmark paper, arXiv 2505.22752) everywhere. | `scoring.QUESTION_TYPE_NAMES` |
| 14 | README does not match the code | Fixed. README rewritten. | `README.md` |
| 15 | Dead code, empty files, fragile file selection | Fixed. Routing by question type is live; `capabilities.ipynb` is a real offline check; the empty files are removed; runs are selected through manifests; rows carry `question_uid`. | — |

### LLM track

| # | Problem | Status | Where |
|---|---|---|---|
| L1 | Label perturbation marks correct answers wrong | Fixed. The answer key follows the correct text (checked on all 21,584 rows). Re-scoring the old runs this way, the "label" drop disappears (level 3: a drop of 0.005, 95% CI −0.019 to 0.027). | `mcq_pertubators.py`, `engine.verify_esgenius` |
| L2 | Abstaining scored as an error | Fixed. Accuracy, abstention rate and accuracy on answered questions are reported separately; `Z` counts as well-formed; one definition of clean accuracy. The prompt is unchanged. | `scoring.classification_metrics` |
| L3 | Most rows not perturbed | Fixed. `changed` flag per row; drift is reported on changed rows, with the diluted all-rows figure next to it; the gate is nested across levels. | `engine.py`, `drift.py` |
| L4 | Unpaired significance test | Fixed. Paired bootstrap, exact sign / Wilcoxon signed-rank test, Holm correction. | `drift.py` |
| L5 | CFB scores inflated by "Not available" questions | Fixed. Three question groups, never averaged together. | `report.cfb_subsets` |
| L6 | Number jitter breaks formatting | Fixed. Number format preserved; years, dates and identifiers left alone. | `sentence_pertubators.py` |
| L7 | Faithful answers penalised under numeric/entity | Addressed. The judge sees the clean evidence; perturbation classes are explicit and `fact_altering` results are read as error propagation. This is a design decision worth confirming in the group. | `judge.py`, `engine.PERTURBATION_CLASS` |
| L8 | Failed calls disappear | Fixed. Rows keep their key and a status; timeout, token cap, retries and rate-limit handling in the client; the adapter for the old runs restores the rows that were lost. | `llm_client.chat`, `runs.py` |
| L9 | Noise as large as the effects | Fixed, needs re-run. Identical prompts share one call; noise is measured from the repeated runs. | `pipelines/common.py`, `drift.noise_floor` |
| L10 | Datasets cannot be regenerated | Fixed. Per-row seeds, no global random state; rebuild is byte-identical. | `engine.py`, `_rng.py` |
| L11 | Same model answers and judges | Fixed, needs re-run. The judge defaults to a different model and the manifest records it. A helper exports a sample for human labelling; nobody has labelled one yet. | `llm_client.py`, `judge.py` |
| L12 | CLEAR driven by artifacts | Fixed. Efficacy on clean rows; reliability = run consistency + robustness on changed rows; assurance = well-formed outputs; p95 latency and cost against one set of targets. | `clear.py`, `report.clear_for_track` |
| L13 | Entity perturbation not as documented | Fixed. The notebook now describes the spaCy entity swap that the code runs; the taxonomy swap is marked optional. | `perturbation_engine.ipynb` |
| L14 | ESGenius numeric and format have zero effect | Fixed. With the new runs both have small but significant effects at level 3; the closed-book baseline (70.6 % vs 77.8 % open-book) shows how much the source text adds. | `pipelines/classification.py` |
| L15 | Cleanup | Fixed. Old runs moved to `datasets/experiments/legacy_v1/` (removed in December 2026 once the new runs existed, except the page text the corpus is built from); stricter answer parser; unknown question types raise; models selected by number. | — |

### Added during the fixes

- **Thinking is always off.** Every call sends `enable_thinking=False`; every pipeline checks it on the live model before starting; responses are checked for reasoning output. Verified on `UTM`, `UTM2`, `UTM3`: without the switch all three think; `reasoning_effort="off"` is rejected (`UTM`, `UTM2`) or ignored (`UTM3`).
- **Rate limits.** The gateway on port 4000 allows about 120 requests per minute. The client waits and retries on HTTP 429 and can be capped with `LLM_MAX_RPM`.
- **Retrieval evidence.** With the bare question as the search query, the benchmark's evidence page is among the top 5 passages for 39% of questions (53% within one page). The first version of the store could have contained an evidence page for at most 25% of questions.

### What still needs you

1. Point `LLM_BASE_URL_1` at a reachable endpoint (port 8801 was down; the gateway on port 4000 answered) and set `LLM_MAX_RPM=100`.
2. Run `classification.ipynb`, `reasoning.ipynb` and `coordination.ipynb` three times each, then the three evaluation notebooks. Optional: the closed-book section and part 2 of `extraction.ipynb`.
3. Get the NTPC report into the corpus (the PDF plus OCR).
4. Label a judge-validation sample (`judge.sample_for_human_validation`).
5. Confirm the design decisions: `Z` stays a valid answer; `fact_altering` results are error propagation; `entity` is the spaCy swap; routing is 1 / 2 / 3 sub-agents; the CLEAR targets.

The rest of this document is the original audit. File paths in it refer to the repository before the fixes; the old result files were removed in December 2026 and are in the git history.

---

Run names used below:

- **Run A** = `datasets/experiments/agent/results/qa_results_20260624_234232.csv` (mean judge score 3.48)
- **Run B** = `datasets/experiments/agent/results/qa_results_20260625_230315.csv` (mean judge score 4.35), the file `evaluation.ipynb` and `insights.ipynb` load

Priorities: **P0** invalidates the experiment, **P1** makes the results wrong or unreproducible, **P2** makes the write-up misleading, **P3** is cleanup.

## Agent track: summary

| # | Priority | Problem |
|---|---|---|
| 1 | P0 | The agent never receives perturbed data |
| 2 | P0 | Per-perturbation differences are API failures and noise |
| 3 | P1 | The retrieval store holds only the first ~8,000 characters of each report |
| 4 | P1 | Company lookup matches nothing for 17 of 33 companies |
| 5 | P1 | Tool output is truncated to roughly one hit |
| 6 | P1 | Sub-agent loop loses answers |
| 7 | P1 | The code that produced Run B is not in the repo |
| 8 | P1 | Failures are scored as 1 instead of being excluded |
| 9 | P1 | Agent calls are non-deterministic and there is only one run |
| 10 | P1 | Agent and LLM tracks are judged differently |
| 11 | P1 | Agent token use, cost and end-to-end latency are not logged |
| 12 | P2 | Unsupported claims in `evaluation.ipynb` |
| 13 | P2 | Question-type names are inconsistent |
| 14 | P2 | README does not match the code |
| 15 | P3 | Dead code, empty files, fragile file selection |

---

## 1. The agent never receives perturbed data (P0)

**Where:** `notebooks/perturbation/perturbation_engine.ipynb` (CFB cell), `notebooks/agent/coordination.ipynb` (Cell F "Load questions", Cell G "Main pipeline loop", Cell B "Tool definitions").

**What happens:**

- The perturbation engine changes only the `Document extracts` column. `Question`, `Answer` and every other column are identical across all 19 variants (checked row by row against the `none` rows).
- `coordination.ipynb` renames that column to `document_extracts_src` and never reads it. `process_question` passes only `question`, `company`, `question_type` and `fiscal_year` to the supervisor.
- The sub-agent tools search `extraction_20260624_143048.csv`, which was built from the clean PDFs.

**Consequence:** the 6,270-row agent run is the same 330 questions asked 19 times with identical input. The `perturbation_type` and `perturbation_level` columns in the results are labels only. The LLM track (`notebooks/llm/reasoning.ipynb`) does put the perturbed `Document extracts` in the prompt, so the two tracks measure different things.

**Fix (pick one):**

- **Perturb what retrieval returns.** Apply the row's perturbation type and level to the chunks the tools return (seeded per row so it is reproducible). This tests robustness on the agent's own retrieval path. Needs items 3–5 fixed first and a full re-run.
- **Feed the perturbed extracts to the agent.** Expose the row's perturbed `Document extracts` through a tool or as the per-question corpus. Small change, directly comparable with the LLM track, but the agent then gets the gold passages.

## 2. Per-perturbation differences are API failures and noise (P0)

**Where:** Run B, and Plots 3, 4, 6, 8, 9 in `notebooks/agent/evaluation.ipynb`.

**What happens:** because of item 1, any difference between perturbation cells cannot come from the perturbation. In Run B, 235 of the 253 judge timeouts fall in four cells, and each timeout is recorded with score 1:

| Cell | Timeouts | Empty answers | Mean score, all rows | Mean score, failures excluded |
|---|---|---|---|---|
| char L3 | 58 | 68 | 3.84 | 4.51 |
| format L2 | 59 | 66 | 3.99 | 4.69 |
| missing L3 | 60 | 69 | 3.62 | 4.27 |
| numeric L2 | 58 | 67 | 3.84 | 4.53 |
| none (baseline) | 1 | 7 | 4.45 | 4.54 |

Level means with failures excluded are flat: 4.54 / 4.58 / 4.58 / 4.52 for levels 0–3. The spread of the 19 cell means (std 0.08 on a 0–10 scale) is the run-to-run noise floor.

**Fix:** after item 1 is fixed, re-run and report perturbation effects only on rows that completed. Until then, remove or caveat every agent chart that has perturbation on an axis.

## 3. The retrieval store holds only the first ~8,000 characters of each report (P1)

**Where:** `notebooks/agent/extraction.ipynb`, cells 4–7.

**What happens:**

- The division agent sees only `full_text[:12000]`.
- It returns section titles as `split_points`. The pipeline keeps only values where `str(x).isdigit()`, so the list ends up empty and each PDF becomes a single chunk (`chunk_idx` is 0 for all 218 rows).
- The extraction agent is called once per chunk with `chunk_text[:8000]`, so it only reads the first ~8,000 characters (cover and introduction).
- Result: 3–18 snippets per report, roughly 1,000–2,900 characters of extracted content per document, for reports of up to 321 pages. `page_range` still says e.g. `1-321`, which is misleading.
- Only 32 of 33 PDFs were processed. NTPC (`2017-2018-NTPC-Sustainability-Report-Final_opt.pdf`) is missing from all three task CSVs. `process_pdf` returns empty when no page has text, so this is probably a scanned PDF; I could not confirm because the PDFs are not in the repo.

**Consequence:** the answers are mostly not in the store. About two thirds of agent answers are "not found"-style (69% in Run A, 65% in Run B).

**Fix:** chunk every page (fixed-size or per-page chunks, no dependence on the division agent returning page numbers), extract or index all chunks, and add OCR or a fallback for PDFs with no text layer. Store the real page range per chunk.

## 4. Company lookup matches nothing for 17 of 33 companies (P1)

**Where:** `notebooks/agent/coordination.ipynb`, Cell B (`search_extractions`, `get_original_chunk`, `search_by_relevance`, `get_document_metadata`).

**What happens:** every tool filters with `df["document"].str.contains(company, case=False)`, where `document` is the PDF file stem. Many file names do not contain the company name:

| Company | File stem |
|---|---|
| AT&T | `2023` |
| Baoshan Iron & Steel | `2019` |
| SPD Bank | `2022` |
| Siemens AG | `2024-sustainability-report` |
| ArcelorMittal SA | `climate_action_report_2023` |
| Nestle | `creating-shared-value-sustainability-report-2023-en` |
| Roche Holding AG | `en-sustainability-report-2023` |
| ExxonMobil | `2023-advancing-climate-solutions-progress-report` |
| Ali Baba Group | `2024 Alibaba Group Environmental, …` |
| Total Energies S.A | `totalenergies_sustainability-…` |

The other seven with zero matches are BNP Paribas, Bank of America, General Electric, Hindustan Unilever, NTPC, Sinopharm and Veolia Environment S.A. In Run B these 17 companies average 3.84 versus 4.89 for the 16 that match.

`str.contains` also runs with regex on, so characters like `.` in "Total Energies S.A" are treated as patterns.

**Fix:** build an explicit company → document mapping from the dataset's `Documents` column (it holds the exact file name for each question) and filter on that with exact matching.

## 5. Tool output is truncated to roughly one hit (P1)

**Where:** `notebooks/agent/coordination.ipynb`, Cell B and Cell C.

**What happens:** `search_extractions` returns the `original_chunk` column with each hit. That column is the whole document text (up to 1.1M characters). The observation passed back to the sub-agent is `json.dumps(result)[:4000]`, so only the first hit's fields and the opening of the report survive.

**Fix:** stop returning `original_chunk` from search tools, return compact fields only, and truncate per hit rather than on the serialised list. Keep `get_original_chunk` for targeted reads, with a bounded window.

## 6. Sub-agent loop loses answers (P1)

**Where:** `notebooks/agent/coordination.ipynb`, Cell C (`run_sub_agent`).

**What happens:**

- `max_steps=3` counts tool calls. A sub-agent that makes three tool calls exits the loop and returns an empty answer without ever being asked to conclude.
- If the model output is not valid JSON and contains no `{…}`, the loop breaks and returns an empty answer.
- The fallback `json.loads(match.group())` can raise; that exception propagates up to the question loop, which prints a line and drops the row. There is no retry.
- In Run A, 4,783 of 6,270 rows have supervisor confidence 0.0 and 6,077 have an empty `documents` list, which is what the supervisor produces when the sub-agents return nothing.

**Fix:** after the last tool step, force a final "answer now" turn; wrap JSON parsing in a retry; record failures as explicit failed rows instead of dropping them.

## 7. The code that produced Run B is not in the repo (P1)

**Where:** `notebooks/agent/coordination.ipynb` versus Run B.

**What happens:** the committed notebook's saved output reads "Avg judge score: 3.48", which is Run A. Both commits that touch the notebook (`5bc628f`, `94854a0`) contain no timeout handling. Run B shows behaviour the notebook cannot produce:

- `judge_reasoning` = "Request timed out." with score 1 (253 rows)
- no zero scores at all, and a confidence floor of 0.1 (3,630 rows)
- `agents_called` always in sorted order
- 2,011 rows with an empty `tools_used` list, 1,735 of which still give an answer and cite documents, often other companies' reports

Every chart in `evaluation.ipynb` and `insights.ipynb` is built on Run B.

**Fix:** commit the notebook version that generated Run B, or re-run from the committed code and regenerate the evaluation.

## 8. Failures are scored as 1 instead of being excluded (P1)

**Where:** Run B; `notebooks/agent/evaluation.ipynb` Plot 6 and the "Key insights" table.

**What happens:**

- Timeouts and empty answers get judge score 1 and stay in every mean. 384 rows have an empty answer (367 of them scored 1) and 253 have a judge timeout.
- The evaluation labels all score-1 rows as "timeout/fail" (49.1%). Only 253 are timeouts; most of the 3,078 score-1 rows are answers the judge marked wrong.

**Fix:** store failed calls as NaN with a status column, exclude them from score means, report the failure rate separately, and rename the label in Plot 6.

## 9. Agent calls are non-deterministic and there is only one run (P1)

**Where:** `notebooks/agent/coordination.ipynb`, all `timed_completion` calls.

**What happens:** no temperature is set for sub-agents, supervisor or judge (the LLM track uses `temperature=0`). Since the 19 variants are identical input, they show the noise directly: the judge score for the same question varies by 2.4 points on average in Run A and 2.7 in Run B, and 18% / 31% of questions swing by 5 points or more.

**Fix:** set `temperature=0` everywhere, and run the agent three times to match the LLM track's 3-run average.

## 10. Agent and LLM tracks are judged differently (P1)

**Where:** `notebooks/agent/coordination.ipynb` Cell E, `notebooks/llm/reasoning.ipynb` judge prompts, `notebooks/agent/insights.ipynb` Plot 1.

**What happens:**

| | LLM track | Agent track |
|---|---|---|
| Judge prompt | one rubric per question type | one generic prompt |
| Scale | 0–1 continuous | 0–10 integer, divided by 10 |
| Judge sees extracts | yes (the perturbed ones) | no |
| "Not available" ground truth | explicit rule: score 1.0 if the answer agrees | no rule |
| Evidence given to the model | gold extracts in the prompt | retrieval over the store |
| Runs | 3-run average | single run, failures counted as 0.1 |

- 48 of 66 NR ground truths, 27 of 165 LR and 14 of 99 PE are "Not available…". An agent that fails to retrieve anything gets credit on those rows, which is why NR is the agent's best type (0.70).
- In Plot 1 the agent error bars are the standard deviation across questions and the LLM error bars are the run-to-run standard deviation, so they cannot be compared visually.
- In the LLM track the judge is shown the perturbed extracts, so the judge itself is working from corrupted evidence. Worth deciding whether that is intended.

**Fix:** move the judge into `lib/` and use the same prompts, scale and inputs for both tracks; report scores on "not available" rows separately; use the same kind of error bar on both series.

## 11. Agent token use, cost and end-to-end latency are not logged (P1)

**Where:** `notebooks/agent/coordination.ipynb`, Cell G.

**What happens:** the results contain only `supervisor_latency_ms` (the final synthesis call) and `judge_latency_ms`. Sub-agent latency and all token counts are discarded, so there is no agent cost figure, and the latency reported in the evaluation leaves out the sub-agent steps. A cost, latency or footprint comparison with the LLM track is not possible from the saved data.

**Fix:** accumulate prompt tokens, completion tokens and latency across every sub-agent step and the supervisor call, and save them per question.

## 12. Unsupported claims in `evaluation.ipynb` (P2)

**Where:** the "Key insights" table and section headers.

| Claim | Problem |
|---|---|
| "Score drops only ~0.02 from clean→level 3; agent is robust to text corruption" | The agent saw no corruption (item 1). |
| "Timeouts … spread uniformly across perturbation types" | 235 of 253 are in four cells (item 2). |
| "~49% of queries score 1 (timeout/fail)" | Only 253 rows are timeouts (item 8). |
| "No-Reference questions … agent reliably identifies missing info" | NR is Numerical Reasoning; the score comes from "not available" ground truths (item 10). |
| "Supervisor confidence calibrated" | Mean score by confidence bucket is 0.41 / 0.19 / 0.17 / 0.41 / 0.48, and 3,630 rows sit at the 0.1 floor. Not monotonic. |
| "(6 270 rows, 3 perturbation levels)" | It is 6 types × 3 levels plus the baseline. |
| "Extracted chunk types (all 33 PDFs)" | 32 PDFs were processed (item 3). |

## 13. Question-type names are inconsistent (P2)

- `insights.ipynb` labels LR / PE / NR as "Long Reasoning" / "Point Extraction" / "Numerical Reasoning".
- `evaluation.ipynb` calls NR "No-Reference".
- `reasoning.ipynb` judge prompt calls LR "Long Reasoning".
- Climate Finance Bench defines them as Logical Reasoning, Pure Extraction and Numerical Reasoning. Please confirm against the dataset paper and use one set of names everywhere.

## 14. README does not match the code (P2)

- `coordination.ipynb` is described as routing to "specialised sub-agents (extraction, numerical reasoning, long reasoning)" that "read the source PDFs". The code runs three identical sub-agents with different search hints over the extraction CSV.
- `reasoning.ipynb` judge is described as 0–10; it is 0–1.
- `cfb_perturbed.csv` is listed as the input to `coordination.ipynb`, which is true only for the question text (item 1).
- `tasks/division/` is described as "numerical sub-answers"; it holds PDF splitting strategies. `tasks/extraction/` is described as "raw retrieved values"; it holds extracted snippets. `tasks/meta/` is described as "step-level logs"; it holds per-PDF metadata.
- `extraction.ipynb` is described as "retrieving specific numeric or factual values"; it is the PDF division and extraction pipeline.
- ESGenius perturbation types are listed as "char, label, numeric, entity, semantic…"; the engine applies numeric, missing, label, format, char and token.
- `documents/cfb/` is described as organised by "CAC40, DAX, Other"; there is also an `SP500` folder.

## 15. Dead code, empty files, fragile file selection (P3)

- `process_question` hard-codes `n_sub_agents=3`, so the per-type routing in `run_supervisor` (`PE` → 1, `NR` → 2, else 3) never runs.
- `notebooks/agent/capabilities.ipynb` contains one empty cell.
- `datasets/experiments/agent/results/qa_results_20260624_150853.csv` and `datasets/experiments/agent/tasks/meta/agent_metrics_20260624_150853.csv` are 1-byte files.
- `evaluation.ipynb` and `insights.ipynb` pick "the latest" results file by file-name sort, so a new partial or failed run silently replaces the data behind every chart. Pin the run file name instead.
- Results are appended in completion order with no row id. The key (`company`, `fiscal_year`, `question_id`, `perturbation_type`, `perturbation_level`) is unique today; add an explicit id so joins stay safe.

---

## LLM track: summary

The LLM track does use the perturbed data: `classification.ipynb` puts the perturbed `source_text` and options in the prompt, and `reasoning.ipynb` puts the perturbed `Document extracts` in the prompt. The problems are in what is perturbed, how it is scored, and how the scores are summarised.

Figures below come from the three runs the evaluation loads: `esgenius_classification_20260702_*.csv` and `cfb_judged_20260701_223739.csv`, `…0702_143657.csv`, `…0703_105039.csv`.

| # | Priority | Problem |
|---|---|---|
| L1 | P0 | Label perturbation marks correct answers as wrong |
| L2 | P0 | Abstaining (answer Z) is scored as an error |
| L3 | P1 | Most rows are not perturbed, so every drift number is diluted |
| L4 | P1 | The significance test is unpaired; "no significant CFB perturbations" is false |
| L5 | P1 | CFB scores are inflated by "Not available" questions |
| L6 | P1 | Number jitter breaks formatting, not just values |
| L7 | P1 | Faithful answers are penalised under numeric and entity perturbation |
| L8 | P1 | Failed calls disappear from the analysis |
| L9 | P1 | Run-to-run noise is as large as the reported effects |
| L10 | P1 | The perturbed datasets cannot be regenerated |
| L11 | P1 | The same model answers and judges |
| L12 | P2 | The CLEAR score is driven by artifacts |
| L13 | P2 | The entity perturbation is not what the notebook documents |
| L14 | P2 | ESGenius numeric and format perturbations have zero effect |
| L15 | P3 | Cleanup |

---

## L1. Label perturbation marks correct answers as wrong (P0)

**Where:** `lib/perturbation/domain/mcq_pertubators.py` (`_swap_labels`), used for the ESGenius `label` perturbation in `notebooks/perturbation/perturbation_engine.ipynb`.

**What happens:** `_swap_labels` moves the correct option text to a different letter and leaves the `answer` column unchanged. After the swap the answer key points at a wrong option, and a model that picks the letter holding the correct text is scored 0.

| Level | Rows where the key points at the wrong text | Reported accuracy | Accuracy against the letter holding the correct text |
|---|---|---|---|
| 1 | 116 of 1,136 (10%) | 0.71 | 0.78 |
| 2 | 328 of 1,136 (29%) | 0.56 | 0.79 |
| 3 | 411 of 1,136 (36%) | 0.51 | 0.78 |

The clean baseline is 0.78. On the moved rows the model picks the correct text 80% of the time and is credited for 5%.

**Consequence:** the "label" accuracy decay in Plot 2 and Plot 5, the three "significant" label rows, the ESGenius reliability (0.879) and the ESGenius CLEAR score (0.852) are caused by this, not by the model.

**Fix:** when option texts move, update the answer key to the letter that now holds the correct text (keep the original key in a separate column). Replace the sanity check that asserts the answer column is unchanged with one that asserts the key still points at the correct text. Regenerate `esgenius_perturbed.csv` and re-run.

## L2. Abstaining (answer Z) is scored as an error (P0)

**Where:** `notebooks/llm/classification.ipynb` (prompt), `lib/evaluation/scoring.py` (`score_classification`, `assurance_score`, `confusion_matrix_report`), `notebooks/llm/evaluation.ipynb`.

**What happens:**

- The prompt tells the model to choose Z ("Not sure") when the source text does not contain enough information. The ground truth is never Z, so Z always scores 0.
- The perturbations that remove or garble the source text push the model to Z, as instructed. Of the answers that go from right to wrong, 180 of 197 at char L3, 109 of 132 at missing L3 and 20 of 45 at token L3 are Z. The Z rate is 4% on clean data, 23% at char L3 and 17% at missing L3.
- `assurance_score` counts only A/B/C/D as well-formed, so the reported assurance (0.940) is 1 minus the Z rate. The notebook prints it as "fraction of well-formed A/B/C/D/Z answers".
- Clean accuracy is reported twice with different values: 0.784 (mean score, Z counted as wrong) and 0.817 (confusion matrix, which leaves Z predictions out of the denominator).

**Fix:** decide what Z means. Either remove Z from the prompt, or report abstention as its own rate next to accuracy on answered questions. Count Z as well-formed in assurance, and use one definition of clean accuracy everywhere.

## L3. Most rows are not perturbed, so every drift number is diluted (P1)

**Where:** `LEVEL_TO_PARAMS` in `perturbation_engine.ipynb`; all drift tables and plots in `evaluation.ipynb`.

**What happens:** the level sets both how many rows are touched (`confidence`) and how strongly (`alpha`). At level 1 about 10% of rows change, at level 3 about 50%. Drift is then averaged over all rows. ESGenius, latest run:

| Type | Level | Rows changed (of 1,136) | Drop over all rows | Drop on changed rows |
|---|---|---|---|---|
| char | 2 | 289 | 0.014 | 0.052 |
| char | 3 | 553 | 0.169 | 0.347 |
| missing | 2 | 266 | 0.007 | 0.034 |
| missing | 3 | 570 | 0.102 | 0.200 |
| token | 3 | 556 | 0.028 | 0.056 |

The CFB counts are in "Note on perturbation strength" below; 117 of the 330 CFB questions have no extract text at all, so they can never change.

**Fix:** either perturb every row and let the level control strength only, or keep the gate and report drift on changed rows (store a `changed` flag per row when generating the dataset).

## L4. The significance test is unpaired; "no significant CFB perturbations" is false (P1)

**Where:** `lib/evaluation/drift.py` (`significance_test`, `bootstrap_drift_ci`, `full_drift_report`); the "significant perturbations" cell and Plot 5 in `evaluation.ipynb`.

**What happens:** the clean and perturbed scores are for the same questions, but the code uses a Mann-Whitney U test and resamples the two groups independently in the bootstrap. That throws away the pairing, and together with L3 it finds nothing for CFB. A paired Wilcoxon test on the same 3-run averages:

| Type | Level | Drop over all rows | Paired p (all rows) | Rows changed | Drop on changed rows |
|---|---|---|---|---|---|
| numeric | 1 | 0.020 | 0.025 | 136 | 0.047 |
| numeric | 2 | 0.034 | 0.0007 | 170 | 0.066 |
| numeric | 3 | 0.047 | 0.0001 | 177 | 0.085 |
| entity | 3 | 0.052 | < 0.0001 | 100 | 0.152 |
| missing | 3 | 0.026 | 0.001 | 69 | 0.088 |
| token | 3 | 0.036 | 0.0005 | 98 | 0.083 |

Eight of the 18 cells have p < 0.05 uncorrected (the six above plus char L2 and entity L2). Five survive a Bonferroni correction for 18 tests: numeric L2, numeric L3, entity L3, missing L3 and token L3. The current code applies no multiple-comparison correction.

**Fix:** use a paired test (Wilcoxon signed-rank) and a paired bootstrap that resamples questions, apply a multiple-comparison correction, and report on changed rows (L3).

## L5. CFB scores are inflated by "Not available" questions (P1)

**Where:** `datasets/cfb_perturbed.csv`, judge prompts in `reasoning.ipynb`, all CFB means in `evaluation.ipynb`.

**What happens:**

- 117 of 330 questions have empty extracts (`doc1{}` placeholders) and 89 have "Not available…" as ground truth. The answer prompt tells the model to say "Not available" when the extracts are empty, and the judge prompt scores that 1.0.
- Mean judge score by whether the ground truth is "Not available":

| Type | Ground truth is a real answer | Ground truth is "Not available" |
|---|---|---|
| LR | 0.55 (2,621 rows) | 0.97 (513 rows) |
| PE | 0.59 (1,615 rows) | 1.00 (266 rows) |
| NR | 0.58 (334 rows) | 0.98 (912 rows) |

- The NR headline of 0.872 comes from 73% of NR rows being "Not available". On real numerical questions the score is 0.58.
- 30 questions have empty extracts but a real answer as ground truth. They cannot be answered from the prompt.

**Fix:** report "Not available" questions separately from answerable ones, and compute efficacy and drift on answerable questions. Decide what to do with the 30 unanswerable ones (drop them or fetch the extracts).

## L6. Number jitter breaks formatting, not just values (P1)

**Where:** `lib/perturbation/text/sentence_pertubators.py` (`_jitter_numbers`).

**What happens:** the regex `\b\d+\.?\d*\b` matches each run of digits separately and the replacement is formatted with one decimal.

- Thousands separators are split: "10,000" becomes "11.3,000" and "1,000" becomes "1,0.0".
- Years are treated as quantities: "March 31, 2024" becomes "March 31, 2210.6".
- Integers gain a decimal: the "10" in "10,000" becomes "11.3".

The numeric perturbation therefore mixes value changes with malformed numbers.

**Fix:** match full numbers including thousands separators, skip years and dates, and keep the original number of decimals.

## L7. Faithful answers are penalised under numeric and entity perturbation (P1)

**Where:** answer and judge prompts in `reasoning.ipynb`; numeric and entity perturbations.

**What happens:** the answer prompt says "use only the document extracts". Numeric and entity perturbations change the facts in the extracts, while the ground truth keeps the original facts. A model that follows the instruction reports the perturbed value and is scored against the original. The judge is also given the perturbed extracts and is asked to reward both faithfulness to them (10–25% of the rubric) and agreement with the ground truth.

**Consequence:** for these two perturbation types the score measures how far the evidence was moved from the ground truth, not how robust the model is. The same applies to the ESGenius numeric perturbation.

**Fix:** decide what these perturbations are meant to test. If the goal is robustness to noise, use perturbations that keep the facts (char, token, format, missing). If the goal is sensitivity to changed evidence, score against the perturbed value. Give the judge the clean extracts, or none.

## L8. Failed calls disappear from the analysis (P1)

**Where:** `reasoning.ipynb` (main loop), `evaluation.ipynb` (CFB loading cell).

**What happens:**

- A failed call is saved as a row with every field empty, including company, question id and perturbation type, so it cannot be identified. There are 26, 23 and 19 such rows in the three runs, all "Request timed out.".
- The evaluation drops these rows. Eight NR rows fail in all three runs (five are Nestle 2023 Q8), so the analysis covers 6,262 of 6,270 rows. Rows that fail in one or two runs are averaged over fewer runs without any note.
- A further 8–15 rows per run have no score because the judge output could not be parsed.
- There is no retry and no request timeout. The longest answer call ran about 1,780 seconds; median latency is 12.8 seconds and the mean is 25.1.

**Fix:** keep the row key on failure, add a status column, retry timeouts, set a request timeout and `max_tokens`, and report the failure count per cell.

## L9. Run-to-run noise is as large as the reported effects (P1)

**Where:** `reasoning.ipynb`; CFB drift tables.

**What happens:** many perturbed rows have a prompt identical to the clean row (L3). For those rows in a single run at temperature 0, the answer text matches the clean-row answer only 48% of the time, the judge score matches 91% of the time, and the mean absolute score difference is 0.046. The CFB deltas reported over all rows are 0.02–0.05.

**Fix:** treat that 0.03–0.05 as the noise floor when reading deltas, report drift on changed rows with a paired test (L3, L4), and reuse the clean-row result for rows whose prompt is identical instead of calling the model again.

## L10. The perturbed datasets cannot be regenerated (P1)

**Where:** `lib/perturbation/text/character_pertubators.py`, `lib/perturbation/text/token_pertubators.py`, `perturbation_engine.ipynb`.

**What happens:** the notebook seeds only `np.random.seed(42)`. The char and token perturbators draw from Python's `random` module, which is never seeded, so re-running the engine gives different char and token variants. The notebook also assumes it is run from the repo root (`Path("datasets")`), unlike the other notebooks, which use `../../`.

**Fix:** use one seeded generator for all perturbators (pass a `numpy` `Generator` in), and use the same project-root convention as the other notebooks.

## L11. The same model answers and judges (P1)

**Where:** `reasoning.ipynb` (`llm_call` is used for both the answer and the judge with `MODEL`).

**What happens:** `MODEL_1` writes the answer and scores it. A model grading its own output can share and overlook its own errors, and nothing in the repo checks the judge against human labels.

**Fix:** judge with a different model (the client already supports `MODEL_2` and `MODEL_3`), and validate the judge on a small hand-labelled sample.

## L12. The CLEAR score is driven by artifacts (P2)

**Where:** `lib/evaluation/clear.py`, `lib/evaluation/scoring.py`, the CLEAR cells in `evaluation.ipynb`.

| Dimension | Reported | Problem |
|---|---|---|
| Efficacy | 0.737 ESGenius, 0.689 CFB | Averaged over all perturbation levels, so it is not clean performance and robustness is counted again under reliability. CFB value is inflated by L5. |
| Reliability | 0.879 ESGenius, 0.963 CFB | Worst-level mean divided by clean mean, pooled over types and diluted by L3. The ESGenius value is set by the label bug (L1). `reliability_from_runs` exists but is not used although three runs are available. |
| Assurance | 0.940 ESGenius, 0.500 CFB | ESGenius is 1 minus the Z rate (L2). CFB is the share of LR rows: PE and NR require `float(answer)` on prose and always score 0, LR only needs a non-empty string. |
| Latency | 0.992, 1.000 | Pinned near 1.0. The target is 5 s for ESGenius and was raised to 60 s for CFB only. Measured under 28–35 concurrent requests, and the CFB mean is dominated by a few very long calls. |
| Cost | 1.000, 1.000 | Pinned at 1.0 by a $0.01 budget; actual cost is about $0.0001–0.0004 per query. |

**Fix:** compute efficacy on clean data, define assurance per task so it measures something (for example valid JSON from the judge, or a parseable final answer), use the multi-run reliability, and set latency and cost targets that do not saturate, the same way for both datasets.

## L13. The entity perturbation is not what the notebook documents (P2)

**Where:** `perturbation_engine.ipynb` (CFB section), `lib/perturbation/domain/esg_pertubators.py`, `lib/perturbation/text/entity_pertubators.py`.

**What happens:** the notebook text describes an ESG taxonomy (scope label, fiscal year, emission unit, currency, …) applied through `perturb_esg_entity_column`, with a table of which entity types are active per level. The code calls `perturb_text_entity_column`, which swaps spaCy named entities with other entities of the same spaCy label. The taxonomy function is never imported or called.

**Fix:** either call the taxonomy function or rewrite the documentation to describe the spaCy swap.

## L14. ESGenius numeric and format perturbations have zero effect (P2)

**Where:** ESGenius drift table in `evaluation.ipynb`.

**What happens:** even on changed rows, the accuracy drop is 0.000 for numeric (1,124 rows changed at L3) and 0.000 for format (580 rows changed at L3). Either the model answers these questions without relying on the source text, or these perturbations do not touch what the questions depend on. I could not determine which from the saved data.

**To do:** run ESGenius once with no source text. If accuracy stays near 0.78, the source-text perturbations are mostly not testing anything on this dataset.

## L15. Cleanup (P3)

- `evaluation.ipynb`: the per-run cost table labels the CFB runs with the ESGenius run timestamps; there are two "Plot 7" and two "Plot 8"; the radar-chart note about NaN dimensions is stale; NR is grouped with PE as "extraction" in the efficacy weights.
- `lib/evaluation/scoring.py`: `score_reasoning` is still a placeholder that returns NaN "until LLM-as-judge is implemented".
- `datasets/experiments/llm/`: stray files `llm_predictions_20260624_103748.csv` (column `@notequery_id`), `llm_reasoning_judged.csv 09-38-25-837.csv`, `llm_reasoning_judged_by_type_cfb.csv`, and three 100-row test runs. "The last three runs" are picked by file name, with a file-size filter for CFB.
- `classification.ipynb`: the answer regex takes the first standalone capital A/B/C/D/Z, so a leading article "A" would be read as an answer. No effect today (outputs are single letters), but fragile.
- `reasoning.ipynb`: an unknown question type silently falls back to LR.
- `lib/llm/llm_client.py`: `MODEL_N` is looked up from a dict keyed by the model names in the environment, so unset variables or two identical names give the wrong number. The comments name the model "Qwen2-72B" while the notebook prints `UTM2`.

---

## Note on perturbation strength

By design, each perturbation leaves most rows untouched at low levels. Number of the 330 `Document extracts` rows actually changed:

| Type | L1 | L2 | L3 |
|---|---|---|---|
| numeric | 136 | 170 | 180 |
| char | 24 | 81 | 143 |
| format | 13 | 46 | 156 |
| entity | 14 | 53 | 100 |
| token | 20 | 53 | 98 |
| missing | 11 | 31 | 69 |

Level-1 effects are therefore averaged over mostly unchanged rows in both tracks. When re-running, consider reporting scores on changed rows only as well.

## Suggested order of work

Perturbation engine and scoring first, because both tracks depend on them:

1. Fix the label answer key, the number jitter and the seeding, add a `changed` flag, and regenerate both perturbed datasets (L1, L6, L10, L3, L13).
2. Decide what Z means and what numeric/entity perturbations are meant to test (L2, L7).
3. Fix the drift statistics and the CLEAR inputs (L4, L12), and split "Not available" questions out (L5).
4. Move the judge into `lib/`, use a different judge model, and use it for both tracks (L11, item 10).

LLM track:

5. Keep row keys on failure, add retries and timeouts (L8).
6. Re-run classification and reasoning three times, add the no-source-text baseline, regenerate `notebooks/llm/evaluation.ipynb` (L9, L14).

Agent track:

7. Decide how the agent receives perturbed input (item 1).
8. Rebuild the retrieval store and fix lookup and tool output (items 3, 4, 5).
9. Fix the sub-agent loop, failure handling, temperature and logging (items 6, 8, 9, 11).
10. Commit the code, re-run three times, regenerate `notebooks/agent/evaluation.ipynb` and `insights.ipynb` (items 2, 7, 12).

Last:

11. Update names, README and clean up (items 13, 14, 15, L15).
