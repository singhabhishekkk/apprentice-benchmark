# Rules for the December 2026 re-run against current frontier models

Written 12 Dec 2026, before any model call of this re-run. Reason: OpenAI shut down `gpt-5-mini` on 11 Dec 2026 and
shuts down GPT-4o mini on 14 Jan 2027. The site must compare with models a reader can still call. The old rows stay in
this repository as they were measured.

## What runs
| Item | Fixed value |
|---|---|
| Tasks | json-extraction (100 rows), receipt-extraction (200), contract-clause-extraction (200), document-type-classification (200) |
| Data | Each task's `prepare_data.py` at this commit, unchanged. The `golden.csv` sha256 of each task is written in the result table |
| Split | The runner's own: shuffle with `--seed 42`, first 70% train, last 30% held out. Same as every earlier row |
| Students | `anthropic/claude-haiku-5-5` and `openai/gpt-6-luna`, default settings of the runner and the library |
| Reflection model | The student itself, as in the earlier control rows (gpt-5.4-mini with gpt-5.4-mini) |
| Prompt | The runner's `Extract` or `ExtractExact` signature, unchanged. No hand tuning for either model |
| Metric | `json` (field F1) for the three extraction tasks, `exact` for document types. Unchanged code |
| Optimizer | DSPy GEPA, `auto="light"`, three GEPA seeds: 0, 1, 2 |
| Library versions | From `uv.lock` at this commit. The result file records the DSPy version |

## How a row is scored
- A refusal, an empty answer, invalid JSON or an exhausted retry scores 0 for that row. The count of such rows is reported.
- The baseline is scored once for each model and task (it does not depend on the GEPA seed).
- The optimized score is reported for each of the three seeds, with the mean and the range. The site shows the mean and
  names the range. No best-of-three.
- A seed whose optimized score is lower than the baseline is published as it is.

## Money
- Step 1, smoke: 5 held-out rows, baseline only, both models, on json-extraction. It measures the cost of one row.
- Step 2: this file gets the projected cost of the full run, from the smoke, before the full run starts.
- Hard cap for the whole re-run: 20 US dollars of known cost. Each run gets `--cost-cap` so that the sum cannot pass it.
  A run that reaches its cap is reported as stopped, with what it finished.
- If the projection is above 20 dollars, the full run does not start and the owner decides.

## What is fixed in advance and may not change after a result
The tasks, the split, the prompt, the metric, the seeds, the reflection rule and the scoring of failures.

## What this re-run does not show
- One prompt shape and one optimizer budget. A larger GEPA budget could change the optimized rows.
- The fine-tuned rows are not re-run. They were measured on the same held-out rows.
- 60 held-out rows (30 for JSON): a difference of a few points is inside the noise of the set.
- An earlier internal note reports three receipts that may appear on both sides of the receipt split. That is audited
  before the receipt rows are published. If it is true, the receipt task is rebuilt and every comparator re-run.

## Amendment 1 (12 Dec 2026, after the 5-row smoke, before any full run)

The smoke scored `gpt-6-luna` at 35.0 and `claude-haiku-5-5` at 81.7 on the same 5 rows. Reading three answers showed
why: `gpt-6-luna` ends its answer field with `[[ ## completed ##]]`, the library's own end marker written without its
last space, so the library leaves it inside the field and the row scores 0 as invalid JSON. One of the three answers
was exactly right and scored 0. That is the harness, not the model.

Change, for every model alike: both metrics remove a trailing completion marker from the answer field before they
score it (`answer_text` in `gepa_optimize.py`). Nothing else changes. The old rows are not affected in direction: a
model that never wrote the marker scores the same.

The smoke files of both models from before this change are kept in `rerun-results/` with the suffix `_before_amendment`.

## Projection (12 Dec 2026, from the smokes, before the full run)

| Task | Known cost of one call, gpt-6-luna | claude-haiku-5-5 |
|---|---|---|
| json-extraction | 0.00008 dollars | 0.00012 dollars |
| contract-clause-extraction (the longest inputs) | 0.0002 dollars | 0.0004 dollars |

GEPA light makes 6 candidates and 10 trials. The library's own budget formula gives 940 metric calls for 140 training
rows and 660 for 70. With the held-out scoring twice, one contract run costs about 0.45 dollars on claude-haiku-5-5 and
0.22 on gpt-6-luna. All 24 runs (4 tasks, 2 models, 3 seeds): about 5 dollars, and under 10 if reasoning tokens double
it. Each run gets `--cost-cap 0.80`, so the 24 runs cannot pass 19.20 dollars. The full run starts.

The driver is `rerun_driver.sh`. Each run works in its own folder under `rerun-results/` so that two runs never write
the same `optimized_program.json`.

## Amendment 2 (13 Dec 2026, 02:15 IST, during the full run)

Two faults were found by reading the run logs, before any result table was written.

1. The OpenAI account ran out of credits in the middle of the run. From then on every `gpt-6-luna` call was refused
   ("You have no credits remaining"). Four runs are invalid and are moved, unchanged, to
   `rerun-results/invalid-no-credits/`: contract-clause s1, document-type s1, json-extraction s2 and receipt-extraction
   s2. Each shows the tell: 0 reflection calls and an "optimized" score equal to the baseline, because the optimizer
   could not ask its model anything and returned the starting prompt. They are not results and are not published.
   The runner now stops such a run as invalid, and the driver prints REFUSED.
2. The first contract-clause run on `claude-haiku-5-5` (seed 0) passed its 0.80 dollar cap after optimization and
   before the final scoring, so it has no optimized score. It is moved to `rerun-results/stopped-at-cap/`. The cap
   for the remaining `claude-haiku-5-5` runs is 1.20 dollars a run. The total cap of 20 dollars for the re-run stays.

State of the valid runs at this point: `claude-haiku-5-5` has json-extraction and receipt-extraction on three seeds,
contract-clause on one seed (s1) and document-type on two. `gpt-6-luna` has json-extraction and receipt-extraction on
two seeds, contract-clause and document-type on one. Known spend of the valid and invalid runs so far: about 5 dollars.

The `gpt-6-luna` runs continue only after the account has credits again. Nothing else changes: same tasks, split,
prompt, metric, seeds and scoring of failures.

## Amendment 3 (13 Dec 2026, after the claude-haiku-5-5 runs ended)

The audit that these rules promised found that the receipt split has 3 held-out receipts whose input and gold answer
are also in the training part, and 2 receipts repeated inside the held-out rows. The other three tasks have none.
`RERUN-2026-12-RESULTS.md` reports the receipt rows both on all 60 rows and on the 55 clean rows, and bounds the effect
on the earlier fine-tune score. As the rules say, the receipt task is to be rebuilt and every comparator re-run before
a receipt row is quoted as new. Nothing is published from this re-run until the owner has seen it.

## Amendment 4 (13 Dec 2026, after the scores were known)

This amendment adds a cost measurement for the saved Haiku 5.5 prompts on the original held-out split.
It changes no original score. Measure the three seeds for JSON extraction, document types, and contract clauses.
Each run has a $0.60 cap, with a $2.50 total cap. Exclude stopped runs from cost averages.
