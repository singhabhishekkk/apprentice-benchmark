# Re-run against current frontier models: results so far (13 Dec 2026)

Rules, amendments and every run file: `RERUN-2026-12-RULES.md` and `rerun-results/`. Scores are the runner's
own metric on the held-out rows of the fixed split (seed 42): field F1 for the three extraction tasks, exact match for
document types. Plain prompt is the runner's unchanged signature. Optimized is DSPy GEPA light with the student as its
own reflection model. Three GEPA seeds where a row says so. The mean is the number to quote; the range shows the noise.

## claude-haiku-5-5 (complete: 4 tasks, 3 seeds)
| Task | Held-out rows | Plain prompt | Optimized, seeds 0 / 1 / 2 | Mean | Range |
|---|---|---|---|---|---|
| JSON extraction | 30 | 84.44 | 86.94 / 90.56 / 89.72 | 89.07 | 86.94 to 90.56 |
| Receipt extraction | 60 | 70.00 | 77.50 / 86.25 / 77.50 | 80.42 | 77.50 to 86.25 |
| Contract clauses | 60 | 35.67 | 39.33 / 43.33 / 37.33 | 40.00 | 37.33 to 43.33 |
| Document types | 60 | 76.67 | 81.67 / 80.00 / 80.00 | 80.56 | 80.00 to 81.67 |

## gpt-6-luna (incomplete: the account ran out of credits, 6 runs are missing)
| Task | Held-out rows | Plain prompt | Optimized, valid seeds | Valid seeds |
|---|---|---|---|---|
| JSON extraction | 30 | 84.44 | 84.44 / 84.44 | 2 of 3 |
| Receipt extraction | 60 | 68.75 | 86.67 / 85.00 | 2 of 3 |
| Contract clauses | 60 | 23.67 | 48.00 | 1 of 3 |
| Document types | 60 | 83.33 | 80.00 | 1 of 3 |
These rows are not ready to quote. One seed is not a result (contract clauses moved 24 points on one seed).

## Amendment 3: the receipt split holds three leaked test rows (found 13 Dec, after the runs)
An audit of the four splits compared every held-out input with every training input after normalising spaces and case.
| Task | Held-out inputs that are also a training input | Repeats inside the held-out rows |
|---|---|---|
| JSON extraction | 0 | 0 |
| Receipt extraction | 3 (held-out positions 15, 26, 38; the gold answer is the same as the training twin's) | 2 (positions 24, 49) |
| Contract clauses | 0 | 0 |
| Document types | 0 | 0 |

Effect on the prompted models, recomputed on the 55 rows that are neither leaked nor repeated:
| Run | All 60: plain, optimized | Clean 55: plain, optimized |
|---|---|---|
| claude-haiku-5-5, seed 0 | 70.00, 77.50 | 70.00, 77.27 |
| claude-haiku-5-5, seed 1 | 70.00, 86.25 | 70.00, 85.91 |
| claude-haiku-5-5, seed 2 | 70.00, 77.50 | 70.00, 77.27 |
| gpt-6-luna, seed 0 | 68.75, 86.67 | 68.18, 86.36 |
| gpt-6-luna, seed 1 | 68.75, 85.00 | 68.18, 84.55 |
For a prompted model the leak moves a score by at most 0.6 points. The optimizer sees the three rows in its training
part, so an optimized prompt can gain a little from them.

For a FINE-TUNED model the three rows are training examples, so its test score on them is not a test. The earlier
published fine-tune score of 89.2 on these 60 rows is bounded as follows: if its three leaked rows scored 100, its
score on the other 57 rows is 88.63; if they scored 0, it is 93.89. The fine-tune's per-row file is needed for the exact
number. The receipt task must be rebuilt without repeated receipts, and every comparator re-run on the new split,
before a receipt row is quoted as new.

## Data files
| Task | sha256 of golden.csv |
|---|---|
| json-extraction | `0af567223671cb5d39a38eaa6ccabccc72c467cae5cf43e1c412e5093fd0d5f0` |
| receipt-extraction | `cfbe80b4ac3102cae75cf8f3e6ef1ed491123e2f220feb0abfdf7d9499ca1008` |
| contract-clause-extraction | `1dee5a53d238a5f02461b43b001bb1ee714952d34ca1b3c1d8b83a0ef69200a1` |
| document-type-classification | `dba4760d7482b337cf579fb4bc865eea72d12d12873bcd06c36a68c9ea2f7d21` |

## Money
Known cost of every run of this re-run, the invalid and the stopped ones included: 7.89 dollars of the 20 dollar cap.

## Haiku 5.5 prompt inference cost

Each saved prompt was scored on the original held-out split with caching disabled in the client.
The run used the model's default sampling settings. [Anthropic requires omitting temperature for Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide).
Costs are in US dollars, scaled from the held-out rows to 1,000 requests.
The plain prompt costs use the original run files. Each optimized prompt cost uses only the held-out scoring calls.
Optimized costs show the mean and range across seeds 0, 1, and 2. Scores follow that seed order.

### JSON extraction

| Prompt | USD per 1,000 requests | Saved score | Scoring run score |
|---|---:|---|---|
| Plain | 0.14333333 | 84.44 | |
| Optimized | 0.25320667 (0.19700667 to 0.34410667) | 86.94 / 90.56 / 89.72 | 86.94 / 90.56 / 89.72 |

### Document types

| Prompt | USD per 1,000 requests | Saved score | Scoring run score |
|---|---:|---|---|
| Plain | 0.15333333 | 76.67 | |
| Optimized | 0.31198667 (0.25388667 to 0.42729500) | 81.67 / 80.00 / 80.00 | 80.00 / 78.33 / 83.33 |

Seed 2 exceeded the two-point tolerance by scoring 3.33 points above its saved score.

### Contract clauses

| Prompt | USD per 1,000 requests | Saved score | Scoring run score |
|---|---:|---|---|
| Plain | 0.38666667 | 35.67 | |
| Optimized | 0.85322556 (0.77267333 to 0.89713000) | 39.33 / 43.33 / 37.33 | 40.00 / 43.33 / 39.33 |

The nine scoring runs cost $0.23252680. All nine finished within the cost caps.
The scorer recorded zero refusals and zero empty answers. Each `optimized_inference.json` records the cost, token totals, and row failures.

## What this does not show
- The six missing gpt-6-luna runs.
- A larger optimizer budget, another prompt shape, or another reflection model.
- 60 held-out rows (30 for JSON): a few points are inside the noise of the set. The receipt seeds differ by 8.75 points.
- The fine-tuned rows were not re-run.
