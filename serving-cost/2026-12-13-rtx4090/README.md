# Serving cost of the fine-tuned Qwen3.5-4B on one rented GPU (13 Dec 2026)

One RTX 4090 (24 GB) on CloudRift, type `rtx49-14-53-684-kn3-packed.1`, 39 cents an hour (listed and confirmed).
vLLM 0.35.0, torch 2.14.0 with CUDA 13.0, Qwen3.5-4B at full precision with our two public adapters, prefix caching
off, temperature 0. Held-out rows of the public benchmark (seed 42). 3 minutes at each level after a 30 second
warm-up. Raw files are in this folder: one `result.json` for each task, `manifest.json` (versions and revisions) and `gpu.csv`. The scripts that produced them are `prepare.py`, `load.py` and `serve.sh`, with `requirements.txt`.

## Document types (60 rows): valid under every rule
| Requests in flight | Requests in one hour | Median latency | 95th percentile | Failed | Score | Rows changed against level 1 |
|---|---|---|---|---|---|---|
| 1 | 27,840 | 0.13 s | 0.14 s | 0 | 76.5 | |
| 8 | 64,480 | 0.43 s | 0.64 s | 0 | 76.6 | 2 |
| 32 | 91,700 | 1.25 s | 1.47 s | 0 | 76.7 | 1 |
| 64 | 90,700 | 2.48 s | 2.70 s | 0 | 76.6 | 2 |

Cost of 1,000 requests at the best level (32 in flight): 0.0043 dollars at full use, 0.0085 at 50%, 0.043 at 10%,
0.43 at 1%. One request at a time: 0.014 dollars.
Break-even: 2,550 requests in one hour against `claude-haiku-5-5` with a plain prompt (0.153 dollars for 1,000),
and 1,250 against its optimized prompt (0.312).
Score in this run: 76.7 (46 of 60 rows). The training notebook, with 4-bit weights, scored 80.0 (48 of 60). Two rows
differ on this serving stack. A page that shows this cost shows 76.7 beside it.

## JSON extraction (30 rows): clean to 8 in flight, a limit above it
| Requests in flight | Requests in one hour | Median latency | 95th percentile | Failed (all timeouts at 30 s) | Score | Rows changed |
|---|---|---|---|---|---|---|
| 1 | 4,140 | 0.75 s | 1.63 s | 0 | 86.4 | |
| 8 | 19,580 | 1.23 s | 2.91 s | 0 | 86.4 | 0 |
| 32 | 37,200 | 2.42 s | 4.51 s | 151 of 2,041 | 82.7 | 3 |
| 64 | 29,900 | 3.62 s | 4.81 s | 1,177 of 2,733 | 53.0 | 15 |

Finding: with 32 or more requests in flight, some rows that are correct at 1 and 8 in flight stop answering in time.
Row 29 (a long answer) scores 1.0 at levels 1 and 8 and times out on almost every repeat at level 32. The likely
cause is a generation that does not stop under batching and runs to the 1,024 token cap, which takes longer than the
30 second limit at that load. This is not proven: the run did not save the text of a timed-out request. It is a
quality limit, not only a speed limit, and the check that batching must not change answers exists to catch it.

Cost at the best clean level (8 in flight): 0.020 dollars for 1,000 requests at full use, 0.040 at 50%,
0.20 at 10%, 2.0 at 1%. One at a time: 0.094 dollars. Break-even: 2,730 requests in one hour against the plain
Haiku prompt (0.143), 1,540 against the optimized prompt (0.253).
A stricter reading publishes no JSON cost at all, because two of its four levels failed the check that batching must not change answers.
Score in this run: 86.4. The notebook scored 88.9.

## What the numbers say
- At full use the small model costs less: 0.0043 dollars for 1,000 document type requests at 91,700 requests in
  one hour, against 0.153 for plain Haiku and 0.312 for its optimized prompt; and 0.020 dollars for 1,000 JSON
  requests at 19,580 requests in one hour, against 0.143 and 0.253. These ratios hold only at those volumes.
- At low use the order turns. Below about 1,250 to 2,700 requests in one hour, Haiku costs less than a GPU that is
  rented for the whole hour.
- The card's safe load depends on the task: 32 in flight for short answers, 8 for JSON answers.

## Not measured, not claimed
A CPU pod, a customer's own hardware, a Mac, long documents (contract clauses has no trained model), `gpt-6-luna`,
loads between 8 and 32 in flight for JSON, the text of the timed-out requests, a second card, a second run of the
same card (one run each: no spread is known), and prefix caching on (a real app with a fixed system prompt would
run faster).

## How the cost is computed
Cost of 1,000 requests at full use = price of the card for one hour / requests completed in one hour x 1,000, at the
load level with the most requests in one hour that has zero failed requests, a 95th percentile latency under 10
seconds and no row whose score differs from the run with one request in flight. Cost at lower use divides by the
share of the hour in use: a rented card costs the same when it is idle. The break-even is the number of requests in
one hour at which the card and the provider model cost the same.

The Haiku prices are measured in `RERUN-2026-12-RESULTS.md` in this repository.
