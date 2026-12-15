"""Measure closed-loop chat completion throughput and the held-out task score."""

import argparse
import asyncio
import itertools
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from prepare import ADAPTERS, token_digest

LEVELS = (1, 8, 32, 64)
PUBLISHED = {"json-extraction": 88.9, "document-type-classification": 80.0}
HAIKU_USD_PER_1000 = {"json-extraction": 0.14, "document-type-classification": 0.15}
NO_THINKING = {"enable_thinking": False}
Row = dict[str, Any]


def score_answer(task: str, gold: str, answer: str) -> float:
    # Use the published fine-tune's output cleanup before the benchmark runner's metric.
    answer = re.sub(r"<think>.*?(</think>|$)", "", answer, flags=re.DOTALL)
    if task == "document-type-classification":
        # Notebook cell 7:4-10; gepa_optimize.py:91-100 (exact-match calculation).
        answer = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
        answer = answer.strip().strip('"').strip()
        answer = answer.splitlines()[0].strip() if answer else ""
        return float(answer.strip().casefold() == gold.strip().casefold())

    # JSON notebook cell 6:4-9; gepa_optimize.py:47-75 (field F1 calculation).
    answer = re.sub(r"```(json)?", "", answer)
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    try:
        expected, actual = json.loads(gold), json.loads(match.group(0) if match else answer)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return 0.0
    true_positives = sum(1 for key, value in expected.items() if actual.get(key) == value)
    precision = true_positives / len(actual) if actual else 0.0
    recall = true_positives / len(expected) if expected else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def save(path: Path, data: Row) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


async def post(client: httpx.AsyncClient, path: str, body: Row, timeout: float) -> Any:
    async with asyncio.timeout(timeout):
        response = await client.post(path, json=body)
        response.raise_for_status()
        return response.json()


async def answer(client: httpx.AsyncClient, args: argparse.Namespace, row: Row) -> Row:
    body = {"model": args.model, "messages": row["messages"], "temperature": 0,
            "max_tokens": row["max_tokens"], "chat_template_kwargs": NO_THINKING}
    try:
        data = await post(client, "/v1/chat/completions", body, args.timeout)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish = choice["finish_reason"]
        usage = data["usage"]
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        if (
            not isinstance(content, str)
            or not isinstance(finish, str)
            or any(type(n) is not int or n < 0 for n in (prompt, completion))
            or data["model"] != args.model
        ):
            return {"error": "invalid_response_or_model"}
        return {"answer": content, "finish_reason": finish, "input_tokens": prompt,
                "output_tokens": completion}
    except (httpx.TimeoutException, TimeoutError):
        return {"error": "timeout"}
    except httpx.HTTPStatusError as exc:
        return {"error": f"http_{exc.response.status_code}"}
    except (httpx.NetworkError, httpx.RemoteProtocolError):
        return {"error": "connection"}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        return {"error": "invalid_response"}


async def model_available(client: httpx.AsyncClient, model: str) -> bool:
    try:
        async with asyncio.timeout(2):
            response = await client.get("/v1/models")
            response.raise_for_status()
            return any(item["id"] == model for item in response.json()["data"])
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
        return False


async def check_template(client: httpx.AsyncClient, args: argparse.Namespace, rows: list[Row]) -> None:
    # vLLM /tokenize renders the same chat template before returning the prompt token IDs.
    for row in rows:
        body = {"model": args.model, "messages": row["messages"], "add_generation_prompt": True,
                "chat_template_kwargs": NO_THINKING}
        data = await post(client, "/tokenize", body, args.timeout)
        if token_digest(data["tokens"]) != row["prompt_token_sha256"]:
            raise ValueError(f"Chat template token mismatch for source row {row['row_id']}.")


def response_error(reply: Row, row: Row, check_tokens: bool) -> str | None:
    if "error" in reply:
        return str(reply["error"])
    if check_tokens and reply["input_tokens"] != row["input_tokens"]:
        return "prompt_token_count_mismatch"
    if reply["finish_reason"] != "stop":
        return "truncated" if reply["finish_reason"] == "length" else "unexpected_finish"
    return None


async def measure(
    client: httpx.AsyncClient, args: argparse.Namespace, rows: list[Row], concurrency: int
) -> Row:
    clock = time.monotonic
    start = clock() + args.warmup
    end = start + args.duration
    order = itertools.cycle(rows)
    samples: list[float] = []
    errors: Counter[str] = Counter()
    warmup_errors: Counter[str] = Counter()
    scores: dict[int, list[float]] = defaultdict(list)
    input_tokens = output_tokens = started = completed_in_window = 0
    dead_at: float | None = None

    async def worker() -> None:
        nonlocal input_tokens, output_tokens, started, completed_in_window, dead_at
        while dead_at is None and (sent := clock()) < end:
            row = next(order)
            measured = sent >= start
            if measured:
                started += 1
            reply = await answer(client, args, row)
            received = clock()
            error = response_error(reply, row, args.check_template)
            if measured:
                # Keep draining measured submissions to expose timeouts and length stops.
                if "answer" in reply:
                    samples.append(received - sent)
                    completed_in_window += int(received <= end)
                    input_tokens += reply["input_tokens"]
                    output_tokens += reply["output_tokens"]
                    scores[row["row_id"]].append(score_answer(args.task, row["gold"], reply["answer"]))
                if error:
                    errors[error] += 1
                    if "answer" not in reply:
                        scores[row["row_id"]].append(0.0)
            elif error:
                warmup_errors[error] += 1
            if (error in {"connection", "timeout", "http_404", "http_500", "http_503"}
                    and not await model_available(client, args.model) and dead_at is None):
                dead_at = clock()

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    row_scores = {row_id: statistics.fmean(values) for row_id, values in scores.items()}
    ordered_latency = sorted(samples)
    p95 = ordered_latency[math.ceil(0.95 * len(samples)) - 1] if samples else None
    score = 100 * statistics.fmean(row_scores.values()) if len(row_scores) == len(rows) else None
    return {
        "in_flight": concurrency,
        "status": "server_unavailable" if dead_at is not None else "measured",
        "measurement_seconds": min(args.duration, max(0, dead_at - start))
        if dead_at is not None else args.duration,
        "requests_started": started,
        "requests_completed": completed_in_window,
        "completed_after_window": len(samples) - completed_in_window,
        "requests_per_hour": completed_in_window / args.duration * 3600,
        "median_latency_seconds": statistics.median(samples) if samples else None,
        "p95_latency_seconds": p95,
        "at_serving_limit": concurrency == 64 and (dead_at is not None or bool(errors) or (p95 is not None and p95 >= 10)),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "failed_requests": sum(errors.values()),
        "errors": dict(errors),
        "warmup_errors": dict(warmup_errors),
        "rows_scored": len(row_scores),
        "row_scores": row_scores,
        "score": score,
    }


def check_cost(result: Row, rows: int) -> None:
    result["cost"] = None
    baseline, *higher = result["levels"]
    baseline_score = baseline.get("score")
    baseline_pass = (
        baseline["status"] == "measured"
        and baseline_score is not None
        and abs(baseline_score - result["published_score"]) <= 10  # rules.md amendment 3
    )
    for level in higher:
        level["score_delta_points"] = (
            level["score"] - baseline_score
            if level.get("score") is not None and baseline_score is not None else None
        )
        if level["score_delta_points"] is not None:
            level["rows_with_changed_score"] = sum(
                abs(score - baseline["row_scores"][row_id]) > 1e-9
                for row_id, score in level["row_scores"].items()
            )
    batching_pass = all(
        level["status"] == "measured" and level["score_delta_points"] is not None
        and abs(level["score_delta_points"]) <= 100 / rows + 1e-9 for level in higher
    )
    eligible = [
        level for level in result["levels"]
        if level["status"] == "measured" and level["failed_requests"] == 0
        and level["requests_per_hour"] > 0 and level["p95_latency_seconds"] < 10
    ]
    result["level_1_distance_from_published"] = (
        None if baseline_score is None else round(baseline_score - result["published_score"], 2)
    )
    result["checks"] = {
        "level_1_within_3_points": baseline_pass,  # key kept; the gate is 10 points since amendment 3
        "higher_levels_within_one_row": batching_pass,
        "zero_failures_below_10s_p95": bool(eligible),
    }
    if baseline_pass and batching_pass and eligible:
        best = max(eligible, key=lambda level: level["requests_per_hour"])
        rate = result["usd_per_hour"]
        full_cost = rate / best["requests_per_hour"] * 1_000
        result["cost"] = {
            "in_flight": best["in_flight"],
            "usd_per_1000_by_utilization": {
                str(use): full_cost / use for use in (1, 0.5, 0.1, 0.01)
            },
            "break_even_requests_per_hour": rate / result["haiku_usd_per_1000"] * 1_000,
        }


async def smoke(client: httpx.AsyncClient, args: argparse.Namespace, rows: list[Row]) -> int:
    result: Row = {"task": args.task, "model": args.model, "rows": []}
    if args.wait_ready:
        end = time.monotonic() + args.wait_ready
        while not await model_available(client, args.model):
            if args.server_pid:
                try:
                    os.kill(args.server_pid, 0)
                except ProcessLookupError as exc:
                    raise ValueError("vLLM exited before the adapter was ready. Read the vLLM log.") from exc
            if time.monotonic() >= end:
                raise ValueError(f"Adapter {args.model} did not become ready. Read the vLLM log.")
            await asyncio.sleep(1)
    if args.rendered:
        print(args.rendered.read_text(), flush=True)
    for row in rows[:3]:
        reply = await answer(client, args, row)
        if args.server_started is not None and "answer" in reply and "first_answer_seconds" not in result:
            result["first_answer_seconds"] = time.time() - args.server_started
        reply["error"] = response_error(reply, row, args.check_template)
        result["rows"].append({"row_id": row["row_id"], "gold": row["gold"], **reply})
        save(args.out, result)
        print(json.dumps(result["rows"][-1], ensure_ascii=False), flush=True)
    if args.check_template:
        await check_template(client, args, rows)
        result["all_prompt_tokens_match"] = True
        save(args.out, result)
    return int(any(row["error"] not in {None, "truncated"} or not row.get("answer")
                   for row in result["rows"]))


async def run(args: argparse.Namespace, rows: list[Row]) -> int:
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(base_url=args.url, trust_env=False, limits=limits) as client:
        if args.smoke:
            return await smoke(client, args, rows)
        result: Row = {
            "task": args.task, "model": args.model, "httpx": httpx.__version__,
            "warmup_seconds": args.warmup, "duration_seconds": args.duration,
            "timeout_seconds": args.timeout, "held_out_rows": len(rows),
            "usd_per_hour": args.rate_cents / 100, "haiku_usd_per_1000": HAIKU_USD_PER_1000[args.task],
            "published_score": PUBLISHED[args.task], "cost": None,
            "excluded_workloads": ["CPU pods", "customer hardware", "long documents", "gpt-6-luna pricing"],
            "levels": [{"in_flight": level, "status": "not_run"} for level in LEVELS],
        }
        if args.check_template:
            try:
                await check_template(client, args, rows)
            except (ValueError, KeyError, TypeError, httpx.HTTPError, TimeoutError) as exc:
                result["preflight_error"] = str(exc)
                check_cost(result, len(rows))
                save(args.out, result)
                print(f"Preflight failed: {exc}", file=sys.stderr, flush=True)
                return 1
        for index, level in enumerate(LEVELS):
            result["levels"][index]["status"] = "running"
            save(args.out, result)
            result["levels"][index] = stats = await measure(client, args, rows, level)
            check_cost(result, len(rows))
            save(args.out, result)
            print(f"{args.task} level {level}: {stats['status']}, score={stats['score']}, "
                  f"failed={stats['failed_requests']}, completed={stats['requests_completed']}", flush=True)
            if stats["status"] != "measured" or (index == 0 and not result["checks"]["level_1_within_3_points"]):
                return 1
        return int(result["cost"] is None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=ADAPTERS)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, default=Path("result.json"))
    parser.add_argument("--rate-cents", type=int, required=True)
    parser.add_argument("--warmup", type=float, default=30)
    parser.add_argument("--duration", type=float, default=180)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-template", action="store_true")
    parser.add_argument("--wait-ready", type=int, default=0)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--rendered", type=Path)
    parser.add_argument("--server-started", type=float)
    args = parser.parse_args()
    if not all(math.isfinite(n) for n in (args.warmup, args.duration, args.timeout)):
        parser.error("Use finite time limits.")
    if min(args.duration, args.timeout, args.rate_cents) <= 0 or args.warmup < 0 or args.wait_ready < 0:
        parser.error("Use positive duration, timeout and rate, and nonnegative warm-up and readiness limits.")
    rows: list[Row] = [json.loads(line) for line in args.requests.read_text().splitlines()]
    if len(rows) != ADAPTERS[args.task][2] or len({row["row_id"] for row in rows}) != len(rows):
        parser.error("Use the full held-out file with unique row IDs.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    return asyncio.run(run(args, rows))


if __name__ == "__main__":
    raise SystemExit(main())
