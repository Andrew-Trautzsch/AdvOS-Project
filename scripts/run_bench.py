#!/usr/bin/env python3
import argparse
import asyncio
import csv
import importlib.util
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp


RESERVED_EXTRA_KEYS = {
    "model", "messages", "stream", "stream_options",
    "max_tokens", "temperature", "top_p", "top_k", "seed",
}


def parse_args():
    p = argparse.ArgumentParser(description="Generic OpenAI-compatible LLM benchmark client")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    p.add_argument("--engine", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--model", required=True, help="API-facing served model name")
    p.add_argument("--workload", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--evaluator-file", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary-output", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument(
        "--item-repetitions", type=int, default=1,
        help="Repeat each dataset item within one run; not independent run replication",
    )
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--preserve-order", action="store_true",
        help="Keep input file order instead of shuffling; use concurrency 1 for sequential replay",
    )
    p.add_argument(
        "--extra-request-json", default="",
        help="JSON object merged into every request for model/engine-specific non-core fields",
    )
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args()


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no}: {e}") from e
    if not rows:
        raise ValueError("Input dataset is empty")
    return rows


def load_evaluator(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluator: {path}")
    spec = importlib.util.spec_from_file_location(f"evaluator_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load evaluator module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not (hasattr(mod, "build_prompt") or hasattr(mod, "build_messages")):
        raise AttributeError("Evaluator must define build_prompt(item) or build_messages(item)")
    for name in ["get_gold", "evaluate"]:
        if not hasattr(mod, name):
            raise AttributeError(f"Evaluator must define {name}()")
    return mod


def get_item_id(item, index):
    for key in ["item_id", "id", "question_id", "task_id"]:
        if key in item:
            return str(item[key])
    return f"item_{index:05d}"


def build_messages(evaluator, item):
    if hasattr(evaluator, "build_messages"):
        messages = evaluator.build_messages(item)
        if not isinstance(messages, list) or not messages:
            raise ValueError("build_messages(item) must return a non-empty list")
        return messages, json.dumps(messages, ensure_ascii=False)
    prompt = evaluator.build_prompt(item)
    return [{"role": "user", "content": str(prompt)}], str(prompt)


def parse_extra_request_json(text):
    if not text:
        return {}
    try:
        extra = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"--extra-request-json is invalid JSON: {e}") from e
    if not isinstance(extra, dict):
        raise ValueError("--extra-request-json must decode to a JSON object")
    forbidden = sorted(RESERVED_EXTRA_KEYS.intersection(extra))
    if forbidden:
        raise ValueError(
            "--extra-request-json may not override core experimental fields: "
            + ", ".join(forbidden)
        )
    return extra


def build_payload(args, evaluator, item, messages, global_extra):
    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.top_k is not None:
        payload["top_k"] = args.top_k

    # Benchmark-specific fields (for example stop strings) stay in the evaluator.
    if hasattr(evaluator, "extra_request_fields"):
        extra = evaluator.extra_request_fields(item)
        if extra:
            if not isinstance(extra, dict):
                raise ValueError("extra_request_fields(item) must return a dict")
            forbidden = sorted(RESERVED_EXTRA_KEYS.intersection(extra))
            if forbidden:
                raise ValueError(
                    "Evaluator extra_request_fields may not override core experimental fields: "
                    + ", ".join(forbidden)
                )
            payload.update(extra)

    # Model/engine-specific non-core request options supplied explicitly by the command.
    payload.update(global_extra)
    return payload


async def run_request(session, sem, args, evaluator, item, index, item_rep, global_extra):
    item_id = get_item_id(item, index)
    messages, prompt_for_log = build_messages(evaluator, item)
    gold = evaluator.get_gold(item)
    payload = build_payload(args, evaluator, item, messages, global_extra)

    row = {
        "run_id": args.run_id,
        "timestamp_utc": "",
        "item_id": item_id,
        "workload": args.workload,
        "engine": args.engine,
        "model_id": args.model_id,
        "served_model": args.model,
        "concurrency": args.concurrency,
        "item_repetition": item_rep,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": "" if args.top_p is None else args.top_p,
        "top_k": "" if args.top_k is None else args.top_k,
        "max_tokens": args.max_tokens,
        "prompt": prompt_for_log,
        "gold": "" if gold is None else str(gold),
        "reasoning_answer": "",
        "model_answer": "",
        "extracted_answer": "",
        "correct": "",
        "finish_reason": "",
        "prompt_tokens": "",
        "output_tokens": "",
        "latency_ms": "",
        "ttft_ms": "",
        "tpot_ms": "",
        "http_status": "",
        "error": "",
        "evaluation_error": "",
        "evaluation_details": "",
    }

    # The timer starts after semaphore admission. This intentionally excludes time
    # spent waiting in the local client semaphore. Evaluator/scoring time is also
    # excluded from latency and total benchmark duration; scoring happens later.
    async with sem:
        start = time.monotonic_ns()
        row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        first = None
        content_parts = []
        reasoning_parts = []
        prompt_tokens = None
        output_tokens = None
        finish_reason = None
        try:
            async with session.post(args.url, json=payload) as resp:
                row["http_status"] = resp.status
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:1000]}")

                while True:
                    raw = await resp.content.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    usage = event.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        output_tokens = usage.get("completion_tokens", output_tokens)

                    choices = event.get("choices") or []
                    if not choices:
                        continue

                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice.get("finish_reason")

                    delta = choice.get("delta", {}) or {}
                    reasoning = delta.get("reasoning")
                    if reasoning is None:  # compatibility with older servers
                        reasoning = delta.get("reasoning_content")
                    content = delta.get("content")

                    if reasoning:
                        if first is None:
                            first = time.monotonic_ns()
                        reasoning_parts.append(str(reasoning))
                    if content:
                        if first is None:
                            first = time.monotonic_ns()
                        content_parts.append(str(content))

            end = time.monotonic_ns()
            row["reasoning_answer"] = "".join(reasoning_parts)
            row["model_answer"] = "".join(content_parts)
            row["finish_reason"] = "" if finish_reason is None else str(finish_reason)
            if prompt_tokens is not None:
                row["prompt_tokens"] = prompt_tokens
            if output_tokens is not None:
                row["output_tokens"] = output_tokens
            row["latency_ms"] = (end - start) / 1_000_000
            if first is not None:
                row["ttft_ms"] = (first - start) / 1_000_000
                if output_tokens is not None and output_tokens > 1:
                    row["tpot_ms"] = ((end - first) / 1_000_000) / (output_tokens - 1)
        except Exception as e:
            end = time.monotonic_ns()
            row["latency_ms"] = (end - start) / 1_000_000
            row["error"] = f"{type(e).__name__}: {e}"

    return row, item


def truthy_correct(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "1", "yes"}


def evaluate_rows(evaluator, row_items):
    """Evaluate after all timed inference has ended.

    This keeps evaluator CPU time (and potentially expensive official checking)
    out of request latency, TTFT/TPOT, and benchmark wall-clock throughput.
    Evaluator modules are trusted course/research code. They should NOT directly
    execute untrusted model-generated programs inside this process.
    """
    eval_start = time.monotonic_ns()
    for row, item in row_items:
        if row["error"]:
            continue
        try:
            ev = evaluator.evaluate(item, row["model_answer"])
            if not isinstance(ev, dict):
                raise ValueError("evaluate(item, model_answer) must return a dict")
            row["extracted_answer"] = ev.get("extracted_answer", "")
            correct = ev.get("correct", "")
            if correct is None:
                correct = ""
            row["correct"] = correct
            details = {key:value for key,value in ev.items() if key not in {"correct", "extracted_answer"}}
            row["evaluation_details"] = json.dumps(details, ensure_ascii=False) if details else ""
        except Exception as e:
            row["evaluation_error"] = f"{type(e).__name__}: {e}"
    return (time.monotonic_ns() - eval_start) / 1_000_000_000


async def async_main(args):
    data = load_jsonl(args.input)
    evaluator = load_evaluator(args.evaluator_file)
    validate_environment = getattr(evaluator, "validate_environment", None)
    if callable(validate_environment):
        validate_environment()
    global_extra = parse_extra_request_json(args.extra_request_json)

    jobs = []
    for rep in range(1, args.item_repetitions + 1):
        for idx, item in enumerate(data):
            jobs.append((item, idx, rep))
    if not args.preserve_order:
        random.Random(args.seed).shuffle(jobs)

    sem = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=0)

    start_wall = datetime.now(timezone.utc)
    start = time.monotonic_ns()
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        row_items = await asyncio.gather(*[
            run_request(session, sem, args, evaluator, item, idx, rep, global_extra)
            for item, idx, rep in jobs
        ])
    end = time.monotonic_ns()
    end_wall = datetime.now(timezone.utc)
    duration = (end - start) / 1_000_000_000

    # IMPORTANT: scoring occurs only after the timed request phase.
    evaluation_duration = evaluate_rows(evaluator, row_items)
    rows = [row for row, _item in row_items]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    request_errors = sum(1 for r in rows if r["error"])
    evaluation_errors = sum(1 for r in rows if r["evaluation_error"])
    errors = request_errors + evaluation_errors
    successful = n - request_errors
    scored = sum(1 for r in rows if str(r["correct"]).strip() != "")
    correct = sum(1 for r in rows if truthy_correct(r["correct"]))
    length_truncated = sum(1 for r in rows if str(r["finish_reason"]).strip().lower() == "length")

    successful_rows = [r for r in rows if not r["error"]]
    output_tok = []
    token_usage_complete = bool(successful_rows)
    for r in successful_rows:
        try:
            output_tok.append(int(r["output_tokens"]))
        except (ValueError, TypeError):
            token_usage_complete = False

    summary = {
        "run_id": args.run_id,
        "engine": args.engine,
        "model_id": args.model_id,
        "served_model": args.model,
        "workload": args.workload,
        "concurrency": args.concurrency,
        "item_repetitions": args.item_repetitions,
        "preserve_order": args.preserve_order,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "extra_request_json": args.extra_request_json,
        "requests": n,
        "successful_requests": successful,
        "request_errors": request_errors,
        "evaluation_errors": evaluation_errors,
        "errors": errors,
        "length_truncated": length_truncated,
        "scored_requests": scored,
        "correct": correct,
        "accuracy": (correct / scored) if scored else None,
        "duration_s": duration,
        "evaluation_duration_s": evaluation_duration,
        "request_throughput_req_s": (n / duration) if duration else None,
        "successful_request_throughput_req_s": (successful / duration) if duration else None,
        "output_token_throughput_tok_s": (
            sum(output_tok) / duration
            if token_usage_complete and duration else None
        ),
        "correct_goodput_req_s": (correct / duration) if scored and duration else None,
        "start_utc": start_wall.isoformat(),
        "end_utc": end_wall.isoformat(),
        "output_csv": str(out),
    }
    summarize_evaluations = getattr(evaluator, "summarize_evaluations", None)
    if callable(summarize_evaluations):
        summary["evaluation_metrics"] = summarize_evaluations(rows)

    summary_out = Path(args.summary_output)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n===== BENCHMARK SUMMARY =====")
    print(f"Run ID              : {args.run_id}")
    print(f"Engine              : {args.engine}")
    print(f"Model               : {args.model_id}")
    print(f"Workload            : {args.workload}")
    print(f"Concurrency         : {args.concurrency}")
    print(f"Requests            : {n}")
    print(f"Successful requests : {successful}")
    print(f"Request errors      : {request_errors}")
    print(f"Evaluation errors   : {evaluation_errors}")
    print(f"Length-truncated    : {length_truncated}")
    if scored:
        print(f"Correct             : {correct}/{scored}")
        print(f"Accuracy            : {correct/scored:.3f}")
        print(f"Correct goodput     : {correct/duration:.3f} req/s")
    else:
        print("Accuracy            : N/A (no scored responses)")
        print("Correct goodput     : N/A")
    print(f"Timed duration      : {duration:.3f} s")
    print(f"Evaluation time     : {evaluation_duration:.3f} s (excluded from throughput)")
    print(f"Request throughput  : {n/duration:.3f} req/s")
    print(f"Successful req/s    : {successful/duration:.3f} req/s")
    if token_usage_complete:
        print(f"Token throughput    : {sum(output_tok)/duration:.3f} tok/s")
    else:
        print("Token throughput    : N/A (token usage missing in one or more successful responses)")
    print(f"Output CSV          : {out}")
    print(f"Summary JSON        : {summary_out}")


def main():
    args = parse_args()
    if args.concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if args.item_repetitions < 1:
        raise ValueError("item-repetitions must be >= 1")
    if args.max_tokens < 1:
        raise ValueError("max-tokens must be >= 1")
    if args.top_p is not None and not (0.0 < args.top_p <= 1.0):
        raise ValueError("top-p must be in (0, 1]")
    if args.top_k is not None and args.top_k < 0:
        raise ValueError("top-k must be >= 0")
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
