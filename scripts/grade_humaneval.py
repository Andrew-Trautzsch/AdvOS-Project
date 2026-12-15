#!/usr/bin/env python3
"""Grade saved HumanEval CSV responses in disposable restricted containers.

Never executes completions on the host. Writes new files; inference CSV and
its timing summary remain unchanged. Missing container support is a hard error.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluators.humaneval import extract_completion, get_evaluation
from scripts.ascii_records import decode_csv_row, encode_csv_row


class GradingError(RuntimeError):
    pass


def container_command(runtime, image, name):
    return [
        runtime, "run", "--rm", "--pull=never", "--name", name, "-i",
        "--network=none", "--ipc=private", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65534:65534",
        "--pids-limit=64", "--memory=256m", "--memory-swap=256m", "--cpus=1",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m", "--workdir=/tmp",
        "--log-driver=none", "--entrypoint=python3", image,
        "-I", "-B", "-c",
        (ROOT / "evaluators/humaneval_worker.py").read_text(encoding="utf-8"),
    ]


def run_case(evaluation, completion, runtime, image, timeout):
    name = "aos-humaneval-" + uuid.uuid4().hex
    payload = {key: evaluation[key] for key in ("prompt", "test", "entry_point")}
    payload.update(completion=completion, timeout=timeout)
    try:
        try:
            result = subprocess.run(
                container_command(runtime, image, name), input=json.dumps(payload),
                text=True, capture_output=True, timeout=timeout + 30,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "error": "Container wall-time limit exceeded"}
        if result.returncode == 125:
            raise GradingError("Container could not start: " + result.stderr[-1000:])
        if result.returncode != 0:
            return {"status": "failed", "error": f"Worker exited with code {result.returncode}"}
        try:
            report = json.loads(result.stdout)
        except ValueError:
            return {"status": "failed", "error": "Worker did not return a valid result"}
        if (not isinstance(report, dict)
                or report.get("status") not in {"passed", "failed", "syntax_error", "timeout"}
                or not isinstance(report.get("error"), str)):
            return {"status": "failed", "error": "Invalid worker report"}
        return {"status": report["status"], "error": report["error"][:1000]}
    finally:
        # On wall-time expiry/interruption, kill the named grading container only.
        subprocess.run([runtime, "rm", "-f", name], capture_output=True, timeout=10)


def preflight(runtime, image, timeout):
    if shutil.which(runtime) is None:
        raise GradingError(f"{runtime} is not installed; there is no host execution fallback")
    image_info = subprocess.run([runtime, "image", "inspect", "--format", "{{.Id}}", image],
                                text=True, capture_output=True, timeout=30)
    if image_info.returncode:
        raise GradingError(f"Grading image unavailable: {image}. Build docker/Dockerfile.benchmark first.")
    probe = {
        "prompt": "def add_one(x):\n",
        "entry_point": "add_one",
        "test": "import os\ndef check(candidate):\n    assert os.geteuid() == 65534\n    assert candidate(1) == 2\n",
    }
    if run_case(probe, "    return x + 1\n", runtime, image, timeout)["status"] != "passed":
        raise GradingError("Container worker self-check failed; no responses were graded")
    if run_case(probe, "    return 0\n", runtime, image, timeout)["status"] != "failed":
        raise GradingError("Container worker accepted an incorrect self-check response")
    return image_info.stdout.strip()


def load_inputs(input_path, results_path):
    items = {}
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("Input JSONL records must be objects")
        get_evaluation(item)
        item_id = item.get("item_id")
        if not isinstance(item_id, str) or not item_id or item_id in items:
            raise ValueError("Input item_id must be unique and nonempty")
        items[item_id] = item
    if not items:
        raise ValueError("Input JSONL is empty")
    with results_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = list(reader.fieldnames or [])
        required = {"item_id", "model_answer", "error", "prompt", "correct", "finish_reason"}
        if not required.issubset(fields):
            raise ValueError("Results CSV is missing runner fields: " + ", ".join(sorted(required - set(fields))))
        rows = [decode_csv_row(row) for row in reader]
    if not rows:
        raise ValueError("Results CSV is empty")
    for row in rows:
        item = items.get(row["item_id"])
        if item is None:
            raise ValueError(f"Results item not found in input: {row['item_id']}")
        if json.loads(row["prompt"]) != item["messages"]:
            raise ValueError(f"Prompt mismatch for {row['item_id']}; use the exact inference input file")
    return items, rows, fields


def grade_rows(items, rows, runtime, image, timeout):
    reports = []
    for row in rows:
        item = items[row["item_id"]]
        result = dict(row)
        result.update(session_id=item["session_id"], turn=item["turn"], task_id=item["task_id"],
                      system_prompt_size=item["system_prompt_size"], correct="")
        if row["error"]:
            report = {"status": "request_error", "error": row["error"]}
        else:
            try:
                completion = extract_completion(row["model_answer"])
            except ValueError as error:
                report = {"status": "format_error", "error": str(error)}
                result["correct"] = False
            else:
                report = run_case(get_evaluation(item), completion, runtime, image, timeout)
                result["correct"] = report["status"] == "passed"
        result["humaneval_status"] = report["status"]
        result["humaneval_error"] = report["error"]
        reports.append(result)
    return reports


def summarize(rows):
    scored = [row for row in rows if row["humaneval_status"] != "request_error"]
    passed = sum(row["humaneval_status"] == "passed" for row in scored)
    return {
        "metric": "adapted_replay_functional_accuracy",
        "requests": len(rows), "scored_requests": len(scored), "passed": passed,
        "accuracy": passed / len(scored) if scored else None,
        "request_errors": len(rows) - len(scored),
        "length_truncated": sum(row["finish_reason"] == "length" for row in rows),
        "status_counts": {status: sum(row["humaneval_status"] == status for row in rows)
                          for status in sorted({row["humaneval_status"] for row in rows})},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Exact JSONL used during inference")
    parser.add_argument("--results", type=Path, required=True, help="Runner results CSV")
    parser.add_argument("--output", type=Path, help="New graded CSV; default: <results>.graded.csv")
    parser.add_argument("--summary-output", type=Path, help="New grading summary JSON")
    parser.add_argument("--runtime", choices=("podman", "docker"), default="podman")
    parser.add_argument("--image", default="aos-benchmark:2.0")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds per code/test execution (default: 3)")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    output = args.output or args.results.with_name(args.results.stem + ".graded.csv")
    summary_path = args.summary_output or args.results.with_name(args.results.stem + ".graded.summary.json")
    try:
        if (output.resolve() == summary_path.resolve()
                or any(p.resolve() in {args.input.resolve(), args.results.resolve()}
                       for p in (output, summary_path))):
            raise ValueError("Output paths must be distinct and cannot overwrite inputs")
        for path in (output, summary_path):
            if path.exists():
                raise ValueError(f"Output already exists: {path}")
        items, rows, fields = load_inputs(args.input, args.results)
        image_id = preflight(args.runtime, args.image, args.timeout)
        reports = grade_rows(items, rows, args.runtime, args.image, args.timeout)
        summary = summarize(reports)
        summary.update(runtime=args.runtime, grading_image=args.image, grading_image_id=image_id,
                       test_timeout_s=args.timeout,
                       input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                       results_sha256=hashlib.sha256(args.results.read_bytes()).hexdigest())
        extra_fields = ["session_id", "turn", "task_id", "system_prompt_size",
                        "humaneval_status", "humaneval_error"]
        fields.extend(key for key in extra_fields if key not in fields)
        output.parent.mkdir(parents=True, exist_ok=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(encode_csv_row(row) for row in reports)
        with summary_path.open("x", encoding="utf-8") as target:
            json.dump(summary, target, indent=2)
            target.write("\n")
    except (OSError, ValueError, KeyError, TypeError, GradingError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
    print(f"Graded CSV: {output}\nGrading summary: {summary_path}")


if __name__ == "__main__":
    main()
